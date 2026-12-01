"""Offline unit & mock tests for vendor-agnostic model registry, providers, billing, and dynamic reports.

Zero external network or paid API calls are made in this test suite.
"""

from __future__ import annotations

import json
import sys
import types
from decimal import Decimal
from pathlib import Path
from typing import Any

import pytest

from reporting.html_report import collect_saved_benchmarks, render_html_report
from reviewer.providers import (
    ModelProfile,
    calculate_cost_usd,
    invoke_profile,
    load_model_registry,
)
from reviewer.tds_reviewer import resolve_active_profile


def test_load_default_yaml_registry_contains_multivendor_profiles() -> None:
    default_name, profiles = load_model_registry()
    assert default_name == "local_ollama_7b"
    assert {
        "local_ollama_7b",
        "rented_gpu_vllm_30b",
        "openai_compat_commercial",
        "anthropic_commercial",
        "gemini_hydrogen",
        "gemini_neon",
        "gemma4_26b_free",
    } <= set(profiles)


def test_billing_calculations_token_hourly_and_free() -> None:
    # 1. Token-billed commercial API (including thinking tokens)
    token_profile = ModelProfile(
        name="commercial_token",
        provider="openai_compat",
        model="demo-pro",
        hosting_label="Commercial API",
        billing="token",
        input_per_1m_usd=Decimal("2.00"),
        output_per_1m_usd=Decimal("10.00"),
    )
    cost, note = calculate_cost_usd(
        token_profile,
        elapsed_s=5.0,
        input_tokens=4000,
        output_tokens=1500,
        thinking_tokens=500,
    )
    # (4000 * 2 + 2000 * 10) / 1_000_000 = 0.028
    assert cost == pytest.approx(0.028)
    assert "4000 in / 2000 out+think" in note

    # 2. Hourly rented GPU server ($0.69/hr for 18 seconds = $0.00345)
    rented_profile = ModelProfile(
        name="rented_gpu",
        provider="openai_compat",
        model="qwen3-coder:30b-a3b",
        hosting_label="Rented 24GB GPU",
        billing="hourly",
        hourly_usd=Decimal("0.69"),
    )
    gpu_cost, gpu_note = calculate_cost_usd(rented_profile, elapsed_s=18.0)
    assert gpu_cost == pytest.approx(0.00345)
    assert "Hourly GPU" in gpu_note

    # 3. Free / self-hosted local PC
    free_profile = ModelProfile(
        name="local_free",
        provider="openai_compat",
        model="qwen2.5:7b-instruct",
        hosting_label="Local PC",
        billing="hourly",
        hourly_usd=Decimal("0"),
    )
    zero_cost, _ = calculate_cost_usd(free_profile, elapsed_s=110.0)
    assert zero_cost == 0.0


def test_invoke_openai_compat_adapter_mock(monkeypatch: pytest.MonkeyPatch) -> None:
    class _MockResponse:
        def raise_for_status(self) -> None:
            return None

        def json(self) -> dict[str, Any]:
            return {
                "choices": [{"message": {"content": "Mock OpenAI-compat review"}}],
                "usage": {
                    "prompt_tokens": 2000,
                    "completion_tokens": 1000,
                    "completion_tokens_details": {"reasoning_tokens": 500},
                },
            }

    class _MockClient:
        def __init__(self, *args: Any, **kwargs: Any) -> None:
            pass

        def __enter__(self) -> _MockClient:
            return self

        def __exit__(self, *args: Any) -> None:
            return None

        def post(self, url: str, headers: dict, json: dict) -> _MockResponse:
            assert url == "https://api.vendor.example/v1/chat/completions"
            assert headers["Authorization"] == "Bearer test-secret-key"
            return _MockResponse()

    monkeypatch.setattr("reviewer.providers.httpx.Client", _MockClient)
    monkeypatch.setenv("TEST_VENDOR_KEY", "test-secret-key")

    profile = ModelProfile(
        name="vendor_openai_compat",
        provider="openai_compat",
        model="vendor-coder-30b",
        hosting_label="Vendor API",
        billing="token",
        base_url="https://api.vendor.example/v1",
        api_key_env="TEST_VENDOR_KEY",
        input_per_1m_usd=Decimal("1.00"),
        output_per_1m_usd=Decimal("4.00"),
    )
    res = invoke_profile(profile, "sys", "usr")
    assert res.text == "Mock OpenAI-compat review"
    assert res.input_tokens == 2000
    assert res.output_tokens == 1000
    assert res.thinking_tokens == 500
    # (2000*1 + 1500*4) / 1e6 = 0.008
    assert res.estimated_cost_usd == pytest.approx(0.008)


def test_invoke_anthropic_adapter_mock(monkeypatch: pytest.MonkeyPatch) -> None:
    class _MockResponse:
        def raise_for_status(self) -> None:
            return None

        def json(self) -> dict[str, Any]:
            return {
                "content": [{"type": "text", "text": "Mock Anthropic review"}],
                "usage": {"input_tokens": 3000, "output_tokens": 1000},
            }

    class _MockClient:
        def __init__(self, *args: Any, **kwargs: Any) -> None:
            pass

        def __enter__(self) -> _MockClient:
            return self

        def __exit__(self, *args: Any) -> None:
            return None

        def post(self, url: str, headers: dict, json: dict) -> _MockResponse:
            assert url == "https://api.anthropic.com/v1/messages"
            assert headers["x-api-key"] == "sk-ant-mock"
            return _MockResponse()

    monkeypatch.setattr("reviewer.providers.httpx.Client", _MockClient)
    monkeypatch.setenv("ANTHROPIC_API_KEY", "sk-ant-mock")

    profile = ModelProfile(
        name="anthropic_mock",
        provider="anthropic",
        model="claude-sonnet-4-5",
        hosting_label="Anthropic API",
        billing="token",
        api_key_env="ANTHROPIC_API_KEY",
        input_per_1m_usd=Decimal("3.00"),
        output_per_1m_usd=Decimal("15.00"),
    )
    res = invoke_profile(profile, "sys", "usr")
    assert res.text == "Mock Anthropic review"
    assert res.input_tokens == 3000
    assert res.output_tokens == 1000
    assert res.estimated_cost_usd == pytest.approx(0.024)


def test_invoke_gemini_interactions_adapter_mock(monkeypatch: pytest.MonkeyPatch) -> None:
    class _MockUsage:
        total_input_tokens = 3200
        total_output_tokens = 1800
        total_thought_tokens = 1200

    class _MockInteraction:
        output_text = "Mock Gemini review"
        usage = _MockUsage()

    class _MockInteractionsAPI:
        def create(self, **kwargs: Any) -> _MockInteraction:
            assert kwargs["store"] is False
            return _MockInteraction()

    class _MockClient:
        interactions = _MockInteractionsAPI()

    fake_google = types.ModuleType("google")
    fake_genai = types.ModuleType("google.genai")
    fake_genai.Client = _MockClient  # type: ignore[attr-defined]
    fake_google.genai = fake_genai  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "google", fake_google)
    monkeypatch.setitem(sys.modules, "google.genai", fake_genai)

    profile = ModelProfile(
        name="gemini_mock",
        provider="gemini_interactions",
        model="gemini-4-hydrogen",
        hosting_label="Gemini API",
        billing="token",
        input_per_1m_usd=Decimal("1.50"),
        output_per_1m_usd=Decimal("7.50"),
    )
    res = invoke_profile(profile, "sys", "usr")
    assert res.text == "Mock Gemini review"
    assert res.input_tokens == 3200
    assert res.output_tokens == 1800
    assert res.thinking_tokens == 1200
    # (3200*1.5 + 3000*7.5) / 1e6 = 0.0273
    assert res.estimated_cost_usd == pytest.approx(0.0273)


def test_missing_api_key_raises_clear_error(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("ANTHROPIC_API_KEY", raising=False)
    profile = resolve_active_profile("anthropic_commercial")
    with pytest.raises(ValueError, match="ANTHROPIC_API_KEY"):
        invoke_profile(profile, "sys", "usr")


def test_html_report_renders_dynamic_multivendor_cost_table(tmp_path: Path) -> None:
    reports_dir = tmp_path / "reports"
    bench_dir = reports_dir / "benchmarks"
    bench_dir.mkdir(parents=True)

    md_file = bench_dir / "bench_rented.md"
    md_file.write_text("### 요약\n- `utils.py` autoescape 점검 완료.", encoding="utf-8")

    results_payload = {
        "generated_at": "2026-12-01 07:00 UTC",
        "audit_json": "audit.json",
        "entries": [
            {
                "profile": "rented_gpu_vllm_30b",
                "provider": "openai_compat",
                "model": "qwen3-coder:30b-a3b",
                "label": "qwen3-coder:30b-a3b (Rented 24GB GPU)",
                "elapsed_display": "18.0s",
                "billing": "hourly",
                "input_tokens": 3100,
                "output_tokens": 1400,
                "thinking_tokens": None,
                "estimated_cost_usd": 0.00345,
                "cost_display": "$0.0035",
                "cost_note": "Hourly GPU ($0.69/hr x 18.0s)",
                "fact_recall_pct": 100.0,
                "matched_count": 1,
                "total_criteria": 1,
                "missed": [],
                "markdown_file": str(md_file),
            }
        ],
    }
    (bench_dir / "results.json").write_text(json.dumps(results_payload), encoding="utf-8")

    sample_audit = {
        "target": "sample_app",
        "sast_findings": [],
        "bandit_findings": [],
        "fastapi_policy_audit": {
            "files_scanned": 2,
            "tier_counts": {"admin_only": 0, "owner_scoped": 0, "authenticated": 1, "public": 1},
            "security_headers_detected": ["x-frame-options"],
            "policy_findings": [],
            "public_routes": [],
            "authenticated_routes": [],
            "admin_only_routes": [],
            "owner_scoped_routes": [],
        },
    }
    rows = collect_saved_benchmarks(sample_audit, reports_dir)
    assert len(rows) == 1
    assert rows[0]["cost_display"] == "$0.0035"
    assert rows[0]["billing"] == "hourly"

    doc = render_html_report(sample_audit, benchmarks=rows)
    assert "Est. Cost (USD)" in doc
    assert "$0.0035" in doc
    assert "qwen3-coder:30b-a3b (Rented 24GB GPU)" in doc
    assert "3,100 / 1,400" in doc
