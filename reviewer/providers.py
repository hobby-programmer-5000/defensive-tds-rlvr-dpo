"""Vendor-agnostic LLM provider adapters & unified token/hourly cost engine.

Supports:
  - openai_compat       (OpenAI, OpenRouter, vLLM, Ollama, SGLang, LiteLLM, Azure)
  - anthropic           (Anthropic Messages API over httpx)
  - gemini_interactions (Google google-genai Interactions API)

Every adapter returns the exact same `ModelResult` contract including measured
tokens (when exposed by the server), wall-clock latency, and Decimal USD cost.
"""

from __future__ import annotations

import os
import time
from dataclasses import asdict, dataclass
from decimal import Decimal, ROUND_HALF_UP
from pathlib import Path
from typing import Any

import httpx
import yaml

ROOT = Path(__file__).resolve().parent.parent
DEFAULT_REGISTRY_PATH = ROOT / "tds_models.yaml"


@dataclass(frozen=True)
class ModelProfile:
    name: str
    provider: str  # openai_compat | anthropic | gemini_interactions
    model: str
    hosting_label: str
    billing: str = "free"  # token | hourly | free
    base_url: str = ""
    base_url_env: str = ""
    api_key_env: str = ""
    api_key_default: str = ""
    input_per_1m_usd: Decimal = Decimal("0")
    output_per_1m_usd: Decimal = Decimal("0")
    hourly_usd: Decimal = Decimal("0")
    thinking_level: str = ""
    max_tokens: int = 1200
    timeout_s: float = 120.0

    def resolved_base_url(self) -> str:
        if self.base_url_env and os.getenv(self.base_url_env):
            return os.getenv(self.base_url_env, "").rstrip("/")
        return self.base_url.rstrip("/")

    def resolved_api_key(self) -> str:
        if self.api_key_env and os.getenv(self.api_key_env):
            return os.getenv(self.api_key_env, "")
        return self.api_key_default


@dataclass(frozen=True)
class ModelResult:
    profile: str
    provider: str
    model: str
    hosting_label: str
    text: str
    elapsed_s: float
    input_tokens: int | None
    output_tokens: int | None
    thinking_tokens: int | None
    billing: str
    estimated_cost_usd: float | None
    cost_note: str

    def to_metadata_dict(self) -> dict[str, Any]:
        data = asdict(self)
        data.pop("text", None)
        return data


def load_model_registry(path: Path | None = None) -> tuple[str, dict[str, ModelProfile]]:
    """Load provider-agnostic model profiles from tds_models.yaml."""
    cfg_path = path or Path(os.getenv("TDS_MODELS_CONFIG", str(DEFAULT_REGISTRY_PATH)))
    raw = yaml.safe_load(cfg_path.read_text(encoding="utf-8")) or {}
    default_profile = str(raw.get("default_profile", "local_ollama_7b"))
    profiles: dict[str, ModelProfile] = {}

    for name, entry in (raw.get("profiles") or {}).items():
        profiles[name] = ModelProfile(
            name=name,
            provider=str(entry.get("provider", "openai_compat")),
            model=str(entry["model"]),
            hosting_label=str(entry.get("hosting_label", entry.get("provider", "custom"))),
            billing=str(entry.get("billing", "free")),
            base_url=str(entry.get("base_url", "")),
            base_url_env=str(entry.get("base_url_env", "")),
            api_key_env=str(entry.get("api_key_env", "")),
            api_key_default=str(entry.get("api_key_default", "")),
            input_per_1m_usd=Decimal(str(entry.get("input_per_1m_usd", 0))),
            output_per_1m_usd=Decimal(str(entry.get("output_per_1m_usd", 0))),
            hourly_usd=Decimal(str(entry.get("hourly_usd", 0))),
            thinking_level=str(entry.get("thinking_level", "")),
            max_tokens=int(entry.get("max_tokens", 1200)),
            timeout_s=float(entry.get("timeout_s", 120.0)),
        )
    return default_profile, profiles


def calculate_cost_usd(
    profile: ModelProfile,
    *,
    elapsed_s: float,
    input_tokens: int | None = None,
    output_tokens: int | None = None,
    thinking_tokens: int | None = None,
) -> tuple[float | None, str]:
    """Compute Decimal-accurate USD cost for token-billed, hourly-rented, or free profiles."""
    if profile.billing == "free":
        return 0.0, "Free tier / $0 marginal"

    if profile.billing == "hourly":
        if profile.hourly_usd == Decimal("0"):
            return 0.0, "Self-hosted ($0 marginal)"
        cost = (profile.hourly_usd * Decimal(str(elapsed_s))) / Decimal("3600")
        rounded = float(cost.quantize(Decimal("0.000001"), rounding=ROUND_HALF_UP))
        return rounded, f"Hourly GPU (${profile.hourly_usd}/hr x {elapsed_s:.2f}s)"

    if profile.billing == "token":
        if profile.input_per_1m_usd == Decimal("0") and profile.output_per_1m_usd == Decimal("0"):
            return None, "Token rates not configured in tds_models.yaml"
        if input_tokens is None or output_tokens is None:
            return None, "Server did not return token usage metadata"
        billable_out = output_tokens + (thinking_tokens or 0)
        cost = (
            Decimal(input_tokens) * profile.input_per_1m_usd
            + Decimal(billable_out) * profile.output_per_1m_usd
        ) / Decimal("1000000")
        rounded = float(cost.quantize(Decimal("0.000001"), rounding=ROUND_HALF_UP))
        return rounded, f"Token-billed ({input_tokens} in / {billable_out} out+think)"

    return None, f"Unknown billing mode: {profile.billing}"


def _invoke_openai_compat(
    profile: ModelProfile, system_prompt: str, user_prompt: str
) -> tuple[str, int | None, int | None, int | None]:
    base_url = profile.resolved_base_url()
    if not base_url:
        raise ValueError(f"Profile '{profile.name}' requires base_url or {profile.base_url_env}.")
    api_key = profile.resolved_api_key()
    if profile.api_key_env and not api_key:
        raise ValueError(f"Missing required API key environment variable: {profile.api_key_env}")

    url = f"{base_url}/chat/completions"
    headers = {"Content-Type": "application/json"}
    if api_key:
        headers["Authorization"] = f"Bearer {api_key}"

    payload = {
        "model": profile.model,
        "temperature": 0.1,
        "max_tokens": profile.max_tokens,
        "messages": [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_prompt},
        ],
    }
    with httpx.Client(timeout=profile.timeout_s) as client:
        resp = client.post(url, headers=headers, json=payload)
        resp.raise_for_status()
        data = resp.json()

    text = str(data["choices"][0]["message"]["content"]).strip()
    usage = data.get("usage") or {}
    in_tok = usage.get("prompt_tokens")
    out_tok = usage.get("completion_tokens")
    details = usage.get("completion_tokens_details") or {}
    think_tok = details.get("reasoning_tokens")
    return text, in_tok, out_tok, think_tok


def _invoke_anthropic(
    profile: ModelProfile, system_prompt: str, user_prompt: str
) -> tuple[str, int | None, int | None, int | None]:
    api_key = profile.resolved_api_key()
    if not api_key:
        raise ValueError(f"Missing required API key environment variable: {profile.api_key_env}")
    base_url = profile.resolved_base_url() or "https://api.anthropic.com/v1"
    url = f"{base_url}/messages"
    headers = {
        "x-api-key": api_key,
        "anthropic-version": "2023-06-01",
        "Content-Type": "application/json",
    }
    payload = {
        "model": profile.model,
        "max_tokens": profile.max_tokens,
        "system": system_prompt,
        "messages": [{"role": "user", "content": user_prompt}],
    }
    with httpx.Client(timeout=profile.timeout_s) as client:
        resp = client.post(url, headers=headers, json=payload)
        resp.raise_for_status()
        data = resp.json()

    text_blocks = [
        str(block.get("text", ""))
        for block in data.get("content", [])
        if block.get("type") == "text"
    ]
    usage = data.get("usage") or {}
    return (
        "\n".join(text_blocks).strip(),
        usage.get("input_tokens"),
        usage.get("output_tokens"),
        None,
    )


def _invoke_gemini_interactions(
    profile: ModelProfile, system_prompt: str, user_prompt: str
) -> tuple[str, int | None, int | None, int | None]:
    from google import genai

    client = genai.Client()
    kwargs: dict[str, Any] = {
        "model": profile.model,
        "system_instruction": system_prompt,
        "input": user_prompt,
        "store": False,
    }
    if profile.thinking_level:
        kwargs["generation_config"] = {"thinking_level": profile.thinking_level}

    interaction = client.interactions.create(**kwargs)
    text = (interaction.output_text or "").strip()
    usage = getattr(interaction, "usage", None)
    in_tok = getattr(usage, "total_input_tokens", None) if usage else None
    out_tok = getattr(usage, "total_output_tokens", None) if usage else None
    think_tok = getattr(usage, "total_thought_tokens", None) if usage else None
    return text, in_tok, out_tok, think_tok


def invoke_profile(profile: ModelProfile, system_prompt: str, user_prompt: str) -> ModelResult:
    """Invoke any configured provider profile and return unified text + usage + cost metadata."""
    t0 = time.perf_counter()
    if profile.provider == "openai_compat":
        text, in_tok, out_tok, think_tok = _invoke_openai_compat(profile, system_prompt, user_prompt)
    elif profile.provider == "anthropic":
        text, in_tok, out_tok, think_tok = _invoke_anthropic(profile, system_prompt, user_prompt)
    elif profile.provider == "gemini_interactions":
        text, in_tok, out_tok, think_tok = _invoke_gemini_interactions(profile, system_prompt, user_prompt)
    else:
        raise ValueError(f"Unsupported provider '{profile.provider}' in profile '{profile.name}'.")
    elapsed = round(time.perf_counter() - t0, 2)

    cost_usd, cost_note = calculate_cost_usd(
        profile,
        elapsed_s=elapsed,
        input_tokens=in_tok,
        output_tokens=out_tok,
        thinking_tokens=think_tok,
    )
    return ModelResult(
        profile=profile.name,
        provider=profile.provider,
        model=profile.model,
        hosting_label=profile.hosting_label,
        text=text,
        elapsed_s=elapsed,
        input_tokens=in_tok,
        output_tokens=out_tok,
        thinking_tokens=think_tok,
        billing=profile.billing,
        estimated_cost_usd=cost_usd,
        cost_note=cost_note,
    )
