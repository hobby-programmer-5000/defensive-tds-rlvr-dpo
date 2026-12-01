"""Vendor-agnostic Defensive Code Reviewer & TDS Test Generator CLI.

Select any configured model profile from `tds_models.yaml` via `--profile` or `LLM_PROFILE`:
  - local_ollama_7b          (Local Ollama, $0 marginal)
  - rented_gpu_vllm_30b      (Rented 24GB GPU via vLLM/Ollama, hourly billing)
  - openai_compat_commercial (OpenAI / OpenRouter / LiteLLM, token billing)
  - anthropic_commercial     (Anthropic Messages API, token billing)
  - gemini_hydrogen / ...    (Google Gemini Interactions API, token/free billing)
"""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
from dataclasses import asdict, replace
from pathlib import Path
from typing import Any

import httpx

from reviewer.providers import (
    ModelProfile,
    ModelResult,
    invoke_profile,
    load_model_registry,
)
from security.static_guard import scan_paths

DEFENSIVE_REVIEW_SYSTEM_PROMPT = """You are a senior defensive application security engineer performing a secure code review aligned with OWASP ASVS.
Rules:
1. Focus strictly on DEFENSIVE verification: missing authentication/authorization checks, parameterized SQL hygiene, DTO sensitive-field filtering, secure headers, input validation, and error handling.
2. Never output exploit payloads, attack scripts, or offensive instructions.
3. Be concise and grounded ONLY in the provided source code and static analysis output.
4. Structure your response in Korean Markdown with three short sections:
   - 요약 (전반적 방어 수준)
   - 확인된 강점 또는 개선 권장 사항 (파일명/함수명 기준)
   - 추가하면 좋은 방어형 pytest 불변식 체크리스트 (최대 3개)
"""

AUDIT_SYNTHESIS_SYSTEM_PROMPT = """You are a senior defensive application security architect reviewing automated static audit results (AST SAST + FastAPI policy audit + route inventory) for a real-world backend repository.
Rules:
1. Rely STRICTLY on the facts inside the provided JSON audit report. Never invent files, functions, or vulnerabilities not present in the JSON.
2. Never output exploit payloads or offensive attack steps.
3. Produce a concise Korean Markdown executive review with 3 sections:
   - 종합 보안 평가 (발견된 강점과 위험 요약)
   - 우선순위별 방어 개선 액션 (파일:라인과 구체적 방어 패치 방향)
   - CI/CD에 추가할 방어형 TDS 테스트 제안 (최대 3개, 실제 라우트 경로 기준)
"""

DEFENSIVE_TESTGEN_SYSTEM_PROMPT = """You are a defensive QA engineer writing pytest security invariant tests for FastAPI applications.
Rules:
1. Generate ONLY defensive unit/integration test cases verifying security contracts:
   - Unauthenticated access returns 401
   - Unauthorized role or cross-owner access returns 403
   - Sensitive internal DB columns are absent from JSON responses
   - Strict input schema rejects unexpected extra fields (422)
   - Baseline HTTP security headers are present
2. Never generate offensive exploit payloads or attack tools.
3. Output clean, minimal Python pytest code that reuses TestClient and standard fixtures.
"""


def resolve_active_profile(
    profile_name: str | None = None,
    registry_path: Path | None = None,
) -> ModelProfile:
    """Resolve active ModelProfile from tds_models.yaml with optional env overrides."""
    default_name, profiles = load_model_registry(registry_path)
    chosen_name = profile_name or os.getenv("LLM_PROFILE") or default_name
    if chosen_name not in profiles:
        available = ", ".join(sorted(profiles))
        raise KeyError(f"Unknown model profile '{chosen_name}'. Available profiles: {available}")

    profile = profiles[chosen_name]
    overrides: dict[str, Any] = {}
    if os.getenv("LLM_MODEL"):
        overrides["model"] = os.getenv("LLM_MODEL", profile.model)
    if os.getenv("LLM_BASE_URL"):
        overrides["base_url"] = os.getenv("LLM_BASE_URL", profile.base_url).rstrip("/")
        overrides["base_url_env"] = ""
    if os.getenv("LLM_API_KEY"):
        overrides["api_key_default"] = os.getenv("LLM_API_KEY", profile.api_key_default)
        overrides["api_key_env"] = ""
    if os.getenv("LLM_MAX_TOKENS"):
        overrides["max_tokens"] = int(os.getenv("LLM_MAX_TOKENS", str(profile.max_tokens)))
    if os.getenv("LLM_TIMEOUT"):
        overrides["timeout_s"] = float(os.getenv("LLM_TIMEOUT", str(profile.timeout_s)))

    return replace(profile, **overrides) if overrides else profile


def get_llm_config(profile_name: str | None = None) -> dict[str, Any]:
    """Backwards-compatible summary of active LLM endpoint configuration."""
    p = resolve_active_profile(profile_name)
    return {
        "profile": p.name,
        "provider": p.provider,
        "base_url": p.resolved_base_url() or f"<{p.provider}>",
        "model": p.model,
        "hosting_label": p.hosting_label,
        "billing": p.billing,
        "timeout": p.timeout_s,
        "max_tokens": p.max_tokens,
    }


def collect_target_code(target: Path, use_git_diff: bool = False) -> str:
    """Collect either git diff or file contents (truncated safely for smaller models)."""
    if use_git_diff:
        result = subprocess.run(
            ["git", "diff", "HEAD"],
            capture_output=True,
            text=True,
            check=False,
        )
        diff_text = result.stdout.strip()
        if diff_text:
            return diff_text[:12_000]

    chunks: list[str] = []
    files = [target] if target.is_file() else sorted(target.rglob("*.py"))
    for py_file in files:
        if any(part in {".venv", "__pycache__", ".git"} for part in py_file.parts):
            continue
        content = py_file.read_text(encoding="utf-8")
        chunks.append(f"### FILE: {py_file.as_posix()}\n```python\n{content}\n```")
    return "\n\n".join(chunks)[:14_000]


def run_review(
    target: Path,
    use_git_diff: bool = False,
    offline: bool = False,
    profile_name: str | None = None,
) -> str:
    findings = scan_paths([target])
    sast_json = json.dumps([asdict(f) for f in findings], indent=2, ensure_ascii=False)

    if offline:
        return (
            "[tds_reviewer] Offline mode enabled (LLM call skipped).\n"
            f"Deterministic SAST findings ({len(findings)}):\n{sast_json}"
        )

    code_context = collect_target_code(target, use_git_diff=use_git_diff)
    user_prompt = (
        "아래는 대상 소스 코드와 정적 보안 분석(AST SAST) 결과입니다.\n\n"
        f"## 정적 분석 결과 (JSON)\n```json\n{sast_json}\n```\n\n"
        f"## 소스 코드\n{code_context}\n"
    )
    profile = resolve_active_profile(profile_name)
    res = invoke_profile(profile, DEFENSIVE_REVIEW_SYSTEM_PROMPT, user_prompt)
    return res.text


def review_audit_report_with_meta(
    audit_payload: dict[str, Any],
    *,
    profile_name: str | None = None,
    registry_path: Path | None = None,
) -> ModelResult:
    """Synthesize structured audit JSON using any configured provider profile and return usage/cost."""
    compact_json = json.dumps(audit_payload, indent=2, ensure_ascii=False)[:10_000]
    user_prompt = (
        "아래는 실제 저장소에 대해 결정론적 AST 정적 분석(SAST)과 "
        "방어 정책 감사(Route Auth Inventory, CORS/헤더/토큰/DTO)를 수행한 JSON 결과입니다.\n"
        "이 팩트에만 근거해 방어 관점의 개선 리포트를 작성해 주세요.\n\n"
        f"```json\n{compact_json}\n```"
    )
    profile = resolve_active_profile(profile_name, registry_path=registry_path)
    return invoke_profile(profile, AUDIT_SYNTHESIS_SYSTEM_PROMPT, user_prompt)


def review_audit_report(
    audit_payload: dict[str, Any],
    offline: bool = False,
    profile_name: str | None = None,
) -> str:
    """Return synthesized Markdown string for an audit JSON payload."""
    if offline:
        return "[tds_reviewer] Offline mode enabled (audit synthesis skipped)."
    return review_audit_report_with_meta(audit_payload, profile_name=profile_name).text


def run_testgen(
    target: Path,
    offline: bool = False,
    profile_name: str | None = None,
) -> str:
    if offline:
        return "[tds_reviewer] Offline mode enabled (test generation skipped)."
    code_context = collect_target_code(target, use_git_diff=False)
    user_prompt = (
        "아래 FastAPI 애플리케이션 코드를 읽고, 보안 불변식을 검증하는 방어형 pytest 테스트 코드 초안을 작성해 주세요.\n\n"
        f"{code_context}\n"
    )
    profile = resolve_active_profile(profile_name)
    return invoke_profile(profile, DEFENSIVE_TESTGEN_SYSTEM_PROMPT, user_prompt).text


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Vendor-agnostic defensive code reviewer & TDS test generator."
    )
    parser.add_argument("--profile", type=str, default=None, help="Profile name from tds_models.yaml")
    sub = parser.add_subparsers(dest="command", required=True)

    p_review = sub.add_parser("review", help="Run OWASP-aligned defensive code review")
    p_review.add_argument("target", type=Path, help="File or directory to review")
    p_review.add_argument("--git-diff", action="store_true", help="Prefer `git diff HEAD`")
    p_review.add_argument("--offline", action="store_true", help="Skip LLM call and run SAST only")

    p_gen = sub.add_parser("gen-tests", help="Generate defensive pytest security test draft")
    p_gen.add_argument("target", type=Path, help="Target Python file or directory")
    p_gen.add_argument("--offline", action="store_true", help="Skip LLM call")

    args = parser.parse_args()
    cfg = get_llm_config(args.profile)
    print(
        f"[tds_reviewer] profile={cfg['profile']} provider={cfg['provider']} "
        f"model={cfg['model']} billing={cfg['billing']}",
        file=sys.stderr,
    )

    try:
        if args.command == "review":
            output = run_review(
                args.target,
                use_git_diff=args.git_diff,
                offline=args.offline,
                profile_name=args.profile,
            )
        else:
            output = run_testgen(args.target, offline=args.offline, profile_name=args.profile)
        print(output)
        return 0
    except (httpx.HTTPError, ValueError, KeyError) as exc:
        print(
            f"[tds_reviewer] Model invocation failed ({exc}). "
            "Verify tds_models.yaml / API keys or run with --offline.",
            file=sys.stderr,
        )
        return 2


if __name__ == "__main__":
    sys.exit(main())
