"""Vendor-agnostic Benchmark & Fact-Recall Scorer with unified token/hourly cost tracking.

Supports:
  1. Running live comparisons across ANY profiles declared in `tds_models.yaml`
     (--profiles local_ollama_7b rented_gpu_vllm_30b openai_compat_commercial ...)
  2. Persisting normalized results to `reports/benchmarks/results.json` so HTML reports
     render dynamically with zero hardcoded model names.
  3. Scoring existing saved Markdown review files offline (--score-file / --import-existing).
"""

from __future__ import annotations

import argparse
import json
import sys
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from reviewer.providers import load_model_registry
from reviewer.tds_reviewer import review_audit_report_with_meta


@dataclass(frozen=True)
class FactCriterion:
    fact_id: str
    description: str
    required_any_groups: tuple[tuple[str, ...], ...]


def build_ground_truth_criteria(audit_json: dict[str, Any]) -> list[FactCriterion]:
    """Derive deterministic ground-truth fact checkpoints from an audit JSON file."""
    criteria: list[FactCriterion] = []

    for finding in audit_json.get("sast_findings", []):
        rule_id = finding.get("rule_id", "")
        file_name = Path(finding.get("file", "")).name
        if rule_id == "TDS-SAST-005":
            criteria.append(
                FactCriterion(
                    fact_id="SAST-JINJA-AUTOESCAPE",
                    description=f"Correctly identifies Jinja2 autoescape issue in {file_name}",
                    required_any_groups=((file_name.lower(),), ("jinja", "autoescape", "xss")),
                )
            )
        elif rule_id == "TDS-SAST-006" and not any(c.fact_id == "SAST-ASSERT" for c in criteria):
            criteria.append(
                FactCriterion(
                    fact_id="SAST-ASSERT",
                    description="Mentions assert usage in production code",
                    required_any_groups=(("assert",),),
                )
            )

    policy_findings = audit_json.get("fastapi_policy_audit", {}).get("policy_findings", [])
    for pf in policy_findings:
        rid = pf.get("rule_id", "")
        if rid == "TDS-FASTAPI-001":
            criteria.append(
                FactCriterion(
                    fact_id="POLICY-CORS",
                    description="Identifies CORSMiddleware wildcard methods/headers policy",
                    required_any_groups=(("cors",), ("allow_methods", "allow_headers", "와일드카드", "wildcard")),
                )
            )
        elif rid == "TDS-FASTAPI-002":
            criteria.append(
                FactCriterion(
                    fact_id="POLICY-SEC-HEADERS",
                    description="Identifies missing HTTP security headers middleware",
                    required_any_groups=(("보안 헤더", "security header", "x-content-type-options", "x-frame-options"),),
                )
            )
        elif rid == "TDS-FASTAPI-003":
            criteria.append(
                FactCriterion(
                    fact_id="POLICY-TOKEN-TTL",
                    description="Identifies long ACCESS_TOKEN_EXPIRE_MINUTES TTL",
                    required_any_groups=(
                        ("access_token_expire_minutes", "토큰 만료", "token"),
                        ("config.py", "8일", "11520", "재설정", "단축"),
                    ),
                )
            )

    public_routes = audit_json.get("fastapi_policy_audit", {}).get("public_routes", [])
    if any("private" in r.get("path", "") for r in public_routes):
        criteria.append(
            FactCriterion(
                fact_id="ROUTE-PRIVATE-CHECK",
                description="Reviews conditional/public /private/users/ exposure boundary",
                required_any_groups=(("private",),),
            )
        )

    return criteria


def score_review_text(review_text: str, criteria: list[FactCriterion]) -> dict[str, Any]:
    """Compute deterministic Fact Recall score and truncation heuristic."""
    lowered = review_text.lower()
    matched: list[str] = []
    missed: list[str] = []

    for c in criteria:
        ok = all(any(tok in lowered for tok in group) for group in c.required_any_groups)
        if ok:
            matched.append(c.fact_id)
        else:
            missed.append(c.fact_id)

    total = len(criteria)
    recall = (len(matched) / total * 100.0) if total else 100.0
    stripped = review_text.rstrip()
    likely_truncated = bool(stripped) and not stripped.endswith((".", "다", "다.", "`", ")", "!", "?"))

    return {
        "matched": matched,
        "missed": missed,
        "matched_count": len(matched),
        "total_criteria": total,
        "fact_recall_pct": round(recall, 1),
        "char_len": len(review_text),
        "likely_truncated": likely_truncated,
    }


def _format_cost_display(cost_usd: float | None, cost_note: str) -> str:
    if cost_usd is None:
        return cost_note or "N/A"
    if cost_usd == 0.0:
        return "$0.00"
    return f"${cost_usd:.4f}"


def save_benchmark_results(results_out: Path, entries: list[dict[str, Any]], audit_json_path: str) -> None:
    results_out.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "generated_at": datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M UTC"),
        "audit_json": audit_json_path,
        "entries": entries,
    }
    results_out.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")


def import_existing_markdown_reviews(
    audit_data: dict[str, Any],
    reports_dir: Path,
) -> list[dict[str, Any]]:
    """Convert already-saved review Markdown files into dynamic results.json with 0 API calls."""
    criteria = build_ground_truth_criteria(audit_data)
    seeds = [
        (
            "local_ollama_7b",
            "openai_compat",
            "qwen2.5:7b-instruct",
            "Local Ollama · 8GB VRAM",
            "~110s",
            "hourly",
            0.0,
            "Self-hosted ($0 marginal)",
            reports_dir / "llm_review_fastapi_template.md",
        ),
        (
            "gemma4_26b_free",
            "gemini_interactions",
            "gemma-4-26b-a4b-it",
            "Gemini API · Free Tier",
            "53.3s",
            "free",
            0.0,
            "Free tier ($0; data used per Free terms)",
            reports_dir / "benchmarks" / "bench_gemma-4-26b-a4b-it.md",
        ),
        (
            "gemini_hydrogen",
            "gemini_interactions",
            "gemini-4-hydrogen",
            "Gemini API · Paid Tier",
            "16.0s",
            "token",
            None,
            "Est. $0.031~$0.081 (prior run)",
            reports_dir / "benchmarks" / "bench_gemini-4-hydrogen.md",
        ),
        (
            "gemini_neon",
            "gemini_interactions",
            "gemini-4-neon",
            "Gemini API · Paid Tier",
            "41.5s",
            "token",
            None,
            "Est. $0.062~$0.162 (prior run)",
            reports_dir / "benchmarks" / "bench_gemini-4-neon.md",
        ),
    ]
    entries: list[dict[str, Any]] = []
    for profile, provider, model, hosting, latency, billing, cost_usd, cost_note, md_path in seeds:
        if not md_path.exists():
            continue
        text = md_path.read_text(encoding="utf-8")
        scored = score_review_text(text, criteria)
        rel_md = md_path.relative_to(ROOT).as_posix() if str(md_path).startswith(str(ROOT)) else str(md_path)
        entries.append(
            {
                "profile": profile,
                "provider": provider,
                "model": model,
                "label": f"{model} ({hosting})",
                "hosting_label": hosting,
                "elapsed_display": latency,
                "billing": billing,
                "input_tokens": None,
                "output_tokens": None,
                "thinking_tokens": None,
                "estimated_cost_usd": cost_usd,
                "cost_display": _format_cost_display(cost_usd, cost_note),
                "cost_note": cost_note,
                "markdown_file": rel_md,
                **scored,
            }
        )
    return entries


def main() -> int:
    parser = argparse.ArgumentParser(description="Vendor-agnostic LLM Defensive Reviewer Benchmark.")
    parser.add_argument("--audit-json", type=Path, required=True, help="Ground-truth audit JSON path")
    parser.add_argument("--registry", type=Path, default=None, help="Optional custom tds_models.yaml path")
    parser.add_argument(
        "--profiles",
        nargs="*",
        help="Model profile names from tds_models.yaml to execute live",
    )
    parser.add_argument("--score-file", type=Path, help="Score a single saved Markdown file offline")
    parser.add_argument(
        "--import-existing",
        action="store_true",
        help="Build results.json from already-saved review Markdown files (0 API calls)",
    )
    parser.add_argument("--save-dir", type=Path, default=Path("reports/benchmarks"))
    parser.add_argument("--results-out", type=Path, default=Path("reports/benchmarks/results.json"))
    args = parser.parse_args()

    audit_path = args.audit_json if args.audit_json.is_absolute() else (ROOT / args.audit_json)
    audit_data = json.loads(audit_path.read_text(encoding="utf-8"))
    criteria = build_ground_truth_criteria(audit_data)

    entries: list[dict[str, Any]] = []

    if args.import_existing:
        entries.extend(import_existing_markdown_reviews(audit_data, ROOT / "reports"))

    if args.score_file:
        review_path = args.score_file if args.score_file.is_absolute() else (ROOT / args.score_file)
        text = review_path.read_text(encoding="utf-8")
        scored = score_review_text(text, criteria)
        rel_md = review_path.relative_to(ROOT).as_posix() if str(review_path).startswith(str(ROOT)) else str(review_path)
        entries.append(
            {
                "profile": review_path.stem,
                "provider": "saved_file",
                "model": review_path.name,
                "label": review_path.name,
                "hosting_label": "Saved Markdown",
                "elapsed_display": "-",
                "billing": "free",
                "input_tokens": None,
                "output_tokens": None,
                "thinking_tokens": None,
                "estimated_cost_usd": None,
                "cost_display": "-",
                "cost_note": "Offline file scoring",
                "markdown_file": rel_md,
                **scored,
            }
        )

    if args.profiles:
        _, available_profiles = load_model_registry(args.registry)
        save_dir = args.save_dir if args.save_dir.is_absolute() else (ROOT / args.save_dir)
        save_dir.mkdir(parents=True, exist_ok=True)

        for prof_name in args.profiles:
            if prof_name not in available_profiles:
                print(f"[ERROR] Profile '{prof_name}' not found in tds_models.yaml.", file=sys.stderr)
                return 2
            res = review_audit_report_with_meta(
                audit_data,
                profile_name=prof_name,
                registry_path=args.registry,
            )
            scored = score_review_text(res.text, criteria)
            safe_fname = f"bench_{res.profile}.md"
            md_file = save_dir / safe_fname
            md_file.write_text(res.text, encoding="utf-8")
            rel_md = md_file.relative_to(ROOT).as_posix() if str(md_file).startswith(str(ROOT)) else str(md_file)
            entries.append(
                {
                    "profile": res.profile,
                    "provider": res.provider,
                    "model": res.model,
                    "label": f"{res.model} ({res.hosting_label})",
                    "hosting_label": res.hosting_label,
                    "elapsed_display": f"{res.elapsed_s}s",
                    "billing": res.billing,
                    "input_tokens": res.input_tokens,
                    "output_tokens": res.output_tokens,
                    "thinking_tokens": res.thinking_tokens,
                    "estimated_cost_usd": res.estimated_cost_usd,
                    "cost_display": _format_cost_display(res.estimated_cost_usd, res.cost_note),
                    "cost_note": res.cost_note,
                    "markdown_file": rel_md,
                    **scored,
                }
            )

    if entries:
        out_path = args.results_out if args.results_out.is_absolute() else (ROOT / args.results_out)
        save_benchmark_results(out_path, entries, str(args.audit_json))

    print(f"# Vendor-Agnostic Reviewer Benchmark ({len(criteria)} ground-truth criteria)\n")
    print("| Profile / Model | Billing | Elapsed | Est. Cost | Fact Recall | Matched | Missed |")
    print("| :--- | :---: | :---: | :--- | :---: | :---: | :--- |")
    for e in entries:
        missed_str = ", ".join(e["missed"]) if e["missed"] else "None"
        print(
            f"| `{e['label']}` | `{e['billing']}` | {e['elapsed_display']} | {e['cost_display']} "
            f"| **{e['fact_recall_pct']}%** | {e['matched_count']}/{e['total_criteria']} | `{missed_str}` |"
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
