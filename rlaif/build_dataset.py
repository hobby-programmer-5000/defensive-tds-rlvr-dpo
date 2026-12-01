"""Defensive RLAIF + RLVR DPO dataset builder with hard USD budget guard.

Vendor-agnostic orchestrator:
  - Uses any profile defined in `tds_models.yaml` for Teacher generation and AI Judge.
  - Supports `--rejected-mode synthetic_weak` (fast, $0 rejected baseline) or `local` (Ollama).
  - Enforces a strict `--budget-usd` hard cap BEFORE every paid API call using Decimal math.
  - Outputs TRL DPOTrainer-compatible JSONL (`prompt`, `chosen`, `rejected`, `metadata`) and
    an exact token/USD audit summary JSON.
"""

from __future__ import annotations

import argparse
import json
import sys
from datetime import datetime, timezone
from decimal import Decimal, ROUND_HALF_UP
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from reviewer.providers import ModelProfile, ModelResult, invoke_profile, load_model_registry
from rlaif.hybrid_judge import (
    TEACHER_REVIEW_SYSTEM_PROMPT,
    combine_verdicts,
    evaluate_pair_rlaif,
    score_rlvr,
)
from rlaif.scenarios import AuditScenario, get_multistack_scenarios

DEFAULT_OUT_JSONL = ROOT / "reports" / "rlaif" / "dpo_dataset.jsonl"
DEFAULT_SUMMARY_OUT = ROOT / "reports" / "rlaif" / "pilot_summary.json"
USD_QUANT = Decimal("0.000001")


def _dec_cost(result: ModelResult | None) -> Decimal:
    if result is None or result.estimated_cost_usd is None:
        return Decimal("0")
    return Decimal(str(result.estimated_cost_usd))


def _quant_usd(value: Decimal) -> float:
    return float(value.quantize(USD_QUANT, rounding=ROUND_HALF_UP))


def _is_paid_profile(profile: ModelProfile) -> bool:
    if profile.billing == "free":
        return False
    if profile.billing == "hourly" and profile.hourly_usd == Decimal("0"):
        return False
    return True


def _load_cached_teachers(path: Path | None) -> dict[str, str]:
    """Load scenario_id -> teacher text from an existing DPO JSONL to avoid re-paying Teacher API."""
    if path is None or not path.exists():
        return {}
    cached: dict[str, str] = {}
    for line in path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line:
            continue
        obj = json.loads(line)
        meta = obj.get("metadata") or {}
        sid = meta.get("scenario_id")
        if sid and isinstance(obj.get("chosen"), str) and obj["chosen"].strip():
            cached[str(sid)] = obj["chosen"]
    return cached


def build_rlaif_dataset(
    *,
    teacher_profile_name: str = "gemini_hydrogen",
    judge_profile_name: str = "gemini_flash_lite",
    student_profile_name: str = "local_ollama_7b",
    rejected_mode: str = "synthetic_weak",
    limit: int = 12,
    budget_usd: Decimal = Decimal("1.00"),
    out_jsonl: Path = DEFAULT_OUT_JSONL,
    summary_out: Path = DEFAULT_SUMMARY_OUT,
    skip_ai_judge: bool = False,
    reuse_teacher_from: Path | None = None,
    registry_path: Path | None = None,
    scenarios: list[AuditScenario] | None = None,
) -> dict[str, Any]:
    """Generate a Defensive RLAIF + RLVR preference dataset under a strict USD cap."""
    if rejected_mode not in ("synthetic_weak", "local"):
        raise ValueError(f"Unsupported rejected_mode '{rejected_mode}'. Use 'synthetic_weak' or 'local'.")
    if budget_usd < Decimal("0"):
        raise ValueError("budget_usd must be >= 0.")

    _, profiles = load_model_registry(registry_path)
    if teacher_profile_name not in profiles:
        raise ValueError(f"Unknown teacher profile '{teacher_profile_name}'. Available: {sorted(profiles)}")
    teacher_profile = profiles[teacher_profile_name]

    judge_profile: ModelProfile | None = None
    if not skip_ai_judge:
        if judge_profile_name not in profiles:
            raise ValueError(f"Unknown judge profile '{judge_profile_name}'. Available: {sorted(profiles)}")
        judge_profile = profiles[judge_profile_name]

    student_profile: ModelProfile | None = None
    if rejected_mode == "local":
        if student_profile_name not in profiles:
            raise ValueError(f"Unknown student profile '{student_profile_name}'. Available: {sorted(profiles)}")
        student_profile = profiles[student_profile_name]

    selected_scenarios = (scenarios if scenarios is not None else get_multistack_scenarios())[: max(0, limit)]
    cached_teachers = _load_cached_teachers(reuse_teacher_from)

    out_jsonl.parent.mkdir(parents=True, exist_ok=True)
    summary_out.parent.mkdir(parents=True, exist_ok=True)

    spent_usd = Decimal("0")
    teacher_cost_usd = Decimal("0")
    judge_cost_usd = Decimal("0")
    student_cost_usd = Decimal("0")

    teacher_in_tok = teacher_out_tok = teacher_think_tok = 0
    judge_in_tok = judge_out_tok = judge_think_tok = 0
    student_in_tok = student_out_tok = student_think_tok = 0

    stopped_by_budget = False
    pair_summaries: list[dict[str, Any]] = []
    chosen_rlvr_scores: list[float] = []
    rejected_rlvr_scores: list[float] = []
    chosen_high_recalls: list[float] = []
    chosen_slop_penalties: list[float] = []

    gold_count = 0
    silver_count = 0
    rlvr_only_count = 0

    with out_jsonl.open("w", encoding="utf-8") as fout:
        for idx, scenario in enumerate(selected_scenarios):
            prompt = scenario.build_prompt()
            if scenario.scenario_id in cached_teachers:
                teacher_res = ModelResult(
                    profile=teacher_profile.name,
                    provider=teacher_profile.provider,
                    model=teacher_profile.model,
                    hosting_label=f"{teacher_profile.hosting_label} (cached)",
                    text=cached_teachers[scenario.scenario_id],
                    elapsed_s=0.0,
                    input_tokens=0,
                    output_tokens=0,
                    thinking_tokens=0,
                    billing="free",
                    estimated_cost_usd=0.0,
                    cost_note=f"Reused cached teacher output from {reuse_teacher_from}",
                )
                t_cost = Decimal("0")
            else:
                if _is_paid_profile(teacher_profile) and spent_usd >= budget_usd:
                    stopped_by_budget = True
                    print(
                        f"[BUDGET STOP] Reached cap ${budget_usd:.4f} (spent ${spent_usd:.6f}) "
                        f"before scenario {idx + 1}/{len(selected_scenarios)} ({scenario.scenario_id})."
                    )
                    break

                teacher_res = invoke_profile(teacher_profile, TEACHER_REVIEW_SYSTEM_PROMPT, prompt)
                t_cost = _dec_cost(teacher_res)
                spent_usd += t_cost
                teacher_cost_usd += t_cost
                teacher_in_tok += teacher_res.input_tokens or 0
                teacher_out_tok += teacher_res.output_tokens or 0
                teacher_think_tok += teacher_res.thinking_tokens or 0

            student_res: ModelResult | None = None
            s_cost = Decimal("0")
            if rejected_mode == "local" and student_profile is not None:
                if _is_paid_profile(student_profile) and spent_usd >= budget_usd:
                    stopped_by_budget = True
                    candidate_2 = scenario.weak_rejected_draft
                    effective_rejected_mode = "synthetic_weak_budget_fallback"
                else:
                    student_res = invoke_profile(student_profile, TEACHER_REVIEW_SYSTEM_PROMPT, prompt)
                    s_cost = _dec_cost(student_res)
                    spent_usd += s_cost
                    student_cost_usd += s_cost
                    student_in_tok += student_res.input_tokens or 0
                    student_out_tok += student_res.output_tokens or 0
                    student_think_tok += student_res.thinking_tokens or 0
                    candidate_2 = student_res.text
                    effective_rejected_mode = f"local:{student_profile.name}"
            else:
                candidate_2 = scenario.weak_rejected_draft
                effective_rejected_mode = "synthetic_weak"

            rlvr_1 = score_rlvr(teacher_res.text, scenario)
            rlvr_2 = score_rlvr(candidate_2, scenario)

            rlaif_verdict = None
            j_cost = Decimal("0")
            if judge_profile is not None:
                if _is_paid_profile(judge_profile) and spent_usd >= budget_usd:
                    stopped_by_budget = True
                    print(
                        f"[BUDGET STOP] Reached cap ${budget_usd:.4f} (spent ${spent_usd:.6f}) "
                        f"before AI Judge on {scenario.scenario_id}; recording RLVR-only verdict."
                    )
                else:
                    rlaif_verdict = evaluate_pair_rlaif(
                        scenario,
                        teacher_res.text,
                        candidate_2,
                        judge_profile,
                        swap_positions=(idx % 2 == 1),
                    )
                    j_cost = _dec_cost(rlaif_verdict.judge_result)
                    spent_usd += j_cost
                    judge_cost_usd += j_cost
                    judge_in_tok += rlaif_verdict.judge_result.input_tokens or 0
                    judge_out_tok += rlaif_verdict.judge_result.output_tokens or 0
                    judge_think_tok += rlaif_verdict.judge_result.thinking_tokens or 0

            fused = combine_verdicts(rlvr_1, rlvr_2, rlaif_verdict)
            if fused["final_winner"] == "candidate_1":
                chosen_text = teacher_res.text
                rejected_text = candidate_2
                chosen_rlvr = rlvr_1
                rejected_rlvr = rlvr_2
                chosen_source = f"teacher:{teacher_profile.name}"
                rejected_source = effective_rejected_mode
            else:
                chosen_text = candidate_2
                rejected_text = teacher_res.text
                chosen_rlvr = rlvr_2
                rejected_rlvr = rlvr_1
                chosen_source = effective_rejected_mode
                rejected_source = f"teacher:{teacher_profile.name}"

            quality_tier = fused["quality_tier"]
            if quality_tier == "gold":
                gold_count += 1
            elif quality_tier == "silver_disagreement":
                silver_count += 1
            else:
                rlvr_only_count += 1

            chosen_rlvr_scores.append(chosen_rlvr.total_score)
            rejected_rlvr_scores.append(rejected_rlvr.total_score)
            chosen_high_recalls.append(chosen_rlvr.high_fact_recall)
            chosen_slop_penalties.append(chosen_rlvr.slop_penalty)

            pair_cost = t_cost + s_cost + j_cost
            record = {
                "prompt": prompt,
                "chosen": chosen_text,
                "rejected": rejected_text,
                "metadata": {
                    "scenario_id": scenario.scenario_id,
                    "stack": scenario.stack,
                    "title": scenario.title,
                    "teacher_profile": teacher_profile.name,
                    "teacher_model": teacher_profile.model,
                    "judge_profile": None if rlaif_verdict is None else judge_profile.name if judge_profile else None,
                    "judge_model": None if rlaif_verdict is None else judge_profile.model if judge_profile else None,
                    "rejected_mode": effective_rejected_mode,
                    "chosen_source": chosen_source,
                    "rejected_source": rejected_source,
                    "quality_tier": quality_tier,
                    "agreement": fused["agreement"],
                    "final_winner": fused["final_winner"],
                    "combined_1": fused["combined_1"],
                    "combined_2": fused["combined_2"],
                    "rlvr_chosen_score": chosen_rlvr.total_score,
                    "rlvr_rejected_score": rejected_rlvr.total_score,
                    "rlvr_1": fused["rlvr_1"],
                    "rlvr_2": fused["rlvr_2"],
                    "rlaif": fused["rlaif"],
                    "teacher_usage": teacher_res.to_metadata_dict(),
                    "student_usage": None if student_res is None else student_res.to_metadata_dict(),
                    "judge_usage": None if rlaif_verdict is None else rlaif_verdict.judge_result.to_metadata_dict(),
                    "pair_cost_usd": _quant_usd(pair_cost),
                },
            }
            fout.write(json.dumps(record, ensure_ascii=False) + "\n")
            fout.flush()

            pair_summaries.append(
                {
                    "scenario_id": scenario.scenario_id,
                    "stack": scenario.stack,
                    "quality_tier": quality_tier,
                    "agreement": fused["agreement"],
                    "chosen_source": chosen_source,
                    "rlvr_chosen": chosen_rlvr.total_score,
                    "rlvr_rejected": rejected_rlvr.total_score,
                    "chosen_high_recall": chosen_rlvr.high_fact_recall,
                    "chosen_missed_facts": chosen_rlvr.missed_facts,
                    "chosen_slop_penalty": chosen_rlvr.slop_penalty,
                    "rlaif_scores": (
                        None
                        if rlaif_verdict is None
                        else {
                            "score_1": rlaif_verdict.score_1,
                            "score_2": rlaif_verdict.score_2,
                            "winner_label": rlaif_verdict.winner_label,
                            "swapped": rlaif_verdict.swapped,
                            "reason": rlaif_verdict.reason,
                        }
                    ),
                    "teacher_elapsed_s": teacher_res.elapsed_s,
                    "judge_elapsed_s": None if rlaif_verdict is None else rlaif_verdict.judge_result.elapsed_s,
                    "pair_cost_usd": _quant_usd(pair_cost),
                }
            )

            judge_str = (
                "RLVR-only"
                if rlaif_verdict is None
                else f"Judge {rlaif_verdict.score_1}v{rlaif_verdict.score_2} (swap={rlaif_verdict.swapped})"
            )
            print(
                f"[{idx + 1}/{len(selected_scenarios)}] {scenario.scenario_id} | {quality_tier} | "
                f"RLVR {chosen_rlvr.total_score:.2f} vs {rejected_rlvr.total_score:.2f} | "
                f"{judge_str} | pair=${_quant_usd(pair_cost):.5f} | cum=${_quant_usd(spent_usd):.5f}/${budget_usd:.2f}"
            )

            if stopped_by_budget:
                break

    pairs_generated = len(pair_summaries)
    judged_pairs = gold_count + silver_count
    agreement_rate_pct = round((gold_count / judged_pairs) * 100.0, 2) if judged_pairs else None
    avg_chosen = round(sum(chosen_rlvr_scores) / pairs_generated, 4) if pairs_generated else 0.0
    avg_rejected = round(sum(rejected_rlvr_scores) / pairs_generated, 4) if pairs_generated else 0.0
    avg_high_recall = round(sum(chosen_high_recalls) / pairs_generated, 4) if pairs_generated else 0.0
    avg_slop = round(sum(chosen_slop_penalties) / pairs_generated, 4) if pairs_generated else 0.0

    remaining_usd = max(Decimal("0"), budget_usd - spent_usd)

    summary = {
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "config": {
            "teacher_profile": teacher_profile.name,
            "teacher_model": teacher_profile.model,
            "teacher_thinking_level": teacher_profile.thinking_level or "default",
            "judge_profile": None if judge_profile is None else judge_profile.name,
            "judge_model": None if judge_profile is None else judge_profile.model,
            "judge_thinking_level": None if judge_profile is None else (judge_profile.thinking_level or "default"),
            "rejected_mode": rejected_mode,
            "skip_ai_judge": skip_ai_judge,
            "budget_usd": _quant_usd(budget_usd),
        },
        "metrics": {
            "scenarios_requested": len(selected_scenarios),
            "pairs_generated": pairs_generated,
            "gold_agreement_count": gold_count,
            "silver_disagreement_count": silver_count,
            "rlvr_only_count": rlvr_only_count,
            "agreement_rate_pct": agreement_rate_pct,
            "avg_chosen_rlvr": avg_chosen,
            "avg_rejected_rlvr": avg_rejected,
            "avg_rlvr_margin": round(avg_chosen - avg_rejected, 4),
            "avg_chosen_high_recall": avg_high_recall,
            "avg_chosen_slop_penalty": avg_slop,
        },
        "usage": {
            "teacher": {
                "input_tokens": teacher_in_tok,
                "output_tokens": teacher_out_tok,
                "thinking_tokens": teacher_think_tok,
                "cost_usd": _quant_usd(teacher_cost_usd),
            },
            "judge": {
                "input_tokens": judge_in_tok,
                "output_tokens": judge_out_tok,
                "thinking_tokens": judge_think_tok,
                "cost_usd": _quant_usd(judge_cost_usd),
            },
            "student": {
                "input_tokens": student_in_tok,
                "output_tokens": student_out_tok,
                "thinking_tokens": student_think_tok,
                "cost_usd": _quant_usd(student_cost_usd),
            },
            "total_input_tokens": teacher_in_tok + judge_in_tok + student_in_tok,
            "total_output_tokens": teacher_out_tok + judge_out_tok + student_out_tok,
            "total_thinking_tokens": teacher_think_tok + judge_think_tok + student_think_tok,
            "total_cost_usd": _quant_usd(spent_usd),
            "budget_usd": _quant_usd(budget_usd),
            "budget_remaining_usd": _quant_usd(remaining_usd),
            "stopped_by_budget": stopped_by_budget,
        },
        "artifacts": {
            "dpo_dataset_jsonl": str(out_jsonl),
            "pilot_summary_json": str(summary_out),
        },
        "pairs": pair_summaries,
    }
    summary_out.write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
    return summary


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Build Defensive RLAIF + RLVR DPO dataset with hard USD cap.")
    parser.add_argument("--teacher-profile", default="gemini_hydrogen", help="Teacher profile from tds_models.yaml")
    parser.add_argument("--judge-profile", default="gemini_flash_lite", help="AI Judge profile from tds_models.yaml")
    parser.add_argument("--student-profile", default="local_ollama_7b", help="Local student profile (if --rejected-mode local)")
    parser.add_argument(
        "--rejected-mode",
        choices=("synthetic_weak", "local"),
        default="synthetic_weak",
        help="How rejected drafts are sourced (default: synthetic_weak).",
    )
    parser.add_argument("--limit", type=int, default=12, help="Number of scenarios to run (1..12, default: 12).")
    parser.add_argument("--budget-usd", type=str, default="1.00", help="Hard USD budget cap (default: 1.00).")
    parser.add_argument("--out-jsonl", type=Path, default=DEFAULT_OUT_JSONL, help="Output DPO JSONL path.")
    parser.add_argument("--summary-out", type=Path, default=DEFAULT_SUMMARY_OUT, help="Output summary JSON path.")
    parser.add_argument("--skip-ai-judge", action="store_true", help="Skip AI Judge and score with $0 RLVR only.")
    parser.add_argument(
        "--reuse-teacher-from",
        type=Path,
        default=None,
        help="Optional existing DPO JSONL to reuse cached Teacher responses ($0 teacher cost).",
    )
    parser.add_argument("--registry", type=Path, default=None, help="Optional custom tds_models.yaml path.")
    args = parser.parse_args(argv)

    summary = build_rlaif_dataset(
        teacher_profile_name=args.teacher_profile,
        judge_profile_name=args.judge_profile,
        student_profile_name=args.student_profile,
        rejected_mode=args.rejected_mode,
        limit=args.limit,
        budget_usd=Decimal(args.budget_usd),
        out_jsonl=args.out_jsonl,
        summary_out=args.summary_out,
        skip_ai_judge=args.skip_ai_judge,
        reuse_teacher_from=args.reuse_teacher_from,
        registry_path=args.registry,
    )
    print(
        f"\n[DONE] pairs={summary['metrics']['pairs_generated']} | "
        f"gold={summary['metrics']['gold_agreement_count']} | "
        f"agreement={summary['metrics']['agreement_rate_pct']}% | "
        f"total_cost=${summary['usage']['total_cost_usd']:.6f} / ${summary['usage']['budget_usd']:.2f} | "
        f"stopped_by_budget={summary['usage']['stopped_by_budget']}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
