"""Compact v4.0.0 Experiment Progress Dashboard (Option 2 + Plan C Full Spec)."""

from __future__ import annotations

import json
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
MODELS_DIR = ROOT / "paper_study" / "models"
RES_V2 = ROOT / "paper_study" / "results_v2"
RES_V4 = ROOT / "paper_study" / "results_v4"
LEDGER_P = ROOT / "paper_study" / "data" / "api_cost_ledger.json"


def _meta(p: Path) -> dict | None:
    if p.exists():
        return json.loads(p.read_text(encoding="utf-8"))
    return None


def _jsonl_n(p: Path) -> int:
    if not p.exists():
        return 0
    return sum(1 for l in p.read_text(encoding="utf-8").splitlines() if l.strip())


def main() -> int:
    print("================ DEFENSIVE TDS v4.0.0 STATUS (PLAN C) ================")
    if LEDGER_P.exists():
        lg = json.loads(LEDGER_P.read_text(encoding="utf-8"))
        print(f"Cumulative API Spend (v1-v4): ${float(lg.get('total_usd', 0.0)):.6f} / cap ${float(lg.get('budget_cap_usd', 0.0)):.2f}")

    print("\n[1] exec80 Local Models (8 core + M7/D7 + Q3 3B):")
    local_tags = [
        "M0_base_15b", "M1_sft_15b", "M5_selfplay_exec_dpo_15b", "M6_multitask_rpo_15b",
        "D0_deepseek_base", "D5_deepseek_iter_exec_dpo", "D6_deepseek_multitask_rpo", "B1_ollama_7b",
        "M7_toknorm_rpo_15b", "M7_toknorm_rpo_15b_s1337", "M7_toknorm_rpo_15b_s2026",
        "D7_deepseek_toknorm_rpo",
        "Q3_qwen3b_base", "Q3_qwen3b_sft", "Q3_qwen3b_toknorm_rpo",
    ]
    for tag in local_tags:
        m = _meta(RES_V4 / f"exec80_{tag}_meta.json")
        if m:
            print(f"  [DONE] {tag:28s} | Pass@1={m['exec_passed']:2d}/80 ({m['exec_pass_at_1']*100:5.1f}%) | Compile={m['compile_passed']:2d}/80")
        else:
            n = _jsonl_n(RES_V4 / f"exec80_{tag}.jsonl")
            print(f"  [....] {tag:28s} | {n}/80")

    print("\n[2] EGR-2 (2-Turn Compiler Self-Repair on exec80):")
    egr_tags = [
        "M0_base_15b", "M6_multitask_rpo_15b", "M7_toknorm_rpo_15b",
        "D0_deepseek_base", "D6_deepseek_multitask_rpo", "D7_deepseek_toknorm_rpo",
        "B1_ollama_7b", "Q3_qwen3b_base", "Q3_qwen3b_toknorm_rpo",
    ]
    for tag in egr_tags:
        m = _meta(RES_V4 / f"exec80_egr2_{tag}_meta.json")
        if m:
            print(
                f"  [DONE] {tag:28s} | T1={m['turn1_exec_passed']:2d}/80 -> EGR2={m['exec_passed']:2d}/80 "
                f"(+{m['repaired_by_egr2']} tasks, +{m['egr2_gain_pp']:.2f} pp; cmp={m['repaired_from_compile_err']}, tst={m['repaired_from_test_err']})"
            )
        else:
            n = _jsonl_n(RES_V4 / f"exec80_egr2_{tag}.jsonl")
            print(f"  [....] {tag:28s} | {n}/80")

    print("\n[3] New v4.0 Models on oss50 (1,024-tok):")
    oss_tags = [
        "M7_toknorm_rpo_15b_1024", "M7_toknorm_rpo_15b_s1337_1024", "M7_toknorm_rpo_15b_s2026_1024",
        "D7_deepseek_toknorm_rpo_1024",
        "Q3_qwen3b_base_1024", "Q3_qwen3b_sft_1024", "Q3_qwen3b_toknorm_rpo_1024",
    ]
    for tag in oss_tags:
        m = _meta(RES_V2 / f"oss50_{tag}_meta.json")
        if m:
            print(f"  [DONE] {tag:32s} | RLVR={m['mean_rlvr']:.4f} | Compile={m['mean_code_validity_rate']*100:5.2f}% | Stack={m['stack_consistency_rate']*100:5.1f}%")
        else:
            n = _jsonl_n(RES_V2 / f"oss50_{tag}.jsonl")
            print(f"  [....] {tag:32s} | {n}/50")

    print("\n[4] exec80 Cloud 4-Tier (Option 2):")
    for tag in ["A1_gemma4_26b_free", "A2_gemini38_flash", "U1_frontier_hydrogen", "A3_gemini4_neon"]:
        m = _meta(RES_V4 / f"exec80_{tag}_meta.json")
        if m:
            print(f"  [DONE] {tag:24s} | Pass@1={m['exec_passed']:2d}/80 ({m['exec_pass_at_1']*100:5.1f}%) | Cost=${m.get('stage_cost_usd', 0.0):.4f}")
        else:
            n = _jsonl_n(RES_V4 / f"exec80_{tag}.jsonl")
            print(f"  [....] {tag:24s} | {n}/80")

    print("\n[5] Blind LLM Judge v4.0 (6 matchups):")
    bj_p = RES_V2 / "blind_judge_v2_summary.json"
    bj = json.loads(bj_p.read_text(encoding="utf-8")).get("matchups", {}) if bj_p.exists() else {}
    pairs = [
        "M7_toknorm_rpo_15b_1024_vs_M6_multitask_rpo_15b_1024",
        "M7_toknorm_rpo_15b_1024_vs_M5_selfplay_exec_dpo_15b_1024",
        "M7_toknorm_rpo_15b_1024_vs_B1_ollama_7b",
        "D7_deepseek_toknorm_rpo_1024_vs_D6_deepseek_multitask_rpo_1024",
        "Q3_qwen3b_toknorm_rpo_1024_vs_M6_multitask_rpo_15b_1024",
        "Q3_qwen3b_toknorm_rpo_1024_vs_B1_ollama_7b",
    ]
    for k in pairs:
        r = bj.get(k)
        if r:
            print(f"  [DONE] {k:60s} | win={r['primary_win_rate']*100:5.1f}% ({r['primary_wins']}-{r['opponent_wins']})")
        else:
            print(f"  [....] {k}")

    print("======================================================================")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
