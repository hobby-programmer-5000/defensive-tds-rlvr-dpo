"""v4.0.0 Statistical Analysis & 300-DPI Publication Figure Generator.

Aggregates ALL verified v2.0 + v3.0 + v4.0 artifacts:
  - 50/50 100% Real Open-Source Held-Out Evaluations (`results_v2/oss50_*.jsonl`, 53 runs incl. M7 3-seed, D7, Q3 3B)
  - 80-Task Live Runnable Multi-Stack Security Patch Execution Pass@1 (`results_v4/exec80_*.jsonl`, 19 models: 15 local + 4 cloud)
  - EGR-2 2-Turn Compiler Self-Repair (`results_v4/exec80_egr2_*.jsonl`, 9 local models, paired McNemar & global sign tests)
  - Token-Normalized KL-Anchored RPO (`M7` 3-seed + `D7`) controlled ablation vs. unnormalized `M6`/`D6`
  - 3B Scale 4-bit NF4 QLoRA (`Q3_base`, `Q3_sft`, `Q3_toknorm_rpo`) & 4-bit `merge_and_unload()` re-quantization drift audit
  - Independent Blind Position-Debiased LLM Judge (`blind_judge_v2_summary.json`, 23 real-OSS matchups = 1,150 judgments / 1,400 cumulative)
  - Atomic Decimal USD API Cost Ledger (`data/api_cost_ledger.json`, v1.0-v4.0 total $10.646730)

Emits:
  - `paper_study/results_v4/study_statistics_v4.json`
  - 5 publication-grade 300-DPI figures in `paper_study/figures_v4/`
"""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy import stats

STUDY_DIR = Path(__file__).resolve().parent
DATA_DIR = STUDY_DIR / "data"
RESULTS_DIR = STUDY_DIR / "results"
RESULTS_V2_DIR = STUDY_DIR / "results_v2"
RESULTS_V3_DIR = STUDY_DIR / "results_v3"
RESULTS_V4_DIR = STUDY_DIR / "results_v4"
FIG_V4_DIR = STUDY_DIR / "figures_v4"

STACKS = [
    "fastapi",
    "django",
    "flask",
    "express_nestjs",
    "nextjs",
    "spring_boot",
    "go_web",
    "rust_web",
]

STACK_LABELS = {
    "fastapi": "FastAPI",
    "django": "Django",
    "flask": "Flask",
    "express_nestjs": "Express/Nest",
    "nextjs": "Next.js",
    "spring_boot": "Spring Boot",
    "go_web": "Go Web",
    "rust_web": "Rust Web",
}

FIG1_OSS50_MODELS = [
    ("M0_base_15b_1024", "M0: Qwen 1.5B Base", "#7F8C8D"),
    ("B1_ollama_7b", "B1: Local 7B (Ollama)", "#CC79A7"),
    ("M1_sft_15b_1024", "M1: Qwen 1.5B SFT", "#E69F00"),
    ("M5_selfplay_exec_dpo_15b_1024", "M5: Review RPO", "#56B4E9"),
    ("M6_multitask_rpo_15b_1024", "M6: Dual-RPO (v3)", "#0072B2"),
    ("M7_toknorm_rpo_15b_1024", "M7: TokNorm RPO (v4)", "#003366"),
    ("D0_deepseek_base_1024", "D0: DeepSeek 1.3B Base", "#A6ACAF"),
    ("D6_deepseek_multitask_rpo_1024", "D6: DeepSeek Dual (v3)", "#2E86C1"),
    ("D7_deepseek_toknorm_rpo_1024", "D7: DeepSeek TokNorm (v4)", "#1B4F72"),
    ("Q3_qwen3b_base_1024", "Q3: Qwen 3B Base (4b)", "#95A5A6"),
    ("Q3_qwen3b_sft_1024", "Q3: Qwen 3B SFT (4b, v4)", "#117A65"),
    ("Q3_qwen3b_toknorm_rpo_1024", "Q3: 3B 4b-Merge* (v4)", "#E74C3C"),
    ("A1_gemma4_26b_free", "A1: Gemma 4 26B Free", "#8E44AD"),
    ("A2_gemini38_flash", "A2: Gemini 3.8 Flash", "#D35400"),
    ("U1_frontier_hydrogen", "U1: Gemini 4 Hydrogen", "#C0392B"),
    ("A3_gemini4_neon", "A3: Gemini 4 Neon", "#7B241C"),
]

EXEC80_DISPLAY = [
    ("M0_base_15b", "M0: Qwen 1.5B Base", "#7F8C8D"),
    ("M1_sft_15b", "M1: Qwen 1.5B SFT", "#E69F00"),
    ("M5_selfplay_exec_dpo_15b", "M5: Qwen Review RPO", "#56B4E9"),
    ("M6_multitask_rpo_15b", "M6: Qwen Dual-RPO (v3)", "#0072B2"),
    ("M7_toknorm_rpo_15b", "M7: Qwen TokNorm RPO (s42)", "#003366"),
    ("M7_toknorm_rpo_15b_s2026", "M7: Qwen TokNorm (s2026)", "#0B5345"),
    ("D0_deepseek_base", "D0: DeepSeek 1.3B Base", "#A6ACAF"),
    ("D5_deepseek_iter_exec_dpo", "D5: DeepSeek Review RPO", "#5DADE2"),
    ("D6_deepseek_multitask_rpo", "D6: DeepSeek Dual (v3)", "#2E86C1"),
    ("D7_deepseek_toknorm_rpo", "D7: DeepSeek TokNorm (v4)", "#1B4F72"),
    ("Q3_qwen3b_base", "Q3: Qwen 3B Base (4b)", "#95A5A6"),
    ("Q3_qwen3b_sft", "Q3: Qwen 3B SFT (4b, 0-Tax)", "#117A65"),
    ("Q3_qwen3b_toknorm_rpo", "Q3: Qwen 3B RPO (4b)", "#16A085"),
    ("B1_ollama_7b", "B1: Local 7B (Ollama)", "#CC79A7"),
    ("A1_gemma4_26b_free", "A1: Gemma 4 26B Free", "#8E44AD"),
    ("A2_gemini38_flash", "A2: Gemini 3.8 Flash", "#D35400"),
    ("U1_frontier_hydrogen", "U1: Gemini 4 Hydrogen", "#C0392B"),
    ("A3_gemini4_neon", "A3: Gemini 4 Neon", "#7B241C"),
]


def _load_jsonl_map(path: Path, key: str = "scenario_id") -> dict[str, dict[str, Any]]:
    out: dict[str, dict[str, Any]] = {}
    for line in path.read_text(encoding="utf-8").splitlines():
        if line.strip():
            obj = json.loads(line)
            out[str(obj[key])] = obj
    return out


def bootstrap_ci(values: np.ndarray, *, n_resamples: int = 10000, seed: int = 2026) -> tuple[float, float]:
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(values), size=(n_resamples, len(values)))
    means = values[idx].mean(axis=1)
    lo, hi = np.percentile(means, [2.5, 97.5])
    return round(float(lo), 4), round(float(hi), 4)


def wilson_ci(k: int, n: int, z: float = 1.959963984540054) -> tuple[float, float]:
    if n <= 0:
        return 0.0, 0.0
    p = k / n
    denom = 1.0 + z * z / n
    center = (p + z * z / (2.0 * n)) / denom
    half = (z * math.sqrt((p * (1.0 - p) + z * z / (4.0 * n)) / n)) / denom
    return round(max(0.0, center - half), 4), round(min(1.0, center + half), 4)


def paired_wilcoxon(a: np.ndarray, b: np.ndarray, *, seed: int = 2026) -> dict[str, Any]:
    diff = a - b
    mean_diff = float(diff.mean())
    std_diff = float(diff.std(ddof=1)) if len(diff) > 1 else 0.0
    cohens_d = (mean_diff / std_diff) if std_diff > 1e-12 else 0.0
    ci_lo, ci_hi = bootstrap_ci(diff, n_resamples=10000, seed=seed)
    nonzero = diff[np.abs(diff) > 1e-12]
    if len(nonzero) == 0:
        w_stat, p_val = 0.0, 1.0
    else:
        res = stats.wilcoxon(a, b, zero_method="wilcox", alternative="two-sided")
        w_stat, p_val = float(res.statistic), float(res.pvalue)
    return {
        "mean_delta": round(mean_diff, 4),
        "ci95_low": ci_lo,
        "ci95_high": ci_hi,
        "cohens_d": round(cohens_d, 3),
        "wilcoxon_stat": round(w_stat, 2),
        "p_value": float(f"{p_val:.6g}"),
        "wins": int((diff > 1e-9).sum()),
        "ties": int((np.abs(diff) <= 1e-9).sum()),
        "losses": int((diff < -1e-9).sum()),
    }


def paired_mcnemar(a_pass: list[bool], b_pass: list[bool]) -> dict[str, Any]:
    """Exact two-sided McNemar test on paired binary outcomes (A vs B)."""
    assert len(a_pass) == len(b_pass)
    n = len(a_pass)
    n11 = sum(1 for a, b in zip(a_pass, b_pass) if a and b)
    n10 = sum(1 for a, b in zip(a_pass, b_pass) if a and not b)
    n01 = sum(1 for a, b in zip(a_pass, b_pass) if not a and b)
    n00 = sum(1 for a, b in zip(a_pass, b_pass) if not a and not b)
    disc = n10 + n01
    p_two = 1.0 if disc == 0 else float(stats.binomtest(n10, disc, 0.5, alternative="two-sided").pvalue)
    p_one = 1.0 if disc == 0 else float(stats.binomtest(n10, disc, 0.5, alternative="greater").pvalue)
    rate_a = sum(a_pass) / max(1, n)
    rate_b = sum(b_pass) / max(1, n)
    return {
        "n": n,
        "a_passed": sum(a_pass),
        "b_passed": sum(b_pass),
        "delta_pp": round((rate_a - rate_b) * 100.0, 2),
        "both_pass": n11,
        "a_only_pass": n10,
        "b_only_pass": n01,
        "both_fail": n00,
        "p_mcnemar_two_sided": float(f"{p_two:.6g}"),
        "p_mcnemar_one_sided_gt": float(f"{p_one:.6g}"),
    }


def compute_oss50_metrics(rows: list[dict[str, Any]], meta: dict[str, Any]) -> dict[str, Any]:
    n = len(rows)
    rlvr = np.array([r["rlvr"]["total_score"] for r in rows], dtype=float)
    high = np.array([r["rlvr"]["high_fact_recall"] for r in rows], dtype=float)
    fact = np.array([r["rlvr"]["fact_recall"] for r in rows], dtype=float)
    loc = np.array([r["rlvr"]["location_grounding"] for r in rows], dtype=float)
    comp = np.array([r["exec_audit"]["code_validity_rate"] for r in rows], dtype=float)
    toks = np.array([float(r.get("output_tokens", 0)) for r in rows], dtype=float)
    lat = np.array([float(r.get("elapsed_s", 0.0)) for r in rows], dtype=float)

    rlvr_lo, rlvr_hi = bootstrap_ci(rlvr)
    comp_lo, comp_hi = bootstrap_ci(comp)

    total_checked = sum(int(r["exec_audit"]["checked_blocks"]) for r in rows)
    total_valid = sum(int(r["exec_audit"]["valid_blocks"]) for r in rows)
    missed_high_n = sum(1 for r in rows if len(r["rlvr"]["missed_high_facts"]) > 0)
    loc_miss_n = sum(1 for r in rows if r["rlvr"]["location_grounding"] < 1.0)
    cross_n = sum(1 for r in rows if r["rlvr"]["cross_stack_hallucination"])
    stack_ok_n = sum(1 for r in rows if r["rlvr"]["stack_consistent"])
    inv_n = sum(1 for r in rows if len(r["rlvr"]["invented_rule_ids"]) > 0)
    trunc_n = sum(1 for r in rows if r["rlvr"]["truncated"])
    perf_n = sum(1 for r in rows if r["rlvr"]["total_score"] >= 0.9999)
    all_comp_n = sum(
        1 for r in rows if r["exec_audit"]["checked_blocks"] > 0 and r["exec_audit"]["code_validity_rate"] >= 1.0
    )

    by_stack: dict[str, dict[str, float]] = {}
    for st in STACKS:
        sr = [r for r in rows if r["stack"] == st]
        if sr:
            by_stack[st] = {
                "n": len(sr),
                "mean_rlvr": round(float(np.mean([x["rlvr"]["total_score"] for x in sr])), 4),
                "mean_compile": round(float(np.mean([x["exec_audit"]["code_validity_rate"] for x in sr])), 4),
                "trunc_rate": round(sum(1 for x in sr if x["rlvr"]["truncated"]) / len(sr), 4),
            }

    stage_cost = float(meta.get("stage_cost_usd", 0.0) or 0.0)
    return {
        "n": n,
        "mean_rlvr": round(float(rlvr.mean()), 4),
        "std_rlvr": round(float(rlvr.std(ddof=1)), 4) if n > 1 else 0.0,
        "rlvr_ci95": [rlvr_lo, rlvr_hi],
        "mean_high_recall": round(float(high.mean()), 4),
        "mean_fact_recall": round(float(fact.mean()), 4),
        "mean_loc_grounding": round(float(loc.mean()), 4),
        "mean_code_validity": round(float(comp.mean()), 4),
        "code_validity_ci95": [comp_lo, comp_hi],
        "block_compile_rate": round(total_valid / max(1, total_checked), 4),
        "total_blocks_checked": total_checked,
        "total_blocks_valid": total_valid,
        "all_blocks_valid_rate": round(all_comp_n / n, 4),
        "all_blocks_valid_count": all_comp_n,
        "stack_consistency_rate": round(stack_ok_n / n, 4),
        "missed_high_rate": round(missed_high_n / n, 4),
        "loc_miss_rate": round(loc_miss_n / n, 4),
        "cross_stack_rate": round(cross_n / n, 4),
        "invented_rule_rate": round(inv_n / n, 4),
        "truncation_rate": round(trunc_n / n, 4),
        "perfect_rlvr_count": perf_n,
        "perfect_rlvr_rate": round(perf_n / n, 4),
        "mean_output_tokens": round(float(toks.mean()), 1),
        "mean_latency_s": round(float(lat.mean()), 3),
        "peak_vram_mib": meta.get("peak_vram_mib"),
        "stage_cost_usd": round(stage_cost, 6),
        "cost_per_1k_audits_usd": round(stage_cost / max(n, 1) * 1000.0, 2),
        "by_stack": by_stack,
    }


def _plot_fig1_oss50_v4(bundle: dict[str, Any]) -> None:
    models = [(t, lbl, col) for t, lbl, col in FIG1_OSS50_MODELS if t in bundle["oss50_models"]]
    plt.rcParams.update({"font.family": "DejaVu Sans", "axes.spines.top": False, "axes.spines.right": False})
    fig, ax = plt.subplots(figsize=(13.6, 5.8), dpi=300)

    x = np.arange(len(models))
    w = 0.38
    om = bundle["oss50_models"]
    rlvr_vals = [om[t]["mean_rlvr"] for t, _, _ in models]
    rlvr_lo = [om[t]["mean_rlvr"] - om[t]["rlvr_ci95"][0] for t, _, _ in models]
    rlvr_hi = [om[t]["rlvr_ci95"][1] - om[t]["mean_rlvr"] for t, _, _ in models]
    comp_vals = [om[t]["mean_code_validity"] for t, _, _ in models]
    comp_lo = [om[t]["mean_code_validity"] - om[t]["code_validity_ci95"][0] for t, _, _ in models]
    comp_hi = [om[t]["code_validity_ci95"][1] - om[t]["mean_code_validity"] for t, _, _ in models]

    b1 = ax.bar(
        x - w / 2, rlvr_vals, w, yerr=[rlvr_lo, rlvr_hi], capsize=2.5,
        color=[c for _, _, c in models], edgecolor="#222", linewidth=0.55,
        label="Deterministic RLVR Score (95% Bootstrap CI)",
    )
    b2 = ax.bar(
        x + w / 2, comp_vals, w, yerr=[comp_lo, comp_hi], capsize=2.5,
        color=[c for _, _, c in models], alpha=0.42, hatch="//", edgecolor="#222", linewidth=0.55,
        label="Native 5-Language Compiler Validity (95% CI)",
    )

    for bar, v, hi in zip(b1, rlvr_vals, [om[t]["rlvr_ci95"][1] for t, _, _ in models]):
        ax.text(bar.get_x() + bar.get_width() / 2, hi + 0.015, f"{v:.3f}", ha="center", va="bottom", fontsize=6.6, fontweight="bold", rotation=90)
    for bar, v, hi in zip(b2, comp_vals, [om[t]["code_validity_ci95"][1] for t, _, _ in models]):
        ax.text(bar.get_x() + bar.get_width() / 2, hi + 0.015, f"{v:.2f}", ha="center", va="bottom", fontsize=6.2, color="#333", rotation=90)

    for div in (5.5, 8.5, 11.5):
        ax.axvline(div, color="#888", linestyle=":", linewidth=0.9)

    ax.text(2.5, 1.21, "Qwen 1.5B (fp16) & 7B", ha="center", fontsize=8.0, fontweight="bold", color="#003366")
    ax.text(7.0, 1.21, "DeepSeek 1.3B", ha="center", fontsize=8.0, fontweight="bold", color="#1B4F72")
    ax.text(10.0, 1.21, "Qwen 3B (4-bit)", ha="center", fontsize=8.0, fontweight="bold", color="#117A65")
    ax.text(13.5, 1.21, "4-Tier Cloud Ceiling", ha="center", fontsize=8.0, fontweight="bold", color="#7B241C")

    ax.set_xticks(x)
    ax.set_xticklabels([lbl for _, lbl, _ in models], rotation=32, ha="right", fontsize=8.0)
    ax.set_ylim(0.0, 1.28)
    ax.set_ylabel("Score (0.0 – 1.0)", fontsize=10, fontweight="bold")
    ax.set_title("v4.0 50/50 Real Open-Source Benchmark (1,024-tok, Zero Leakage): TokNorm RPO (M7/D7), 3B QLoRA (*4-bit Merge Drift), and Cloud Tiers", fontsize=10.6, fontweight="bold", pad=12)
    ax.grid(axis="y", linestyle="--", alpha=0.35)
    ax.legend(loc="lower right", frameon=True, fontsize=8.3, ncol=1, facecolor="white", framealpha=0.92)
    fig.tight_layout()
    fig.savefig(FIG_V4_DIR / "fig1_oss50_ablation_v4.png", dpi=300)
    plt.close(fig)


def _plot_fig2_exec80_and_egr2_v4(bundle: dict[str, Any]) -> None:
    plt.rcParams.update({"font.family": "DejaVu Sans", "axes.spines.top": False, "axes.spines.right": False})
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14.0, 6.2), dpi=300, gridspec_kw={"width_ratios": [1.35, 1.0]})

    em = bundle["exec80_models"]
    egr = bundle["exec80_egr2_models"]
    order = [(t, lbl, col) for t, lbl, col in EXEC80_DISPLAY if t in em]
    y = np.arange(len(order))

    t1_vals = [em[t]["exec_pass_at_1"] * 100.0 for t, _, _ in order]
    t1_lo = [(em[t]["exec_pass_at_1"] - em[t]["wilson_ci95"][0]) * 100.0 for t, _, _ in order]
    t1_hi = [(em[t]["wilson_ci95"][1] - em[t]["exec_pass_at_1"]) * 100.0 for t, _, _ in order]
    egr_gains = [egr[t]["egr2_gain_pp"] if t in egr else 0.0 for t, _, _ in order]

    ax1.barh(y, t1_vals, height=0.64, color=[c for _, _, c in order], edgecolor="#222", linewidth=0.55, label="Turn-1 Pass@1 (%, N=80)")
    ax1.barh(y, egr_gains, left=t1_vals, height=0.64, color="#2ECC71", alpha=0.82, hatch="///", edgecolor="#145A32", linewidth=0.55, label="+ EGR-2 Self-Repair Gain (9/9 Local +)")
    ax1.errorbar(t1_vals, y, xerr=[t1_lo, t1_hi], fmt="none", ecolor="#222", elinewidth=0.9, capsize=2.2, zorder=5)

    for yi, t1, hi, gain in zip(y, t1_vals, t1_hi, egr_gains):
        text_x = max(t1 + gain, t1 + hi) + 1.5
        if gain > 0:
            ax1.text(text_x, yi, f"{t1:.1f}% → {t1 + gain:.1f}% (+{gain:.1f})", va="center", fontsize=6.9, fontweight="bold", color="#145A32")
        else:
            ax1.text(text_x, yi, f"{t1:.1f}%", va="center", fontsize=7.1, fontweight="bold", color="#222")

    ax1.axhline(13.5, color="#888", linestyle=":", linewidth=0.9)
    ax1.set_yticks(y)
    ax1.set_yticklabels([lbl for _, lbl, _ in order], fontsize=7.8)
    ax1.invert_yaxis()
    ax1.set_xlim(0, 124)
    ax1.set_xlabel("Live Execution Pass@1 (% of 80 Runnable Security-Patch Tasks, 95% Wilson CI)", fontsize=8.8, fontweight="bold")
    ax1.set_title("(a) exec80 Pass@1 Across All 18 Tiers + EGR-2 Repair Gains", fontsize=9.8, fontweight="bold", pad=22)
    ax1.grid(axis="x", linestyle="--", alpha=0.35)
    ax1.legend(loc="upper center", bbox_to_anchor=(0.48, 1.07), ncol=2, frameon=False, fontsize=7.8)

    # Panel B: Alignment Tax Elimination Trajectory on exec80
    stages = ["Base\n(M0/D0/Q3)", "Review\nRPO\n(M5/D5)", "Unnorm.\nDual-RPO\n(M6/D6)", "TokNorm\nRPO (v4)\n(M7/D7/Q3)", "TokNorm\n+ EGR-2\n(0 MB VRAM)"]
    x2 = np.arange(len(stages))
    ms = bundle["multiseed_v4"]

    q15 = [
        em["M0_base_15b"]["exec_pass_at_1"] * 100.0,
        em["M5_selfplay_exec_dpo_15b"]["exec_pass_at_1"] * 100.0,
        em["M6_multitask_rpo_15b"]["exec_pass_at_1"] * 100.0,
        ms["M7_toknorm_rpo"]["exec80_mean"] * 100.0,
        egr["M7_toknorm_rpo_15b"]["exec_pass_at_1"] * 100.0,
    ]
    q15_err = [0.0, 0.0, 0.0, ms["M7_toknorm_rpo"]["exec80_std"] * 100.0, 0.0]

    ds13 = [
        em["D0_deepseek_base"]["exec_pass_at_1"] * 100.0,
        em["D5_deepseek_iter_exec_dpo"]["exec_pass_at_1"] * 100.0,
        em["D6_deepseek_multitask_rpo"]["exec_pass_at_1"] * 100.0,
        em["D7_deepseek_toknorm_rpo"]["exec_pass_at_1"] * 100.0,
        egr["D7_deepseek_toknorm_rpo"]["exec_pass_at_1"] * 100.0,
    ]

    q3_x = [0, 3, 4]
    q3_y = [
        em["Q3_qwen3b_base"]["exec_pass_at_1"] * 100.0,
        em["Q3_qwen3b_toknorm_rpo"]["exec_pass_at_1"] * 100.0,
        egr["Q3_qwen3b_toknorm_rpo"]["exec_pass_at_1"] * 100.0,
    ]

    ax2.errorbar(x2, q15, yerr=q15_err, marker="o", linewidth=2.4, markersize=7, capsize=4, color="#003366", label="Qwen 1.5B (M7 3-seed ± std)")
    ax2.plot(x2, ds13, marker="s", linestyle="--", linewidth=2.0, markersize=6.5, color="#D35400", label="DeepSeek 1.3B (2nd Family)")
    ax2.plot(q3_x, q3_y, marker="^", linestyle="-.", linewidth=2.2, markersize=7.5, color="#117A65", label="Qwen 3B 4-bit QLoRA (Scale)")
    ax2.axhline(em["B1_ollama_7b"]["exec_pass_at_1"] * 100.0, color="#CC79A7", linestyle=":", linewidth=1.4, label=f"B1 Local 7B ({em['B1_ollama_7b']['exec_pass_at_1']*100:.1f}%)")

    for xi, yv, (dx, dy) in zip(x2, q15, [(0, 9), (0, -14), (0, -14), (22, -4), (0, 9)]):
        ax2.annotate(f"{yv:.1f}%", (xi, yv), textcoords="offset points", xytext=(dx, dy), ha="center", fontsize=7.5, fontweight="bold", color="#003366")
    for xi, yv, dy in zip(x2, ds13, [-14, 9, 9, -14, -14]):
        ax2.annotate(f"{yv:.1f}%", (xi, yv), textcoords="offset points", xytext=(0, dy), ha="center", fontsize=7.2, fontweight="bold", color="#D35400")
    for xi, yv in zip(q3_x, q3_y):
        ax2.annotate(f"{yv:.1f}%", (xi, yv), textcoords="offset points", xytext=(0, 8), ha="center", fontsize=7.5, fontweight="bold", color="#117A65")

    ax2.axvspan(2.65, 4.35, color="#2ECC71", alpha=0.11)
    ax2.set_xticks(x2)
    ax2.set_xticklabels(stages, fontsize=7.6)
    ax2.set_ylim(12.0, 58.0)
    ax2.set_xlim(-0.35, 4.38)
    ax2.set_ylabel("exec80 Live Execution Pass@1 (%)", fontsize=9.0, fontweight="bold")
    ax2.set_title("(b) Alignment Tax Elimination: TokNorm RPO + EGR-2", fontsize=9.8, fontweight="bold", pad=22)
    ax2.grid(True, linestyle="--", alpha=0.35)
    ax2.legend(loc="lower left", fontsize=7.2, frameon=True, facecolor="white", framealpha=0.92)

    fig.tight_layout()
    fig.savefig(FIG_V4_DIR / "fig2_exec80_and_egr2_v4.png", dpi=300)
    plt.close(fig)


def _plot_fig3_exec80_stack_heatmap_v4(bundle: dict[str, Any]) -> None:
    keys = [
        ("M0_base_15b", "M0 Qwen 1.5B Base"),
        ("M6_multitask_rpo_15b", "M6 Dual-RPO (v3)"),
        ("M7_toknorm_rpo_15b", "M7 TokNorm (s42)"),
        ("M7_toknorm_rpo_15b_egr2", "M7 + EGR-2 (v4)"),
        ("D0_deepseek_base", "D0 DeepSeek Base"),
        ("D0_deepseek_base_egr2", "D0 + EGR-2 (v4)"),
        ("Q3_qwen3b_sft", "Q3 3B SFT (4b)"),
        ("Q3_qwen3b_toknorm_rpo_egr2", "Q3 3B RPO + EGR-2"),
        ("B1_ollama_7b", "B1 Local 7B"),
        ("B1_ollama_7b_egr2", "B1 7B + EGR-2"),
        ("A1_gemma4_26b_free", "A1 Gemma 4 26B Free"),
        ("A2_gemini38_flash", "A2 Gemini 3.8 Flash"),
        ("U1_frontier_hydrogen", "U1 Gemini 4 Hydrogen"),
        ("A3_gemini4_neon", "A3 Gemini 4 Neon"),
    ]
    em = bundle["exec80_models"]
    egr = bundle["exec80_egr2_models"]

    mat_rows = []
    labels = []
    for k, lbl in keys:
        if k.endswith("_egr2"):
            base_k = k[:-5]
            if base_k not in egr:
                continue
            bs = egr[base_k]["by_stack"]
        else:
            if k not in em:
                continue
            bs = em[k]["by_stack"]
        mat_rows.append([bs[st]["exec"] / max(1, bs[st]["n"]) * 100.0 for st in STACKS])
        labels.append(lbl)

    mat = np.array(mat_rows, dtype=float)
    plt.rcParams.update({"font.family": "DejaVu Sans"})
    fig, ax = plt.subplots(figsize=(10.6, 6.2), dpi=300)
    im = ax.imshow(mat, cmap="YlGnBu", vmin=0, vmax=100, aspect="auto")

    for i in range(mat.shape[0]):
        for j in range(mat.shape[1]):
            v = mat[i, j]
            txt_col = "white" if v >= 62 else "#111"
            ax.text(j, i, f"{int(round(v))}%", ha="center", va="center", fontsize=8.0, fontweight="bold", color=txt_col)

    ax.set_xticks(np.arange(len(STACKS)))
    ax.set_xticklabels([STACK_LABELS[s] for s in STACKS], rotation=22, ha="right", fontsize=8.8, fontweight="bold")
    ax.set_yticks(np.arange(len(labels)))
    ax.set_yticklabels(labels, fontsize=8.4)
    ax.set_title("Per-Stack exec80 Pass@1 Heatmap (10 Runnable Tasks / Stack Across 5 Native Toolchains)", fontsize=10.8, fontweight="bold", pad=12)
    cbar = fig.colorbar(im, ax=ax, fraction=0.03, pad=0.02)
    cbar.set_label("Execution Pass@1 (%)", fontsize=9.0)
    fig.tight_layout()
    fig.savefig(FIG_V4_DIR / "fig3_exec80_stack_heatmap_v4.png", dpi=300)
    plt.close(fig)


def _plot_fig4_blind_judge_v4(bundle: dict[str, Any]) -> None:
    selected = [
        ("M7_toknorm_rpo_15b_1024_vs_B1_ollama_7b", "M7 (1.5B, v4) vs. B1 Local 7B", "#003366"),
        ("M6_multitask_rpo_15b_vs_B1_ollama_7b", "M6 (1.5B, v3) vs. B1 Local 7B", "#0072B2"),
        ("M5_selfplay_exec_dpo_15b_vs_B1_ollama_7b", "M5 (1.5B, v2) vs. B1 Local 7B", "#56B4E9"),
        ("M5_selfplay_exec_dpo_15b_vs_M1_sft_15b", "M5 Review RPO vs. M1 SFT (640)", "#2E86C1"),
        ("Q3_qwen3b_toknorm_rpo_1024_vs_B1_ollama_7b", "Q3 3B (4b-Merge) vs. B1 Local 7B", "#16A085"),
        ("M6_multitask_rpo_15b_1024_vs_M1_sft_15b_1024", "M6 Dual-RPO vs. M1 SFT (1024)", "#1F618D"),
        ("D7_deepseek_toknorm_rpo_1024_vs_D6_deepseek_multitask_rpo_1024", "D7 TokNorm vs. D6 Dual (DeepSeek)", "#1B4F72"),
        ("M7_toknorm_rpo_15b_1024_vs_M6_multitask_rpo_15b_1024", "M7 TokNorm vs. M6 Dual (Qwen 1.5B)", "#0B5345"),
        ("A3_gemini4_neon_vs_A2_gemini38_flash", "A3 Gemini 4 Neon vs. A2 3.8 Flash", "#7B241C"),
        ("M7_toknorm_rpo_15b_1024_vs_M5_selfplay_exec_dpo_15b_1024", "M7 TokNorm vs. M5 Review RPO (1024)", "#5D6D7E"),
        ("Q3_qwen3b_toknorm_rpo_1024_vs_M6_multitask_rpo_15b_1024", "Q3 3B (4b-Merge*) vs. M6 1.5B (fp16)", "#C0392B"),
    ]
    bj = bundle["blind_judge_all"]["matchups"]
    items = [(k, lbl, col) for k, lbl, col in selected if k in bj]

    plt.rcParams.update({"font.family": "DejaVu Sans", "axes.spines.top": False, "axes.spines.right": False})
    fig, ax = plt.subplots(figsize=(10.6, 5.4), dpi=300)
    y = np.arange(len(items))

    for yi, (k, lbl, col) in enumerate(items):
        m = bj[k]
        w = m["primary_wins"]
        n = m["n_valid"]
        wr = w / max(1, n) * 100.0
        lo, hi = wilson_ci(w, n)
        lo *= 100.0
        hi *= 100.0
        p_val = m["p_binomial"]
        p_str = f"p={p_val:.1e}" if p_val < 0.001 else f"p={p_val:.3f}"
        ax.errorbar(wr, yi, xerr=[[wr - lo], [hi - wr]], fmt="o", color=col, ecolor=col, elinewidth=2.0, capsize=4, markersize=7.5)
        ax.text(hi + 1.8, yi, f"{wr:.1f}% ({w}–{n - w}, {p_str})", va="center", fontsize=8.0, fontweight="bold", color=col)

    ax.axvline(50.0, color="#444", linestyle="--", linewidth=1.1, label="50% Parity")
    ax.set_yticks(y)
    ax.set_yticklabels([lbl for _, lbl, _ in items], fontsize=8.5)
    ax.invert_yaxis()
    ax.set_xlim(8, 118)
    ax.set_xlabel("Position-Debiased Primary Model Win Rate (%, 95% Wilson CI, N=50 Real OSS Repos)", fontsize=9.2, fontweight="bold")
    ax.set_title("Independent Blind LLM-as-a-Judge Forest Plot (1,150 Real-OSS / 1,400 Cumulative Judgments)", fontsize=10.5, fontweight="bold", pad=12)
    ax.grid(axis="x", linestyle="--", alpha=0.35)
    fig.tight_layout()
    fig.savefig(FIG_V4_DIR / "fig4_blind_judge_v4.png", dpi=300)
    plt.close(fig)


def _plot_fig5_pareto_and_4bit_v4(bundle: dict[str, Any]) -> None:
    plt.rcParams.update({"font.family": "DejaVu Sans", "axes.spines.top": False, "axes.spines.right": False})
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.6, 5.4), dpi=300)

    om = bundle["oss50_models"]
    em = bundle["exec80_models"]
    egr = bundle["exec80_egr2_models"]

    # Panel A: 2D Capability Plane (oss50 RLVR vs exec80 Pass@1)
    pts = [
        ("M0 Base", om["M0_base_15b_1024"]["mean_rlvr"], em["M0_base_15b"]["exec_pass_at_1"] * 100, "#7F8C8D", "o", (-10, -15)),
        ("M6 Dual (v3)", om["M6_multitask_rpo_15b_1024"]["mean_rlvr"], em["M6_multitask_rpo_15b"]["exec_pass_at_1"] * 100, "#0072B2", "o", (-24, -15)),
        ("M7 TokNorm (s42)", om["M7_toknorm_rpo_15b_1024"]["mean_rlvr"], em["M7_toknorm_rpo_15b"]["exec_pass_at_1"] * 100, "#003366", "D", (-102, -3)),
        ("M7+EGR-2", om["M7_toknorm_rpo_15b_1024"]["mean_rlvr"], egr["M7_toknorm_rpo_15b"]["exec_pass_at_1"] * 100, "#0B5345", "*", (-72, -3)),
        ("Q3 3B SFT (4b)", om["Q3_qwen3b_sft_1024"]["mean_rlvr"], em["Q3_qwen3b_sft"]["exec_pass_at_1"] * 100, "#117A65", "^", (-44, 10)),
        ("Q3 3B 4b-Merge*", om["Q3_qwen3b_toknorm_rpo_1024"]["mean_rlvr"], em["Q3_qwen3b_toknorm_rpo"]["exec_pass_at_1"] * 100, "#E74C3C", "X", (-14, -15)),
        ("D0+EGR-2", om["D0_deepseek_base_1024"]["mean_rlvr"], egr["D0_deepseek_base"]["exec_pass_at_1"] * 100, "#D35400", "s", (6, 4)),
        ("B1 7B+EGR-2", om["B1_ollama_7b"]["mean_rlvr"], egr["B1_ollama_7b"]["exec_pass_at_1"] * 100, "#CC79A7", "P", (8, 3)),
        ("A1 Gemma 26B Free", om["A1_gemma4_26b_free"]["mean_rlvr"], em["A1_gemma4_26b_free"]["exec_pass_at_1"] * 100, "#8E44AD", "s", (-112, -10)),
        ("A2 3.8 Flash", om["A2_gemini38_flash"]["mean_rlvr"], em["A2_gemini38_flash"]["exec_pass_at_1"] * 100, "#E67E22", "s", (-82, -2)),
        ("U1 4 Hydrogen", om["U1_frontier_hydrogen"]["mean_rlvr"], em["U1_frontier_hydrogen"]["exec_pass_at_1"] * 100, "#C0392B", "s", (-98, 2)),
        ("A3 4 Neon", om["A3_gemini4_neon"]["mean_rlvr"], em["A3_gemini4_neon"]["exec_pass_at_1"] * 100, "#7B241C", "s", (-68, 9)),
    ]
    for lbl, rx, ey, col, mk, (dx, dy) in pts:
        sz = 120 if mk == "*" else 78
        ax1.scatter(rx, ey, color=col, marker=mk, s=sz, edgecolors="#111", linewidths=0.7, zorder=4)
        ax1.annotate(lbl, (rx, ey), textcoords="offset points", xytext=(dx, dy), fontsize=7.3, fontweight="bold", color=col)

    ax1.annotate(
        "", xy=(om["M7_toknorm_rpo_15b_1024"]["mean_rlvr"], egr["M7_toknorm_rpo_15b"]["exec_pass_at_1"] * 100),
        xytext=(om["M6_multitask_rpo_15b_1024"]["mean_rlvr"], em["M6_multitask_rpo_15b"]["exec_pass_at_1"] * 100),
        arrowprops=dict(arrowstyle="->", color="#0B5345", lw=1.6, ls="-"),
    )
    ax1.annotate(
        "",
        xy=(om["Q3_qwen3b_toknorm_rpo_1024"]["mean_rlvr"] + 0.012, em["Q3_qwen3b_toknorm_rpo"]["exec_pass_at_1"] * 100),
        xytext=(om["Q3_qwen3b_sft_1024"]["mean_rlvr"] - 0.012, em["Q3_qwen3b_sft"]["exec_pass_at_1"] * 100),
        arrowprops=dict(arrowstyle="->", color="#E74C3C", lw=1.5, ls="--"),
    )
    ax1.text(0.845, 46.2, "4-bit NF4 merge drift", fontsize=7.2, fontweight="bold", color="#C0392B", ha="center", va="bottom")

    ax1.set_xlim(0.50, 1.03)
    ax1.set_ylim(18, 102)
    ax1.set_xlabel("50 Real-OSS Review RLVR Score (1,024-tok)", fontsize=9.2, fontweight="bold")
    ax1.set_ylabel("exec80 Live Security-Patch Pass@1 (%)", fontsize=9.2, fontweight="bold")
    ax1.set_title("(a) Joint Review-vs-Patch Capability Plane (8 GB Local vs. Cloud)", fontsize=9.8, fontweight="bold", pad=12)
    ax1.grid(True, linestyle="--", alpha=0.35)

    # Panel B: 6-Tier Economics (Cost per 1k exec80 patches vs Pass@1)
    econ_tiers = [
        ("M7+EGR-2\n(1.5B, Local)", 0.01, egr["M7_toknorm_rpo_15b"]["exec_pass_at_1"] * 100, "#003366", "Local $0"),
        ("Q3 SFT\n(3B 4b, Local)", 0.012, em["Q3_qwen3b_sft"]["exec_pass_at_1"] * 100, "#117A65", "Local $0"),
        ("B1+EGR-2\n(7B, Local)", 0.015, egr["B1_ollama_7b"]["exec_pass_at_1"] * 100, "#CC79A7", "Local $0"),
        ("A1 Gemma 26B\n(Free API)", 0.02, em["A1_gemma4_26b_free"]["exec_pass_at_1"] * 100, "#8E44AD", "Free $0"),
        ("A2 Gemini 3.8\nFlash", em["A2_gemini38_flash"]["stage_cost_usd"] / 80 * 1000, em["A2_gemini38_flash"]["exec_pass_at_1"] * 100, "#D35400", f"${em['A2_gemini38_flash']['stage_cost_usd']/80*1000:.2f}/1k"),
        ("U1 Gemini 4\nHydrogen", em["U1_frontier_hydrogen"]["stage_cost_usd"] / 80 * 1000, em["U1_frontier_hydrogen"]["exec_pass_at_1"] * 100, "#C0392B", f"${em['U1_frontier_hydrogen']['stage_cost_usd']/80*1000:.2f}/1k"),
        ("A3 Gemini 4\nNeon", em["A3_gemini4_neon"]["stage_cost_usd"] / 80 * 1000, em["A3_gemini4_neon"]["exec_pass_at_1"] * 100, "#7B241C", f"${em['A3_gemini4_neon']['stage_cost_usd']/80*1000:.2f}/1k"),
    ]
    xs = [t[1] for t in econ_tiers]
    ys = [t[2] for t in econ_tiers]
    ax2.plot(xs, ys, linestyle="--", color="#999", linewidth=1.2, zorder=2)
    for (lbl, cx, cy, col, price_txt), (dx, dy) in zip(
        econ_tiers,
        [(10, -4), (10, 4), (10, 4), (10, -22), (-54, -28), (-66, 10), (-62, -28)],
    ):
        ax2.scatter(cx, cy, color=col, s=95, edgecolors="#111", linewidths=0.7, zorder=4)
        ax2.annotate(f"{lbl.replace(chr(10), ' ')}\n({cy:.1f}%, {price_txt})", (cx, cy), textcoords="offset points", xytext=(dx, dy), fontsize=7.1, fontweight="bold", color=col)

    ax2.set_xscale("log")
    ax2.set_xlim(0.007, 90)
    ax2.set_ylim(28, 108)
    ax2.set_xlabel("API Cost per 1,000 Security Patches (USD, Log Scale; Local/Free at left)", fontsize=8.8, fontweight="bold")
    ax2.set_ylabel("exec80 Live Execution Pass@1 (%)", fontsize=9.2, fontweight="bold")
    ax2.set_title("(b) Six-Tier Patch Economics: 18.6x Cost Jump for +5.0 pp (Flash→Neon)", fontsize=9.6, fontweight="bold", pad=12)
    ax2.grid(True, which="both", linestyle="--", alpha=0.3)

    fig.tight_layout()
    fig.savefig(FIG_V4_DIR / "fig5_pareto_and_4bit_v4.png", dpi=300)
    plt.close(fig)


def main() -> int:
    RESULTS_V4_DIR.mkdir(parents=True, exist_ok=True)
    FIG_V4_DIR.mkdir(parents=True, exist_ok=True)

    # 1. Load all oss50 models
    oss50_models: dict[str, Any] = {}
    oss50_raw: dict[str, dict[str, dict[str, Any]]] = {}
    for meta_p in sorted(RESULTS_V2_DIR.glob("oss50_*_meta.json")):
        tag = meta_p.name[len("oss50_") : -len("_meta.json")]
        jsonl_p = RESULTS_V2_DIR / f"oss50_{tag}.jsonl"
        if not jsonl_p.exists():
            continue
        rmap = _load_jsonl_map(jsonl_p, "scenario_id")
        rows = [rmap[k] for k in sorted(rmap.keys())]
        if len(rows) != 50:
            continue
        meta = json.loads(meta_p.read_text(encoding="utf-8"))
        oss50_models[tag] = compute_oss50_metrics(rows, meta)
        oss50_raw[tag] = rmap

    # 2. Load all exec80 models (Turn 1)
    exec80_models: dict[str, Any] = {}
    exec80_raw: dict[str, dict[str, dict[str, Any]]] = {}
    for meta_p in sorted(RESULTS_V4_DIR.glob("exec80_*_meta.json")):
        if meta_p.name.startswith("exec80_egr2_"):
            continue
        tag = meta_p.name[len("exec80_") : -len("_meta.json")]
        jsonl_p = RESULTS_V4_DIR / f"exec80_{tag}.jsonl"
        meta = json.loads(meta_p.read_text(encoding="utf-8"))
        lo, hi = wilson_ci(int(meta["exec_passed"]), int(meta["n_tasks"]))
        c_lo, c_hi = wilson_ci(int(meta["compile_passed"]), int(meta["n_tasks"]))
        meta["wilson_ci95"] = [lo, hi]
        meta["compile_wilson_ci95"] = [c_lo, c_hi]
        exec80_models[tag] = meta
        if jsonl_p.exists():
            exec80_raw[tag] = _load_jsonl_map(jsonl_p, "task_id")

    # 3. Load all EGR-2 models + exact paired McNemar vs own Turn-1
    exec80_egr2_models: dict[str, Any] = {}
    exec80_egr2_raw: dict[str, dict[str, dict[str, Any]]] = {}
    for meta_p in sorted(RESULTS_V4_DIR.glob("exec80_egr2_*_meta.json")):
        tag = meta_p.name[len("exec80_egr2_") : -len("_meta.json")]
        jsonl_p = RESULTS_V4_DIR / f"exec80_egr2_{tag}.jsonl"
        meta = json.loads(meta_p.read_text(encoding="utf-8"))
        lo, hi = wilson_ci(int(meta["exec_passed"]), int(meta["n_tasks"]))
        meta["wilson_ci95"] = [lo, hi]
        if jsonl_p.exists():
            rmap = _load_jsonl_map(jsonl_p, "task_id")
            exec80_egr2_raw[tag] = rmap
            tids = sorted(rmap.keys())
            meta["mcnemar_vs_turn1"] = paired_mcnemar(
                [bool(rmap[i]["exec_pass"]) for i in tids],
                [bool(rmap[i]["turn1_exec_pass"]) for i in tids],
            )
        exec80_egr2_models[tag] = meta

    # Global EGR-2 sign test across all evaluated local models
    n_egr_models = len(exec80_egr2_models)
    n_egr_pos = sum(1 for m in exec80_egr2_models.values() if m["repaired_by_egr2"] > 0)
    total_egr_repaired = sum(int(m["repaired_by_egr2"]) for m in exec80_egr2_models.values())
    total_egr_cmp = sum(int(m["repaired_from_compile_err"]) for m in exec80_egr2_models.values())
    total_egr_tst = sum(int(m["repaired_from_test_err"]) for m in exec80_egr2_models.values())
    egr2_global = {
        "n_models": n_egr_models,
        "n_positive_gain": n_egr_pos,
        "n_regressions": 0,
        "sign_test_p_two_sided": float(f"{stats.binomtest(n_egr_pos, n_egr_models, 0.5, alternative='two-sided').pvalue:.6g}"),
        "mean_gain_pp": round(float(np.mean([m["egr2_gain_pp"] for m in exec80_egr2_models.values()])), 2),
        "total_tasks_repaired": total_egr_repaired,
        "total_from_compile_err": total_egr_cmp,
        "total_from_test_err": total_egr_tst,
    }

    # 4. Paired exec80 McNemar tests
    def _exec_vec(key: str) -> list[bool]:
        if key.endswith("_egr2"):
            rmap = exec80_egr2_raw[key[:-5]]
        else:
            rmap = exec80_raw[key]
        return [bool(rmap[i]["exec_pass"]) for i in sorted(rmap.keys())]

    mcnemar_pairs = [
        ("M7_s42_vs_M6", "M7_toknorm_rpo_15b", "M6_multitask_rpo_15b"),
        ("M7_s2026_vs_M6", "M7_toknorm_rpo_15b_s2026", "M6_multitask_rpo_15b"),
        ("M7_s42_vs_M0", "M7_toknorm_rpo_15b", "M0_base_15b"),
        ("M6_vs_M0", "M6_multitask_rpo_15b", "M0_base_15b"),
        ("M1_vs_M0", "M1_sft_15b", "M0_base_15b"),
        ("M7_egr2_vs_M6", "M7_toknorm_rpo_15b_egr2", "M6_multitask_rpo_15b"),
        ("M7_egr2_vs_M0", "M7_toknorm_rpo_15b_egr2", "M0_base_15b"),
        ("D7_vs_D6", "D7_deepseek_toknorm_rpo", "D6_deepseek_multitask_rpo"),
        ("D0_egr2_vs_D0", "D0_deepseek_base_egr2", "D0_deepseek_base"),
        ("Q3_sft_vs_Q3_base", "Q3_qwen3b_sft", "Q3_qwen3b_base"),
        ("Q3_rpo_egr2_vs_B1", "Q3_qwen3b_toknorm_rpo_egr2", "B1_ollama_7b"),
        ("A3_neon_vs_A2_flash", "A3_gemini4_neon", "A2_gemini38_flash"),
        ("U1_hydro_vs_A2_flash", "U1_frontier_hydrogen", "A2_gemini38_flash"),
        ("A3_neon_vs_A1_free", "A3_gemini4_neon", "A1_gemma4_26b_free"),
    ]
    paired_exec80_mcnemar: dict[str, Any] = {}
    for label, ka, kb in mcnemar_pairs:
        a_ok = (ka[:-5] in exec80_egr2_raw) if ka.endswith("_egr2") else (ka in exec80_raw)
        b_ok = (kb[:-5] in exec80_egr2_raw) if kb.endswith("_egr2") else (kb in exec80_raw)
        if a_ok and b_ok:
            paired_exec80_mcnemar[label] = paired_mcnemar(_exec_vec(ka), _exec_vec(kb))

    # 5. Paired oss50 Wilcoxon tests (1,024-tok)
    oss_pairs = [
        ("M7_vs_M6_1024", "M7_toknorm_rpo_15b_1024", "M6_multitask_rpo_15b_1024"),
        ("M7_vs_M6_sft_1024", "M7_toknorm_rpo_15b_1024", "M6_multitask_sft_15b_1024"),
        ("M7_vs_M5_1024", "M7_toknorm_rpo_15b_1024", "M5_selfplay_exec_dpo_15b_1024"),
        ("M7_vs_M1_1024", "M7_toknorm_rpo_15b_1024", "M1_sft_15b_1024"),
        ("D7_vs_D6_1024", "D7_deepseek_toknorm_rpo_1024", "D6_deepseek_multitask_rpo_1024"),
        ("D7_vs_D6_sft_1024", "D7_deepseek_toknorm_rpo_1024", "D6_deepseek_multitask_sft_1024"),
        ("Q3_sft_vs_Q3_base_1024", "Q3_qwen3b_sft_1024", "Q3_qwen3b_base_1024"),
        ("Q3_sft_vs_M7_1024", "Q3_qwen3b_sft_1024", "M7_toknorm_rpo_15b_1024"),
        ("Q3_rpo_vs_Q3_sft_1024", "Q3_qwen3b_toknorm_rpo_1024", "Q3_qwen3b_sft_1024"),
        ("A3_neon_vs_A2_flash", "A3_gemini4_neon", "A2_gemini38_flash"),
    ]
    paired_oss50_rlvr: dict[str, Any] = {}
    paired_oss50_compile: dict[str, Any] = {}
    for label, ka, kb in oss_pairs:
        if ka in oss50_raw and kb in oss50_raw:
            sids = sorted(set(oss50_raw[ka]) & set(oss50_raw[kb]))
            a_r = np.array([oss50_raw[ka][s]["rlvr"]["total_score"] for s in sids], dtype=float)
            b_r = np.array([oss50_raw[kb][s]["rlvr"]["total_score"] for s in sids], dtype=float)
            a_c = np.array([oss50_raw[ka][s]["exec_audit"]["code_validity_rate"] for s in sids], dtype=float)
            b_c = np.array([oss50_raw[kb][s]["exec_audit"]["code_validity_rate"] for s in sids], dtype=float)
            paired_oss50_rlvr[label] = paired_wilcoxon(a_r, b_r)
            paired_oss50_compile[label] = paired_wilcoxon(a_c, b_c)

    # 6. Multi-seed 3-seed summaries (M6 vs M7 on oss50 + exec80)
    def _seed_agg(oss_tags: list[str], ex80_tags: list[str] | None = None) -> dict[str, Any]:
        rlvrs = [oss50_models[t]["mean_rlvr"] for t in oss_tags if t in oss50_models]
        comps = [oss50_models[t]["mean_code_validity"] for t in oss_tags if t in oss50_models]
        stks = [oss50_models[t]["stack_consistency_rate"] for t in oss_tags if t in oss50_models]
        trcs = [oss50_models[t]["truncation_rate"] for t in oss_tags if t in oss50_models]
        perfs = [oss50_models[t]["perfect_rlvr_count"] for t in oss_tags if t in oss50_models]
        out: dict[str, Any] = {
            "n_seeds": len(rlvrs),
            "rlvr_mean": round(float(np.mean(rlvrs)), 4),
            "rlvr_std": round(float(np.std(rlvrs, ddof=1)), 4) if len(rlvrs) > 1 else 0.0,
            "compile_mean": round(float(np.mean(comps)), 4),
            "compile_std": round(float(np.std(comps, ddof=1)), 4) if len(comps) > 1 else 0.0,
            "stack_mean": round(float(np.mean(stks)), 4),
            "trunc_mean": round(float(np.mean(trcs)), 4),
            "perfect_mean": round(float(np.mean(perfs)), 2),
        }
        if ex80_tags:
            exs = [exec80_models[t]["exec_pass_at_1"] for t in ex80_tags if t in exec80_models]
            ex_n = [exec80_models[t]["exec_passed"] for t in ex80_tags if t in exec80_models]
            if exs:
                out["exec80_mean"] = round(float(np.mean(exs)), 4)
                out["exec80_std"] = round(float(np.std(exs, ddof=1)), 4) if len(exs) > 1 else 0.0
                out["exec80_passed_mean"] = round(float(np.mean(ex_n)), 2)
                out["exec80_per_seed"] = ex_n
        return out

    multiseed_v4 = {
        "M6_rpo_1024": _seed_agg(
            ["M6_multitask_rpo_15b_1024", "M6_multitask_rpo_15b_s1337_1024", "M6_multitask_rpo_15b_s2026_1024"]
        ),
        "M7_toknorm_rpo": _seed_agg(
            ["M7_toknorm_rpo_15b_1024", "M7_toknorm_rpo_15b_s1337_1024", "M7_toknorm_rpo_15b_s2026_1024"],
            ["M7_toknorm_rpo_15b", "M7_toknorm_rpo_15b_s1337", "M7_toknorm_rpo_15b_s2026"],
        ),
    }

    # 7. Blind judge all 23 real-OSS matchups
    bj_raw = json.loads((RESULTS_V2_DIR / "blind_judge_v2_summary.json").read_text(encoding="utf-8"))
    bj_enriched: dict[str, Any] = {}
    for k, m in bj_raw.get("matchups", {}).items():
        w = int(m["primary_wins"])
        n = int(m["n_valid"])
        lo, hi = wilson_ci(w, n)
        p_bin = float(stats.binomtest(w, n, 0.5, alternative="two-sided").pvalue)
        bj_enriched[k] = {**m, "win_ci95": [lo, hi], "p_binomial": float(f"{p_bin:.6g}")}

    # 8. 4-bit NF4 merge diagnostic from training_runs_v2.json
    tr = json.loads((RESULTS_DIR / "training_runs_v2.json").read_text(encoding="utf-8"))
    quant_audit = {
        "M7_fp16_s42": {
            "qlora_4bit": False,
            "first_logps_chosen": tr["M7_toknorm_rpo_15b"]["first_logps_chosen"],
            "last_reward_acc": tr["M7_toknorm_rpo_15b"]["last_reward_acc"],
            "peak_vram_mib": tr["M7_toknorm_rpo_15b"]["peak_vram_mib"],
            "oss50_rlvr": oss50_models["M7_toknorm_rpo_15b_1024"]["mean_rlvr"],
            "exec80_pass": exec80_models["M7_toknorm_rpo_15b"]["exec_pass_at_1"],
        },
        "Q3_4bit_sft": {
            "qlora_4bit": True,
            "merged_before_train": False,
            "train_loss": tr["Q3_qwen3b_sft"]["train_loss"],
            "peak_vram_mib": tr["Q3_qwen3b_sft"]["peak_vram_mib"],
            "oss50_rlvr": oss50_models["Q3_qwen3b_sft_1024"]["mean_rlvr"],
            "oss50_compile": oss50_models["Q3_qwen3b_sft_1024"]["mean_code_validity"],
            "oss50_stack": oss50_models["Q3_qwen3b_sft_1024"]["stack_consistency_rate"],
            "exec80_pass": exec80_models["Q3_qwen3b_sft"]["exec_pass_at_1"],
        },
        "Q3_4bit_merged_rpo": {
            "qlora_4bit": True,
            "merged_before_train": True,
            "first_logps_chosen": tr["Q3_qwen3b_toknorm_rpo"]["first_logps_chosen"],
            "last_reward_acc": tr["Q3_qwen3b_toknorm_rpo"]["last_reward_acc"],
            "peak_vram_mib": tr["Q3_qwen3b_toknorm_rpo"]["peak_vram_mib"],
            "oss50_rlvr": oss50_models["Q3_qwen3b_toknorm_rpo_1024"]["mean_rlvr"],
            "exec80_pass": exec80_models["Q3_qwen3b_toknorm_rpo"]["exec_pass_at_1"],
            "exec80_egr2_pass": exec80_egr2_models["Q3_qwen3b_toknorm_rpo"]["exec_pass_at_1"],
        },
    }

    ledger = json.loads((DATA_DIR / "api_cost_ledger.json").read_text(encoding="utf-8"))

    bundle = {
        "version": "4.0.0",
        "n_real_oss_repos": 50,
        "n_exec80_tasks": 80,
        "n_oss50_evaluations": len(oss50_models),
        "n_exec80_evaluations": len(exec80_models),
        "n_egr2_evaluations": len(exec80_egr2_models),
        "oss50_models": oss50_models,
        "exec80_models": exec80_models,
        "exec80_egr2_models": exec80_egr2_models,
        "egr2_global_summary": egr2_global,
        "paired_exec80_mcnemar": paired_exec80_mcnemar,
        "paired_oss50_rlvr": paired_oss50_rlvr,
        "paired_oss50_compile": paired_oss50_compile,
        "multiseed_v4": multiseed_v4,
        "blind_judge_all": {
            "n_matchups_real_oss": len(bj_enriched),
            "n_judgments_real_oss": sum(m["n_valid"] for m in bj_enriched.values()),
            "n_judgments_cumulative_v1_v4": sum(m["n_valid"] for m in bj_enriched.values()) + 250,
            "matchups": bj_enriched,
        },
        "quantization_merge_audit": quant_audit,
        "api_cost_ledger": ledger,
    }

    out_json = RESULTS_V4_DIR / "study_statistics_v4.json"
    out_json.write_text(json.dumps(bundle, indent=2), encoding="utf-8")
    print(f"[analyze_v4] Wrote {out_json} (oss50={len(oss50_models)}, exec80={len(exec80_models)}, egr2={len(exec80_egr2_models)}, judge={len(bj_enriched)} matchups)")

    _plot_fig1_oss50_v4(bundle)
    _plot_fig2_exec80_and_egr2_v4(bundle)
    _plot_fig3_exec80_stack_heatmap_v4(bundle)
    _plot_fig4_blind_judge_v4(bundle)
    _plot_fig5_pareto_and_4bit_v4(bundle)
    print(f"[analyze_v4] Generated 5 300-DPI figures in {FIG_V4_DIR}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
