"""v2.0 Statistical Analysis & 300-DPI Publication Figure Generator.

Aggregates all verified v2.0 artifacts:
  - 50/50 100% Real Open-Source Held-Out Evaluations (`paper_study/results_v2/oss50_*.jsonl`)
  - 16-Task Live Runnable Multi-Stack Security Patch Execution Pass@1 (`paper_study/results_v2/exec16_*.jsonl`)
  - Multi-seed replication (`seeds 42, 1337, 2026`) mean +/- std for Qwen2.5-Coder-1.5B (`M1`, `M5`)
  - 2nd Architecture Family (`deepseek-coder-1.3b-instruct`: `D0`, `D1`, `D5`)
  - Multi-Tier Google Hosted Cloud APIs (`A1 Gemma-4-26B-Free`, `A2 Gemini-3.8-Flash`, `U1 Gemini-4-Hydrogen`)
  - Local 7B Baseline (`B1 Ollama qwen2.5:7b-instruct`)
  - Independent Blind Position-Debiased LLM Judge (`blind_judge_v2_summary.json`)
  - Atomic USD API Cost Ledger (`api_cost_ledger.json`)

Emits:
  - `paper_study/results_v2/study_statistics_v2.json`
  - 5 publication-grade 300-DPI figures in `paper_study/figures_v2/`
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
RESULTS_V2_DIR = STUDY_DIR / "results_v2"
FIG_V2_DIR = STUDY_DIR / "figures_v2"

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

PRIMARY_MODELS = [
    ("M0_base_15b", "M0: Qwen 1.5B Base", "#7F8C8D"),
    ("M2_synth_dpo_15b", "M2: Off-Policy DPO", "#56B4E9"),
    ("B1_ollama_7b", "B1: Local 7B (Ollama)", "#CC79A7"),
    ("M3_onpolicy_dpo_15b", "M3: 1-Stage DPO", "#009E73"),
    ("M1_sft_15b", "M1: Qwen 1.5B SFT", "#E69F00"),
    ("M4_sft_dpo_15b", "M4: Stale-Neg DPO", "#6C8EBF"),
    ("M5_selfplay_exec_dpo_15b", "M5: Self-Play Exec-RPO (Ours)", "#005AB5"),
    ("D0_deepseek_base", "D0: DeepSeek 1.3B Base", "#A6ACAF"),
    ("D1_deepseek_sft", "D1: DeepSeek 1.3B SFT", "#F0B27A"),
    ("D5_deepseek_iter_exec_dpo", "D5: DeepSeek Exec-RPO (Ours)", "#1F618D"),
    ("A1_gemma4_26b_free", "A1: Gemma 4 26B (Free API)", "#8E44AD"),
    ("A2_gemini38_flash", "A2: Gemini 3.8 Flash (API)", "#D35400"),
    ("U1_frontier_hydrogen", "U1: Gemini 4 Hydrogen (API)", "#C0392B"),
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


def paired_stats(a: np.ndarray, b: np.ndarray, *, seed: int = 2026) -> dict[str, Any]:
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
        "stage_cost_usd": meta.get("stage_cost_usd", 0.0),
        "by_stack": by_stack,
    }


def _plot_fig1_oss50(stats_bundle: dict[str, Any]) -> None:
    models = [(t, lbl, col) for t, lbl, col in PRIMARY_MODELS if t in stats_bundle["oss50_models"]]
    if not models:
        return
    plt.rcParams.update({"font.family": "DejaVu Sans", "axes.spines.top": False, "axes.spines.right": False})
    fig, ax = plt.subplots(figsize=(11.5, 5.4), dpi=300)

    x = np.arange(len(models))
    w = 0.37
    rlvr_vals = [stats_bundle["oss50_models"][t]["mean_rlvr"] for t, _, _ in models]
    rlvr_err_lo = [stats_bundle["oss50_models"][t]["mean_rlvr"] - stats_bundle["oss50_models"][t]["rlvr_ci95"][0] for t, _, _ in models]
    rlvr_err_hi = [stats_bundle["oss50_models"][t]["rlvr_ci95"][1] - stats_bundle["oss50_models"][t]["mean_rlvr"] for t, _, _ in models]

    comp_vals = [stats_bundle["oss50_models"][t]["mean_code_validity"] for t, _, _ in models]
    comp_err_lo = [stats_bundle["oss50_models"][t]["mean_code_validity"] - stats_bundle["oss50_models"][t]["code_validity_ci95"][0] for t, _, _ in models]
    comp_err_hi = [stats_bundle["oss50_models"][t]["code_validity_ci95"][1] - stats_bundle["oss50_models"][t]["mean_code_validity"] for t, _, _ in models]

    bars1 = ax.bar(x - w / 2, rlvr_vals, w, yerr=[rlvr_err_lo, rlvr_err_hi], capsize=3, color=[c for _, _, c in models], edgecolor="#222", linewidth=0.6, label="Deterministic RLVR Score (95% CI)")
    bars2 = ax.bar(x + w / 2, comp_vals, w, yerr=[comp_err_lo, comp_err_hi], capsize=3, color=[c for _, _, c in models], alpha=0.45, hatch="//", edgecolor="#222", linewidth=0.6, label="Real 5-Language Compiler Code Validity (95% CI)")

    for b, v, hi in zip(bars1, rlvr_vals, [stats_bundle["oss50_models"][t]["rlvr_ci95"][1] for t, _, _ in models]):
        ax.text(b.get_x() + b.get_width() / 2, hi + 0.015, f"{v:.3f}", ha="center", va="bottom", fontsize=7.0, fontweight="bold", rotation=90)
    for b, v, hi in zip(bars2, comp_vals, [stats_bundle["oss50_models"][t]["code_validity_ci95"][1] for t, _, _ in models]):
        ax.text(b.get_x() + b.get_width() / 2, hi + 0.015, f"{v:.2f}", ha="center", va="bottom", fontsize=6.6, color="#333", rotation=90)

    ax.set_xticks(x)
    ax.set_xticklabels([lbl for _, lbl, _ in models], rotation=28, ha="right", fontsize=8.3)
    ax.set_ylim(0.0, 1.24)
    ax.set_ylabel("Score (0.0 – 1.0)", fontsize=10, fontweight="bold")
    ax.set_title("50/50 Real Open-Source Benchmark (8 Web Stacks, Zero Synthetic Leakage): RLVR & Real Compiler Validity", fontsize=11, fontweight="bold", pad=12)
    ax.grid(axis="y", linestyle="--", alpha=0.35)
    ax.legend(loc="upper left", frameon=True, fontsize=8.5, ncol=2)
    fig.tight_layout()
    fig.savefig(FIG_V2_DIR / "fig1_oss50_ablation_v2.png", dpi=300)
    plt.close(fig)


def _plot_fig2_exec_and_multiseed(stats_bundle: dict[str, Any]) -> None:
    plt.rcParams.update({"font.family": "DejaVu Sans", "axes.spines.top": False, "axes.spines.right": False})
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.2, 4.8), dpi=300, gridspec_kw={"width_ratios": [1.35, 1.0]})

    # Panel A: 16-Task Live Runnable Execution Pass@1
    exec_order = [
        (t, lbl, col)
        for t, lbl, col in PRIMARY_MODELS
        if t in stats_bundle["exec16_models"]
    ]
    if exec_order:
        y = np.arange(len(exec_order))
        h = 0.36
        c_rates = [stats_bundle["exec16_models"][t]["compile_pass_at_1"] * 100.0 for t, _, _ in exec_order]
        e_rates = [stats_bundle["exec16_models"][t]["exec_pass_at_1"] * 100.0 for t, _, _ in exec_order]
        ax1.barh(y + h / 2, c_rates, h, color="#BDC3C7", edgecolor="#333", linewidth=0.5, label="Compile Pass@1 (%)")
        ax1.barh(y - h / 2, e_rates, h, color=[c for _, _, c in exec_order], edgecolor="#222", linewidth=0.6, label="Security+Func Exec Pass@1 (%)")
        for yi, ev, cv in zip(y, e_rates, c_rates):
            ax1.text(ev + 1.2, yi - h / 2, f"{ev:.1f}%", va="center", fontsize=7.8, fontweight="bold")
            ax1.text(cv + 1.2, yi + h / 2, f"{cv:.1f}%", va="center", fontsize=7.0, color="#555")
        ax1.set_yticks(y)
        ax1.set_yticklabels([lbl for _, lbl, _ in exec_order], fontsize=8.3)
        ax1.invert_yaxis()
        ax1.set_xlim(0, 118)
        ax1.set_xlabel("Pass@1 (% of 16 Live Runnable Multi-Stack Tasks)", fontsize=9.2, fontweight="bold")
        ax1.set_title("(a) Live Execution Pass@1 (pytest / node / javac / go / rustc)", fontsize=10, fontweight="bold", pad=22)
        ax1.grid(axis="x", linestyle="--", alpha=0.35)
        ax1.legend(loc="upper center", bbox_to_anchor=(0.5, 1.07), ncol=2, frameon=False, fontsize=8.0)

    # Panel B: Cross-Family & 3-Seed Trajectory (Base -> SFT -> Self-Play Exec-RPO)
    stages = ["Base", "Stage-1\nSFT", "Stage-2\nExec-RPO (Ours)"]
    x2 = np.arange(3)
    ms = stats_bundle.get("multiseed_qwen", {})
    om = stats_bundle["oss50_models"]

    if "M0_base_15b" in om and ms.get("M1_640_compile_mean") is not None and ms.get("M5_640_compile_mean") is not None:
        q_means = [om["M0_base_15b"]["mean_code_validity"] * 100.0, ms["M1_640_compile_mean"] * 100.0, ms["M5_640_compile_mean"] * 100.0]
        q_stds = [0.0, ms["M1_640_compile_std"] * 100.0, ms["M5_640_compile_std"] * 100.0]
        ax2.errorbar(x2, q_means, yerr=q_stds, marker="o", linewidth=2.4, markersize=7, capsize=5, color="#005AB5", label="Qwen2.5-Coder-1.5B (640-tok, 3 seeds ± std)")
        q_offsets = [(0, 10), (0, 18), (0, 18)]
        for xi, mv, sd, off in zip(x2, q_means, q_stds, q_offsets):
            lbl = f"{mv:.1f}±{sd:.1f}%" if sd > 0 else f"{mv:.1f}%"
            ax2.annotate(lbl, (xi, mv), textcoords="offset points", xytext=off, ha="center", fontsize=8.0, fontweight="bold", color="#005AB5")

    if all(k in om for k in ("D0_deepseek_base_1024", "D1_deepseek_sft_1024", "D5_deepseek_iter_exec_dpo_1024")):
        d_vals = [om["D0_deepseek_base_1024"]["mean_code_validity"] * 100.0, om["D1_deepseek_sft_1024"]["mean_code_validity"] * 100.0, om["D5_deepseek_iter_exec_dpo_1024"]["mean_code_validity"] * 100.0]
        ax2.plot(x2, d_vals, marker="s", linestyle="--", linewidth=2.2, markersize=7, color="#D35400", label="DeepSeek-Coder-1.3B (1,024-tok, 2nd Family)")
        d_offsets = [(0, 10), (0, -18), (0, -20)]
        for xi, dv, off in zip(x2, d_vals, d_offsets):
            ax2.annotate(f"{dv:.1f}%", (xi, dv), textcoords="offset points", xytext=off, ha="center", fontsize=8.0, fontweight="bold", color="#D35400")

    ax2.set_xticks(x2)
    ax2.set_xticklabels(stages, fontsize=9.0)
    ax2.set_ylim(0.0, 86.0)
    ax2.set_xlim(-0.3, 2.35)
    ax2.set_ylabel("50 Real-OSS Native Compiler Code Validity (%)", fontsize=9.2, fontweight="bold")
    ax2.set_title("(b) Cross-Seed & Cross-Family Compiler Validity", fontsize=10, fontweight="bold", pad=22)
    ax2.grid(True, linestyle="--", alpha=0.35)
    ax2.legend(loc="lower right", fontsize=7.8)

    fig.tight_layout()
    fig.savefig(FIG_V2_DIR / "fig2_exec_pass1_and_multiseed.png", dpi=300)
    plt.close(fig)


def _plot_fig3_stack_heatmap(stats_bundle: dict[str, Any]) -> None:
    keys = [
        ("M0_base_15b", "M0 Base 1.5B"),
        ("M1_sft_15b", "M1 SFT 1.5B"),
        ("M4_sft_dpo_15b", "M4 Stale-DPO"),
        ("M5_selfplay_exec_dpo_15b", "M5 Exec-RPO (640)"),
        ("M5_selfplay_exec_dpo_15b_1024", "M5 Exec-RPO (1024)"),
        ("D5_deepseek_iter_exec_dpo_1024", "D5 DeepSeek (1024)"),
        ("B1_ollama_7b", "B1 Local 7B"),
        ("A2_gemini38_flash", "A2 3.8 Flash"),
        ("U1_frontier_hydrogen", "U1 4 Hydrogen"),
    ]
    present = [(k, lbl) for k, lbl in keys if k in stats_bundle["oss50_models"]]
    if not present:
        return
    mat = np.zeros((len(present), len(STACKS)))
    for i, (k, _) in enumerate(present):
        bs = stats_bundle["oss50_models"][k]["by_stack"]
        for j, st in enumerate(STACKS):
            mat[i, j] = bs.get(st, {}).get("mean_rlvr", 0.0)

    fig, ax = plt.subplots(figsize=(9.6, 4.8), dpi=300)
    im = ax.imshow(mat, cmap="YlGnBu", vmin=0.35, vmax=1.0, aspect="auto")
    ax.set_xticks(np.arange(len(STACKS)))
    ax.set_xticklabels([STACK_LABELS[s] for s in STACKS], fontsize=8.8, rotation=20, ha="right")
    ax.set_yticks(np.arange(len(present)))
    ax.set_yticklabels([lbl for _, lbl in present], fontsize=8.8)
    for i in range(len(present)):
        for j in range(len(STACKS)):
            v = mat[i, j]
            ax.text(j, i, f"{v:.2f}", ha="center", va="center", fontsize=8.2, color="white" if v > 0.78 else "black", fontweight="bold")
    cbar = fig.colorbar(im, ax=ax, fraction=0.03, pad=0.02)
    cbar.set_label("Mean RLVR Score (50 Real OSS Repos)", fontsize=8.8)
    ax.set_title("Per-Stack Generalization Across 50 Distinct Public GitHub Repositories (8 Web Stacks)", fontsize=10.5, fontweight="bold", pad=10)
    fig.tight_layout()
    fig.savefig(FIG_V2_DIR / "fig3_stack_heatmap_v2.png", dpi=300)
    plt.close(fig)


def _plot_fig4_failure_taxonomy(stats_bundle: dict[str, Any]) -> None:
    keys = [
        ("M0_base_15b", "M0 Base"),
        ("M1_sft_15b", "M1 SFT"),
        ("M4_sft_dpo_15b", "M4 Stale-DPO"),
        ("M5_selfplay_exec_dpo_15b", "M5 Exec-RPO\n(640 tok)"),
        ("M5_selfplay_exec_dpo_15b_1024", "M5 Exec-RPO\n(1,024 tok)"),
    ]
    present = [(k, lbl) for k, lbl in keys if k in stats_bundle["oss50_models"]]
    if len(present) < 2:
        return
    modes = [
        ("missed_high_rate", "Missed >=1 HIGH", "#C0392B"),
        ("loc_miss_rate", "Omitted file:line", "#E67E22"),
        ("cross_stack_rate", "Cross-Stack Halluc.", "#8E44AD"),
        ("truncation_rate", "Truncated Review", "#2980B9"),
        ("block_fail_rate", "Compiler Block Fail", "#16A085"),
    ]
    x = np.arange(len(present))
    w = 0.15
    fig, ax = plt.subplots(figsize=(10.2, 4.6), dpi=300)
    for mi, (field, mlabel, mcol) in enumerate(modes):
        vals = []
        for k, _ in present:
            m = stats_bundle["oss50_models"][k]
            if field == "block_fail_rate":
                vals.append((1.0 - m["block_compile_rate"]) * 100.0)
            else:
                vals.append(m[field] * 100.0)
        offset = (mi - 2) * w
        bars = ax.bar(x + offset, vals, w, color=mcol, edgecolor="#222", linewidth=0.5, label=mlabel)
        for b, v in zip(bars, vals):
            if v >= 1.5:
                ax.text(b.get_x() + b.get_width() / 2, v + 1.2, f"{v:.0f}%", ha="center", va="bottom", fontsize=6.8)
    ax.set_xticks(x)
    ax.set_xticklabels([lbl for _, lbl in present], fontsize=9.0)
    ax.set_ylim(0, 112)
    ax.set_ylabel("Failure Rate (%)", fontsize=9.5, fontweight="bold")
    ax.set_title("Failure-Mode & Real Compiler Error Elimination Across Alignment Stages (50 Real OSS Repos)", fontsize=10.5, fontweight="bold")
    ax.grid(axis="y", linestyle="--", alpha=0.35)
    ax.legend(ncol=3, loc="upper right", fontsize=8.0)
    fig.tight_layout()
    fig.savefig(FIG_V2_DIR / "fig4_failure_taxonomy_v2.png", dpi=300)
    plt.close(fig)


def _plot_fig5_pareto(stats_bundle: dict[str, Any]) -> None:
    pts = [
        ("M0_base_15b", "M0 Base 1.5B", "#7F8C8D", "o"),
        ("M1_sft_15b", "M1 SFT 1.5B (640)", "#E69F00", "o"),
        ("M5_selfplay_exec_dpo_15b", "M5 Exec-RPO 1.5B (640)", "#005AB5", "*"),
        ("M5_selfplay_exec_dpo_15b_1024", "M5 Exec-RPO 1.5B (1024)", "#003366", "*"),
        ("D5_deepseek_iter_exec_dpo_1024", "D5 DeepSeek 1.3B (1024)", "#1F618D", "s"),
        ("B1_ollama_7b", "B1 Local 7B", "#CC79A7", "^"),
        ("A1_gemma4_26b_free", "A1 Gemma 4 26B Free", "#8E44AD", "D"),
        ("A2_gemini38_flash", "A2 Gemini 3.8 Flash", "#D35400", "D"),
        ("U1_frontier_hydrogen", "U1 Gemini 4 Hydrogen", "#C0392B", "D"),
    ]
    present = [(k, lbl, c, mk) for k, lbl, c, mk in pts if k in stats_bundle["oss50_models"]]
    if len(present) < 3:
        return
    offsets = {
        "M0_base_15b": (8, 3, "left"),
        "M1_sft_15b": (8, -14, "left"),
        "M5_selfplay_exec_dpo_15b": (8, 5, "left"),
        "M5_selfplay_exec_dpo_15b_1024": (9, -12, "left"),
        "D5_deepseek_iter_exec_dpo_1024": (-8, 8, "right"),
        "B1_ollama_7b": (-8, -14, "right"),
        "A1_gemma4_26b_free": (-8, -14, "right"),
        "A2_gemini38_flash": (9, 5, "left"),
        "U1_frontier_hydrogen": (-9, 6, "right"),
    }
    fig, ax = plt.subplots(figsize=(9.5, 5.2), dpi=300)
    for k, lbl, c, mk in present:
        m = stats_bundle["oss50_models"][k]
        lat = max(0.5, float(m["mean_latency_s"]))
        rlvr = float(m["mean_rlvr"])
        sz = 190 if mk == "*" else 85
        ax.scatter(lat, rlvr, s=sz, c=c, marker=mk, edgecolors="#111", linewidths=0.7, zorder=4)
        dx, dy, ha = offsets.get(k, (7, 3, "left"))
        ax.annotate(lbl, (lat, rlvr), textcoords="offset points", xytext=(dx, dy), ha=ha, fontsize=8.0, fontweight="bold" if mk == "*" else "normal")
    ax.set_xscale("log")
    ax.set_xlim(5.2, 62.0)
    ax.set_xlabel("Mean Per-Repository Latency (seconds, log scale)", fontsize=9.5, fontweight="bold")
    ax.set_ylabel("50 Real-OSS Composite RLVR", fontsize=9.5, fontweight="bold")
    ax.set_ylim(0.50, 1.05)
    ax.set_title("Edge-to-Cloud Pareto Frontier: Latency vs. 50 Real-OSS Quality (Local $0 vs. Hosted Cloud APIs)", fontsize=10.3, fontweight="bold")
    ax.grid(True, which="both", linestyle="--", alpha=0.35)
    fig.tight_layout()
    fig.savefig(FIG_V2_DIR / "fig5_pareto_economics_v2.png", dpi=300)
    plt.close(fig)


def main() -> int:
    FIG_V2_DIR.mkdir(parents=True, exist_ok=True)
    heldout = json.loads((DATA_DIR / "heldout_50_real_oss.json").read_text(encoding="utf-8"))
    sids = [s["scenario_id"] for s in heldout]

    oss50_models: dict[str, Any] = {}
    oss50_vectors: dict[str, np.ndarray] = {}
    oss50_comp_vectors: dict[str, np.ndarray] = {}

    for p in sorted(RESULTS_V2_DIR.glob("oss50_*.jsonl")):
        tag = p.stem[len("oss50_") :]
        rmap = _load_jsonl_map(p, "scenario_id")
        if len(rmap) < len(sids):
            continue
        ordered = [rmap[sid] for sid in sids]
        meta_p = RESULTS_V2_DIR / f"oss50_{tag}_meta.json"
        meta = json.loads(meta_p.read_text(encoding="utf-8")) if meta_p.exists() else {}
        oss50_models[tag] = compute_oss50_metrics(ordered, meta)
        oss50_vectors[tag] = np.array([r["rlvr"]["total_score"] for r in ordered], dtype=float)
        oss50_comp_vectors[tag] = np.array([r["exec_audit"]["code_validity_rate"] for r in ordered], dtype=float)

    exec16_models: dict[str, Any] = {}
    for p in sorted(RESULTS_V2_DIR.glob("exec16_*_meta.json")):
        tag = p.stem[len("exec16_") : -len("_meta")]
        exec16_models[tag] = json.loads(p.read_text(encoding="utf-8"))

    # Paired statistical tests
    paired_defs = [
        ("M5_vs_M0", "M5_selfplay_exec_dpo_15b", "M0_base_15b"),
        ("M5_vs_M1", "M5_selfplay_exec_dpo_15b", "M1_sft_15b"),
        ("M5_vs_M2", "M5_selfplay_exec_dpo_15b", "M2_synth_dpo_15b"),
        ("M5_vs_M3", "M5_selfplay_exec_dpo_15b", "M3_onpolicy_dpo_15b"),
        ("M5_vs_M4", "M5_selfplay_exec_dpo_15b", "M4_sft_dpo_15b"),
        ("M5_vs_B1", "M5_selfplay_exec_dpo_15b", "B1_ollama_7b"),
        ("M4_vs_M1", "M4_sft_dpo_15b", "M1_sft_15b"),
        ("M1_vs_M0", "M1_sft_15b", "M0_base_15b"),
        ("D5_vs_D0", "D5_deepseek_iter_exec_dpo", "D0_deepseek_base"),
        ("D5_vs_D1", "D5_deepseek_iter_exec_dpo", "D1_deepseek_sft"),
        ("D1_vs_D0", "D1_deepseek_sft", "D0_deepseek_base"),
        ("D5_1024_vs_D0_1024", "D5_deepseek_iter_exec_dpo_1024", "D0_deepseek_base_1024"),
        ("D5_1024_vs_D1_1024", "D5_deepseek_iter_exec_dpo_1024", "D1_deepseek_sft_1024"),
        ("M5_1024_vs_M0_1024", "M5_selfplay_exec_dpo_15b_1024", "M0_base_15b_1024"),
        ("M5_1024_vs_M1_1024", "M5_selfplay_exec_dpo_15b_1024", "M1_sft_15b_1024"),
        ("M5_1024_vs_M4_1024", "M5_selfplay_exec_dpo_15b_1024", "M4_sft_dpo_15b_1024"),
    ]
    paired_rlvr: dict[str, Any] = {}
    paired_compile: dict[str, Any] = {}
    for name, a, b in paired_defs:
        if a in oss50_vectors and b in oss50_vectors:
            paired_rlvr[name] = paired_stats(oss50_vectors[a], oss50_vectors[b])
            paired_compile[name] = paired_stats(oss50_comp_vectors[a], oss50_comp_vectors[b])

    # Multi-seed aggregation (seeds 42, 1337, 2026) for BOTH 640-tok and 1,024-tok budgets
    def _agg_seeds(tags: list[str]) -> dict[str, Any]:
        present = [t for t in tags if t in oss50_models]
        if not present:
            return {}
        rlvrs = [oss50_models[t]["mean_rlvr"] for t in present]
        comps = [oss50_models[t]["mean_code_validity"] for t in present]
        bcomps = [oss50_models[t]["block_compile_rate"] for t in present]
        truncs = [oss50_models[t]["truncation_rate"] for t in present]
        stacks = [oss50_models[t]["stack_consistency_rate"] for t in present]
        perfs = [oss50_models[t]["perfect_rlvr_count"] for t in present]
        out: dict[str, Any] = {
            "tags": present,
            "rlvr_mean": round(float(np.mean(rlvrs)), 4),
            "rlvr_std": round(float(np.std(rlvrs, ddof=1)), 4) if len(rlvrs) > 1 else 0.0,
            "compile_mean": round(float(np.mean(comps)), 4),
            "compile_std": round(float(np.std(comps, ddof=1)), 4) if len(comps) > 1 else 0.0,
            "block_compile_mean": round(float(np.mean(bcomps)), 4),
            "block_compile_std": round(float(np.std(bcomps, ddof=1)), 4) if len(bcomps) > 1 else 0.0,
            "trunc_mean": round(float(np.mean(truncs)), 4),
            "stack_mean": round(float(np.mean(stacks)), 4),
            "perfect_mean": round(float(np.mean(perfs)), 2),
        }
        evals = [exec16_models[t]["exec_pass_at_1"] for t in present if t in exec16_models]
        if evals:
            out["exec16_mean"] = round(float(np.mean(evals)), 4)
            out["exec16_std"] = round(float(np.std(evals, ddof=1)), 4) if len(evals) > 1 else 0.0
        return out

    m1_640 = _agg_seeds(["M1_sft_15b", "M1_sft_15b_s1337", "M1_sft_15b_s2026"])
    m5_640 = _agg_seeds(["M5_selfplay_exec_dpo_15b", "M5_selfplay_exec_dpo_15b_s1337", "M5_selfplay_exec_dpo_15b_s2026"])
    m1_1024 = _agg_seeds(["M1_sft_15b_1024", "M1_sft_15b_s1337_1024", "M1_sft_15b_s2026_1024"])
    m5_1024 = _agg_seeds(["M5_selfplay_exec_dpo_15b_1024", "M5_selfplay_exec_dpo_15b_s1337_1024", "M5_selfplay_exec_dpo_15b_s2026_1024"])
    multiseed_qwen: dict[str, Any] = {
        "M1_640": m1_640,
        "M5_640": m5_640,
        "M1_1024": m1_1024,
        "M5_1024": m5_1024,
        "M1_640_compile_mean": m1_640.get("compile_mean"),
        "M1_640_compile_std": m1_640.get("compile_std"),
        "M5_640_compile_mean": m5_640.get("compile_mean"),
        "M5_640_compile_std": m5_640.get("compile_std"),
    }

    # Extra artifacts
    bj_p = RESULTS_V2_DIR / "blind_judge_v2_summary.json"
    tr_p = STUDY_DIR / "results" / "training_runs_v2.json"
    ledger_p = DATA_DIR / "api_cost_ledger.json"

    bundle = {
        "n_real_oss_repos": len(heldout),
        "oss50_models": oss50_models,
        "exec16_models": exec16_models,
        "paired_rlvr_tests": paired_rlvr,
        "paired_compile_tests": paired_compile,
        "multiseed_qwen": multiseed_qwen,
        "blind_judge_v2": json.loads(bj_p.read_text(encoding="utf-8")) if bj_p.exists() else {},
        "training_runs_v2": json.loads(tr_p.read_text(encoding="utf-8")) if tr_p.exists() else {},
        "api_cost_ledger": json.loads(ledger_p.read_text(encoding="utf-8")) if ledger_p.exists() else {},
    }
    out_p = RESULTS_V2_DIR / "study_statistics_v2.json"
    out_p.write_text(json.dumps(bundle, indent=2), encoding="utf-8")

    _plot_fig1_oss50(bundle)
    _plot_fig2_exec_and_multiseed(bundle)
    _plot_fig3_stack_heatmap(bundle)
    _plot_fig4_failure_taxonomy(bundle)
    _plot_fig5_pareto(bundle)

    print(f"[analyze_and_plot_v2] Saved stats ({len(oss50_models)} oss50 models, {len(exec16_models)} exec16 models) & 5 figures to {FIG_V2_DIR}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
