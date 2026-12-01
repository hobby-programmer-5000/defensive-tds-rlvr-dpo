"""Statistical Analysis & 300-DPI Academic Figure Generator for the Track A Paper.

Reads verified evaluation JSONLs under `paper_study/results/` and dataset summary under
`paper_study/data/dataset_build_summary.json`, then computes:
  - Per-model summary metrics (mean, std, 95% bootstrap CI with 10,000 resamples)
  - Paired Wilcoxon signed-rank tests, paired bootstrap delta 95% CIs, Cohen's d, win/tie/loss counts
  - RQ1 Failure-Mode Taxonomy counts & rates across all 7 evaluated systems
  - Per-stack (8 stacks) & Real-OSS 6-repository subset breakdown
  - RQ4 Cost-Accuracy & Latency/VRAM Pareto table
  - 4 publication-ready 300-DPI matplotlib figures in `paper_study/figures/`
  - Complete machine-readable stats bundle in `paper_study/results/study_statistics.json`
"""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import numpy as np
from scipy import stats

STUDY_DIR = Path(__file__).resolve().parent
DATA_DIR = STUDY_DIR / "data"
RESULTS_DIR = STUDY_DIR / "results"
FIG_DIR = STUDY_DIR / "figures"

MODEL_ORDER = [
    ("M0_base_15b", "M0: Base 1.5B", "#7F8C8D"),
    ("M1_sft_15b", "M1: SFT 1.5B", "#E69F00"),
    ("M2_synth_dpo_15b", "M2: Off-Policy DPO", "#56B4E9"),
    ("M3_onpolicy_dpo_15b", "M3: On-Policy DPO", "#009E73"),
    ("M4_sft_dpo_15b", "M4: SFT+On-Policy DPO", "#0072B2"),
    ("B1_ollama_7b", "B1: Local 7B (Ollama)", "#CC79A7"),
    ("U1_frontier_hydrogen", "U1: Frontier Teacher", "#D55E00"),
]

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


def _load_eval_rows(tag: str) -> dict[str, dict[str, Any]]:
    p = RESULTS_DIR / f"eval_{tag}.jsonl"
    if not p.exists():
        raise FileNotFoundError(f"Missing evaluation file: {p}")
    out: dict[str, dict[str, Any]] = {}
    for line in p.read_text(encoding="utf-8").splitlines():
        if line.strip():
            r = json.loads(line)
            out[str(r["scenario_id"])] = r
    return out


def _load_meta(tag: str) -> dict[str, Any]:
    p = RESULTS_DIR / f"eval_{tag}_meta.json"
    return json.loads(p.read_text(encoding="utf-8")) if p.exists() else {}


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


def compute_model_metrics(rows: list[dict[str, Any]], meta: dict[str, Any]) -> dict[str, Any]:
    n = len(rows)
    rlvr = np.array([r["rlvr"]["total_score"] for r in rows], dtype=float)
    high = np.array([r["rlvr"]["high_fact_recall"] for r in rows], dtype=float)
    fact = np.array([r["rlvr"]["fact_recall"] for r in rows], dtype=float)
    loc = np.array([r["rlvr"]["location_grounding"] for r in rows], dtype=float)
    slop = np.array([r["rlvr"]["slop_penalty"] for r in rows], dtype=float)
    lens = np.array([len(r["response"].split()) for r in rows], dtype=float)
    lat = np.array([float(r.get("elapsed_s", 0.0)) for r in rows], dtype=float)

    missed_high_n = sum(1 for r in rows if len(r["rlvr"]["missed_high_facts"]) > 0)
    cross_stack_n = sum(1 for r in rows if r["rlvr"]["cross_stack_hallucination"])
    stack_ok_n = sum(1 for r in rows if r["rlvr"]["stack_consistent"])
    invented_n = sum(1 for r in rows if len(r["rlvr"]["invented_rule_ids"]) > 0)
    trunc_n = sum(1 for r in rows if r["rlvr"]["truncated"])
    inc_loc_n = sum(1 for r in rows if r["rlvr"]["location_grounding"] < 1.0)
    slop_hit_n = sum(1 for r in rows if r["rlvr"]["slop_penalty"] > 0.0)

    oss_rows = [r for r in rows if r.get("is_real_oss")]
    ood_rows = [r for r in rows if not r.get("is_real_oss")]

    per_stack: dict[str, float] = {}
    for st in STACKS:
        st_rows = [r for r in rows if r["stack"] == st]
        per_stack[st] = round(float(np.mean([r["rlvr"]["total_score"] for r in st_rows])), 4) if st_rows else 0.0

    rlvr_ci = bootstrap_ci(rlvr)
    high_ci = bootstrap_ci(high)

    # Marginal cost per 1,000 reviews
    if "total_cost_usd" in meta and n > 0:
        cost_per_1k = round((float(meta["total_cost_usd"]) / n) * 1000.0, 2)
    else:
        cost_per_1k = 0.0

    return {
        "n": n,
        "mean_rlvr": round(float(rlvr.mean()), 4),
        "std_rlvr": round(float(rlvr.std(ddof=1)), 4),
        "rlvr_ci95": list(rlvr_ci),
        "mean_high_recall": round(float(high.mean()), 4),
        "high_ci95": list(high_ci),
        "mean_fact_recall": round(float(fact.mean()), 4),
        "mean_location_grounding": round(float(loc.mean()), 4),
        "stack_consistent_rate": round(stack_ok_n / n, 4),
        "mean_slop_penalty": round(float(slop.mean()), 4),
        "mean_words": round(float(lens.mean()), 1),
        "mean_latency_s": round(float(lat.mean()), 2),
        "peak_vram_mib": meta.get("peak_vram_mib"),
        "tokens_per_sec": meta.get("tokens_per_sec"),
        "cost_per_1k_reviews_usd": cost_per_1k,
        "ood_44_mean_rlvr": round(float(np.mean([r["rlvr"]["total_score"] for r in ood_rows])), 4) if ood_rows else 0.0,
        "real_oss_6_mean_rlvr": round(float(np.mean([r["rlvr"]["total_score"] for r in oss_rows])), 4) if oss_rows else 0.0,
        "real_oss_6_high_recall": round(float(np.mean([r["rlvr"]["high_fact_recall"] for r in oss_rows])), 4) if oss_rows else 0.0,
        "per_stack_rlvr": per_stack,
        "failure_taxonomy": {
            "missed_high_count": missed_high_n,
            "missed_high_pct": round(100.0 * missed_high_n / n, 1),
            "cross_stack_count": cross_stack_n,
            "cross_stack_pct": round(100.0 * cross_stack_n / n, 1),
            "invented_rule_count": invented_n,
            "invented_rule_pct": round(100.0 * invented_n / n, 1),
            "truncated_count": trunc_n,
            "truncated_pct": round(100.0 * trunc_n / n, 1),
            "incomplete_location_count": inc_loc_n,
            "incomplete_location_pct": round(100.0 * inc_loc_n / n, 1),
            "slop_triggered_count": slop_hit_n,
            "slop_triggered_pct": round(100.0 * slop_hit_n / n, 1),
        },
    }


def _configure_matplotlib() -> None:
    plt.rcParams.update(
        {
            "font.family": "DejaVu Sans",
            "font.size": 9.5,
            "axes.titlesize": 10.5,
            "axes.titleweight": "bold",
            "axes.labelsize": 9.5,
            "xtick.labelsize": 8.5,
            "ytick.labelsize": 8.5,
            "legend.fontsize": 8.5,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "figure.dpi": 300,
            "savefig.dpi": 300,
            "savefig.bbox": "tight",
        }
    )


def plot_fig1_pipeline() -> None:
    """Fig 1: Clean horizontal system architecture of Hybrid RLVR+RLAIF On-Policy DPO."""
    fig, ax = plt.subplots(figsize=(10.5, 3.0))
    ax.set_xlim(0, 10.5)
    ax.set_ylim(0, 3.0)
    ax.axis("off")

    boxes = [
        (0.15, 1.0, 1.75, 1.15, "#EDF2F7", "#2D3748", "1. Polyglot Static\nAudit Engine ($0)\n8 Stacks + IaC + Deps\nDeterministic JSON"),
        (2.25, 1.65, 1.95, 1.0, "#FFF5EB", "#D55E00", "2a. Frontier Teacher\nGemini 4 Hydrogen\n(200 Train Reviews)"),
        (2.25, 0.35, 1.95, 1.0, "#F0F4F8", "#4A5568", "2b. True On-Policy\nBase 1.5B Negatives\n(Native FP16, $0)"),
        (4.55, 1.65, 1.95, 1.0, "#E6FFFA", "#009E73", "3a. Deterministic RLVR\n6-Metric Verifier ($0)\n(Weight = 0.60)"),
        (4.55, 0.35, 1.95, 1.0, "#EBF8FF", "#0072B2", "3b. Debiased RLAIF\nGemini 3.5 Flash-Lite\nA/B Swap (W = 0.40)"),
        (6.85, 1.0, 1.65, 1.15, "#EBF4FF", "#0072B2", "4. 2-Stage 8GB LoRA\nSFT -> On-Policy DPO\nQwen2.5-Coder-1.5B\n(Beta=0.1, r=8)"),
        (8.85, 1.0, 1.50, 1.15, "#F0FFF4", "#22543D", "5. Local Reviewer\n100% On-Premise\n$0 / 1k Reviews\nZero Code Egress"),
    ]

    for x, y, w, h, fc, ec, label in boxes:
        rect = mpatches.FancyBboxPatch(
            (x, y), w, h, boxstyle="round,pad=0.06,rounding_size=0.12",
            facecolor=fc, edgecolor=ec, linewidth=1.4,
        )
        ax.add_patch(rect)
        ax.text(x + w / 2, y + h / 2, label, ha="center", va="center", fontsize=8.0, color="#1A202C", linespacing=1.28)

    arrow_kw = dict(arrowstyle="-|>,head_width=0.22,head_length=0.35", color="#4A5568", lw=1.3)
    # 1 -> 2a & 2b
    ax.annotate("", xy=(2.22, 2.15), xytext=(1.93, 1.72), arrowprops=arrow_kw)
    ax.annotate("", xy=(2.22, 0.85), xytext=(1.93, 1.40), arrowprops=arrow_kw)
    # 2a, 2b -> 3a, 3b
    ax.annotate("", xy=(4.52, 2.15), xytext=(4.23, 2.15), arrowprops=arrow_kw)
    ax.annotate("", xy=(4.52, 0.85), xytext=(4.23, 0.85), arrowprops=arrow_kw)
    ax.annotate("", xy=(4.52, 1.95), xytext=(4.23, 1.05), arrowprops=dict(arrowstyle="-|>", color="#A0AEC0", lw=0.9, ls="--"))
    ax.annotate("", xy=(4.52, 1.05), xytext=(4.23, 1.95), arrowprops=dict(arrowstyle="-|>", color="#A0AEC0", lw=0.9, ls="--"))
    # 3a, 3b -> 4
    ax.annotate("", xy=(6.82, 1.72), xytext=(6.53, 2.15), arrowprops=arrow_kw)
    ax.annotate("", xy=(6.82, 1.40), xytext=(6.53, 0.85), arrowprops=arrow_kw)
    # 4 -> 5
    ax.annotate("", xy=(8.82, 1.575), xytext=(8.53, 1.575), arrowprops=arrow_kw)

    ax.set_title("Defensive TDS Hybrid RLVR + Position-Debiased RLAIF On-Policy DPO Pipeline", pad=6, fontsize=10.5)
    fig.savefig(FIG_DIR / "fig1_pipeline_arch.png")
    plt.close(fig)


def plot_fig2_ablation_ci(summary: dict[str, Any]) -> None:
    """Fig 2: 7-system ablation comparison with 95% bootstrap CIs on Overall RLVR & HIGH Recall."""
    labels = [lbl for _, lbl, _ in MODEL_ORDER]
    tags = [tag for tag, _, _ in MODEL_ORDER]
    colors = [col for _, _, col in MODEL_ORDER]

    rlvr_means = [summary["models"][t]["mean_rlvr"] for t in tags]
    rlvr_lo = [summary["models"][t]["mean_rlvr"] - summary["models"][t]["rlvr_ci95"][0] for t in tags]
    rlvr_hi = [summary["models"][t]["rlvr_ci95"][1] - summary["models"][t]["mean_rlvr"] for t in tags]

    high_means = [summary["models"][t]["mean_high_recall"] for t in tags]
    high_lo = [summary["models"][t]["mean_high_recall"] - summary["models"][t]["high_ci95"][0] for t in tags]
    high_hi = [summary["models"][t]["high_ci95"][1] - summary["models"][t]["mean_high_recall"] for t in tags]

    x = np.arange(len(labels))
    width = 0.37

    fig, ax = plt.subplots(figsize=(9.2, 4.3))
    bars1 = ax.bar(
        x - width / 2, rlvr_means, width, yerr=[rlvr_lo, rlvr_hi], capsize=3,
        color=colors, edgecolor="#1A202C", linewidth=0.7, label="Composite RLVR Score (0–1)",
        error_kw=dict(ecolor="#2D3748", lw=1.0),
    )
    bars2 = ax.bar(
        x + width / 2, high_means, width, yerr=[high_lo, high_hi], capsize=3,
        color=colors, alpha=0.45, hatch="///", edgecolor="#1A202C", linewidth=0.7,
        label="HIGH-Severity Fact Recall (0–1)",
        error_kw=dict(ecolor="#2D3748", lw=1.0),
    )

    for b, m, ehi in zip(bars1, rlvr_means, rlvr_hi):
        ax.text(b.get_x() + b.get_width() / 2, m + ehi + 0.018, f"{m:.3f}", ha="center", va="bottom", fontsize=7.6, fontweight="bold")
    for b, m, ehi in zip(bars2, high_means, high_hi):
        ax.text(b.get_x() + b.get_width() / 2, m + ehi + 0.018, f"{m:.3f}", ha="center", va="bottom", fontsize=7.4, color="#2D3748")

    # Visual separator between 1.5B ablation models and cross-scale baselines
    ax.axvline(4.5, color="#A0AEC0", linestyle="--", linewidth=1.1)
    ax.text(2.0, 1.10, "Controlled 1.5B Local Ablation (8GB GPU)", ha="center", fontsize=8.5, color="#2D3748", fontweight="bold")
    ax.text(5.5, 1.10, "Cross-Scale Refs", ha="center", fontsize=8.5, color="#2D3748", fontweight="bold")

    ax.set_ylabel("Score on Disjoint Held-Out Benchmark (N = 50)")
    ax.set_xticks(x)
    ax.set_xticklabels(labels, rotation=18, ha="right")
    ax.set_ylim(0.0, 1.17)
    ax.yaxis.grid(True, linestyle=":", alpha=0.55)
    ax.set_axisbelow(True)
    ax.legend(loc="lower right", frameon=True, facecolor="white", framealpha=0.9)
    ax.set_title("Controlled 5-Way 1.5B Ablation vs. Local 7B & Frontier Reference (95% Bootstrap CI)")
    fig.savefig(FIG_DIR / "fig2_ablation_ci.png")
    plt.close(fig)


def plot_fig3_failure_taxonomy(summary: dict[str, Any]) -> None:
    """Fig 3: Failure Mode Taxonomy (%) across all 7 models on N=50 held-out benchmark."""
    tags = [t for t, _, _ in MODEL_ORDER]
    short_labels = ["M0\nBase", "M1\nSFT", "M2\nOff-Pol", "M3\nOn-Pol", "M4\nSFT+DPO", "B1\nLocal 7B", "U1\nFrontier"]
    failure_keys = [
        ("missed_high_pct", "Missed >=1 HIGH Finding", "#D55E00"),
        ("incomplete_location_pct", "Incomplete file:line", "#E69F00"),
        ("cross_stack_pct", "Cross-Stack Hallucination", "#CC79A7"),
        ("truncated_pct", "Truncation / Unclosed Fence", "#56B4E9"),
        ("invented_rule_pct", "Invented TDS-* Rule ID", "#0072B2"),
    ]

    x = np.arange(len(tags))
    width = 0.155
    fig, ax = plt.subplots(figsize=(9.4, 4.0))

    for i, (fkey, flabel, fcol) in enumerate(failure_keys):
        vals = [summary["models"][t]["failure_taxonomy"][fkey] for t in tags]
        offset = (i - 2) * width
        bars = ax.bar(x + offset, vals, width, label=flabel, color=fcol, edgecolor="#1A202C", linewidth=0.5)
        for b, v in zip(bars, vals):
            if v >= 4.0:
                ax.text(b.get_x() + b.get_width() / 2, v + 1.0, f"{v:.0f}%", ha="center", va="bottom", fontsize=6.8)

    ax.axvline(4.5, color="#A0AEC0", linestyle="--", linewidth=1.0)
    ax.set_ylabel("Failure Rate on Held-Out Set (%, Lower is Better)")
    ax.set_xticks(x)
    ax.set_xticklabels(short_labels)
    ax.set_ylim(0, 108.0)
    ax.yaxis.grid(True, linestyle=":", alpha=0.55)
    ax.set_axisbelow(True)
    ax.legend(
        loc="upper center", bbox_to_anchor=(0.5, 1.15), ncol=3,
        frameon=True, facecolor="white", framealpha=0.95, fontsize=8.0,
    )
    ax.set_title("RQ1 Failure-Mode Breakdown Across Alignment Strategies & Model Scales (N = 50)", pad=34)
    fig.savefig(FIG_DIR / "fig3_failure_taxonomy.png")
    plt.close(fig)


def plot_fig4_stack_and_pareto(summary: dict[str, Any]) -> None:
    """Fig 4: (a) Per-Stack + Real-OSS RLVR comparison, (b) Cost vs Accuracy Pareto Frontier."""
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10.6, 4.1), gridspec_kw={"width_ratios": [1.35, 1.0]})

    # Panel (a): Per-Stack + Real-OSS 6-case comparison for M0, M4, B1, U1
    cats = [STACK_LABELS[s] for s in STACKS] + ["Real OSS\n(6 Repos)"]
    compare = [
        ("M0_base_15b", "M0: Base 1.5B", "#7F8C8D"),
        ("M1_sft_15b", "M1: SFT 1.5B", "#E69F00"),
        ("M4_sft_dpo_15b", "M4: SFT+On-Policy DPO", "#0072B2"),
        ("B1_ollama_7b", "B1: Local 7B", "#CC79A7"),
        ("U1_frontier_hydrogen", "U1: Frontier", "#D55E00"),
    ]
    x = np.arange(len(cats))
    w = 0.155
    for idx, (tag, lbl, col) in enumerate(compare):
        m = summary["models"][tag]
        vals = [m["per_stack_rlvr"][s] for s in STACKS] + [m["real_oss_6_mean_rlvr"]]
        ax1.bar(x + (idx - 2) * w, vals, w, label=lbl, color=col, edgecolor="#1A202C", linewidth=0.45)

    ax1.axvline(7.5, color="#A0AEC0", linestyle="--", linewidth=1.0)
    ax1.set_xticks(x)
    ax1.set_xticklabels(cats, rotation=24, ha="right", fontsize=8.0)
    ax1.set_ylabel("Mean RLVR Score")
    ax1.set_ylim(0.0, 1.24)
    ax1.yaxis.grid(True, linestyle=":", alpha=0.55)
    ax1.set_axisbelow(True)
    ax1.legend(loc="upper center", ncol=3, fontsize=7.0, frameon=True, facecolor="white", framealpha=0.95)
    ax1.set_title("(a) Cross-Stack & Real-OSS Generalization")

    # Panel (b): Marginal Latency vs RLVR Score with clean non-overlapping callouts
    label_offsets = {
        "U1_frontier_hydrogen": (2.5, 0.008),
        "M4_sft_dpo_15b": (4.0, 0.028),
        "M1_sft_15b": (4.0, -0.022),
        "M3_onpolicy_dpo_15b": (4.0, 0.022),
        "M2_synth_dpo_15b": (4.0, -0.028),
        "M0_base_15b": (2.5, 0.005),
        "B1_ollama_7b": (-11.0, 0.032),
    }
    for tag, lbl, col in MODEL_ORDER:
        m = summary["models"][tag]
        lat = m["mean_latency_s"]
        sc = m["mean_rlvr"]
        cost = m["cost_per_1k_reviews_usd"]
        marker = "*" if tag == "M4_sft_dpo_15b" else ("D" if tag == "U1_frontier_hydrogen" else "o")
        msize = 185 if tag == "M4_sft_dpo_15b" else 80
        ax2.scatter(lat, sc, s=msize, color=col, marker=marker, edgecolor="#1A202C", linewidth=0.9, zorder=5)
        cost_str = f"${cost:.2f}/1k" if cost > 0 else "$0 Local"
        short = lbl.split(":")[0] + f" ({cost_str})"
        dx, dy = label_offsets.get(tag, (1.5, 0.015))
        ax2.annotate(
            short,
            (lat, sc),
            xytext=(lat + dx, sc + dy),
            fontsize=7.6,
            fontweight="bold" if tag == "M4_sft_dpo_15b" else "normal",
            arrowprops=dict(arrowstyle="-", color="#718096", lw=0.7, shrinkA=0, shrinkB=4),
        )

    ax2.set_xlabel("Mean Review Latency (seconds / repo, lower is faster)")
    ax2.set_ylabel("Mean RLVR Score (N = 50)")
    ax2.set_ylim(0.50, 1.07)
    ax2.set_xlim(0.0, 38.0)
    ax2.grid(True, linestyle=":", alpha=0.55)
    ax2.set_title("(b) Latency–Accuracy & Marginal Cost Trade-off")

    fig.tight_layout()
    fig.savefig(FIG_DIR / "fig4_stack_and_pareto.png")
    plt.close(fig)


def main() -> int:
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    heldout = json.loads((DATA_DIR / "heldout_50.json").read_text(encoding="utf-8"))
    ordered_ids = [s["scenario_id"] for s in heldout]

    eval_maps: dict[str, dict[str, dict[str, Any]]] = {}
    metas: dict[str, dict[str, Any]] = {}
    model_summaries: dict[str, Any] = {}

    for tag, _, _ in MODEL_ORDER:
        em = _load_eval_rows(tag)
        missing = [sid for sid in ordered_ids if sid not in em]
        if missing:
            raise RuntimeError(f"{tag} missing {len(missing)} held-out evaluations: {missing[:5]}")
        eval_maps[tag] = em
        metas[tag] = _load_meta(tag)
        ordered_rows = [em[sid] for sid in ordered_ids]
        model_summaries[tag] = compute_model_metrics(ordered_rows, metas[tag])

    # Pairwise significance tests (aligned strictly on ordered_ids!)
    def _vec(tag: str, field: str = "total_score") -> np.ndarray:
        return np.array([eval_maps[tag][sid]["rlvr"][field] for sid in ordered_ids], dtype=float)

    comparisons: dict[str, Any] = {}
    pairs = [
        ("M4_sft_dpo_15b", "M0_base_15b"),
        ("M4_sft_dpo_15b", "M1_sft_15b"),
        ("M4_sft_dpo_15b", "M2_synth_dpo_15b"),
        ("M4_sft_dpo_15b", "M3_onpolicy_dpo_15b"),
        ("M4_sft_dpo_15b", "B1_ollama_7b"),
        ("M4_sft_dpo_15b", "U1_frontier_hydrogen"),
        ("M3_onpolicy_dpo_15b", "M0_base_15b"),
        ("M3_onpolicy_dpo_15b", "M2_synth_dpo_15b"),
        ("M3_onpolicy_dpo_15b", "M1_sft_15b"),
        ("M2_synth_dpo_15b", "M0_base_15b"),
        ("M1_sft_15b", "M0_base_15b"),
        ("B1_ollama_7b", "M0_base_15b"),
    ]
    for a_tag, b_tag in pairs:
        key = f"{a_tag}__vs__{b_tag}"
        comparisons[key] = {
            "rlvr_total": paired_stats(_vec(a_tag, "total_score"), _vec(b_tag, "total_score")),
            "high_fact_recall": paired_stats(_vec(a_tag, "high_fact_recall"), _vec(b_tag, "high_fact_recall")),
            "location_grounding": paired_stats(_vec(a_tag, "location_grounding"), _vec(b_tag, "location_grounding")),
        }

    # Include training runs and dataset build summary for one-stop verification
    ds_summary_path = DATA_DIR / "dataset_build_summary.json"
    train_runs_path = RESULTS_DIR / "training_runs.json"
    summary = {
        "n_heldout": len(ordered_ids),
        "n_real_oss": sum(1 for s in heldout if s.get("is_real_oss")),
        "models": model_summaries,
        "paired_comparisons": comparisons,
        "dataset_summary": json.loads(ds_summary_path.read_text(encoding="utf-8")) if ds_summary_path.exists() else {},
        "training_runs": json.loads(train_runs_path.read_text(encoding="utf-8")) if train_runs_path.exists() else {},
    }

    (RESULTS_DIR / "study_statistics.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")

    _configure_matplotlib()
    plot_fig1_pipeline()
    plot_fig2_ablation_ci(summary)
    plot_fig3_failure_taxonomy(summary)
    plot_fig4_stack_and_pareto(summary)

    print("[analyze_and_plot] Saved study_statistics.json and 4 high-DPI figures to paper_study/figures/.", flush=True)
    for tag, lbl, _ in MODEL_ORDER:
        m = model_summaries[tag]
        ft = m["failure_taxonomy"]
        print(
            f"  {lbl:28s} | RLVR={m['mean_rlvr']:.4f} {m['rlvr_ci95']} | HIGH={m['mean_high_recall']:.4f} | "
            f"Loc={m['mean_location_grounding']:.4f} | MissH={ft['missed_high_pct']:4.1f}% | "
            f"XStack={ft['cross_stack_pct']:4.1f}% | Trunc={ft['truncated_pct']:4.1f}% | OSS6={m['real_oss_6_mean_rlvr']:.4f}"
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
