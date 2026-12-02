"""Extract 100% Pure pi_SFT Self-Play Execution-Verified DPO Pairs from Cached Rollouts."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

DATA_DIR = Path(__file__).resolve().parent / "data"


def extract_pairs(rollouts_path: Path, out_jsonl: Path, out_meta: Path) -> dict[str, Any]:
    train_map = {
        s["scenario_id"]: s
        for s in json.loads((DATA_DIR / "train_200.json").read_text(encoding="utf-8"))
    }
    rollouts = [
        json.loads(l)
        for l in rollouts_path.read_text(encoding="utf-8").splitlines()
        if l.strip()
    ]

    def _collect(strict_high: float, min_compile: float, require_non_trunc: bool) -> list[dict[str, Any]]:
        rows: list[dict[str, Any]] = []
        for r in rollouts:
            sc = train_map[r["scenario_id"]]
            cands = r["rollouts"]
            good = [
                c
                for c in cands
                if ((not require_non_trunc) or (not c["metrics"]["truncated"]))
                and c["metrics"]["high_fact_recall"] >= strict_high
                and c["metrics"]["compile_rate"] >= min_compile
            ]
            bad = [
                c
                for c in cands
                if c["metrics"]["truncated"]
                or c["metrics"]["compile_rate"] < 0.99
                or c["metrics"]["rlvr_score"] < 0.90
            ]
            if not (good and bad):
                continue
            best = min(
                good,
                key=lambda c: (
                    c["metrics"]["truncated"],
                    c["metrics"]["output_tokens"] > 635,
                    -c["metrics"]["compile_rate"],
                    c["metrics"]["output_tokens"],
                    -c["metrics"]["rlvr_score"],
                ),
            )
            worst = min(bad, key=lambda c: (c["metrics"]["composite"], -c["metrics"]["output_tokens"]))
            if best["k"] == worst["k"]:
                continue
            if best["metrics"]["composite"] <= worst["metrics"]["composite"] + 0.04:
                continue
            rows.append(
                {
                    "prompt": sc["prompt"],
                    "chosen": best["response"],
                    "rejected": worst["response"],
                    "metadata": {
                        "scenario_id": sc["scenario_id"],
                        "stack": sc["stack"],
                        "chosen_source": "pi_sft_pure_selfplay",
                        "chosen_rlvr": best["metrics"]["rlvr_score"],
                        "rejected_rlvr": worst["metrics"]["rlvr_score"],
                        "chosen_compile": best["metrics"]["compile_rate"],
                        "rejected_compile": worst["metrics"]["compile_rate"],
                        "chosen_tokens": best["metrics"]["output_tokens"],
                        "rejected_tokens": worst["metrics"]["output_tokens"],
                        "chosen_truncated": best["metrics"]["truncated"],
                        "rejected_truncated": worst["metrics"]["truncated"],
                    },
                }
            )
        return rows

    rows = _collect(1.0, 0.75, True)
    tier = "strict_non_trunc_high1_compile075"
    if len(rows) < 40:
        rows = _collect(0.9, 0.5, False)
        tier = "relaxed_best_vs_worst_selfplay"
    if len(rows) < 25:
        # Fallback: best vs worst rollout whenever composite margin >= 0.05
        rows = []
        tier = "all_margin_selfplay"
        for r in rollouts:
            sc = train_map[r["scenario_id"]]
            ordered = sorted(r["rollouts"], key=lambda c: c["metrics"]["composite"])
            worst, best = ordered[0], ordered[-1]
            if best["metrics"]["composite"] - worst["metrics"]["composite"] >= 0.05:
                rows.append(
                    {
                        "prompt": sc["prompt"],
                        "chosen": best["response"],
                        "rejected": worst["response"],
                        "metadata": {
                            "scenario_id": sc["scenario_id"],
                            "stack": sc["stack"],
                            "chosen_source": "pi_sft_pure_selfplay",
                            "chosen_rlvr": best["metrics"]["rlvr_score"],
                            "rejected_rlvr": worst["metrics"]["rlvr_score"],
                            "chosen_compile": best["metrics"]["compile_rate"],
                            "rejected_compile": worst["metrics"]["compile_rate"],
                            "chosen_tokens": best["metrics"]["output_tokens"],
                            "rejected_tokens": worst["metrics"]["output_tokens"],
                            "chosen_truncated": best["metrics"]["truncated"],
                            "rejected_truncated": worst["metrics"]["truncated"],
                        },
                    }
                )

    out_jsonl.write_text("\n".join(json.dumps(x, ensure_ascii=False) for x in rows) + "\n", encoding="utf-8")
    n = max(1, len(rows))
    meta = {
        "n_pairs": len(rows),
        "selection_tier": tier,
        "chosen_source": "100% pi_sft pure self-play (zero teacher fallback)",
        "mean_chosen_rlvr": round(sum(r["metadata"]["chosen_rlvr"] for r in rows) / n, 4),
        "mean_rejected_rlvr": round(sum(r["metadata"]["rejected_rlvr"] for r in rows) / n, 4),
        "mean_chosen_compile": round(sum(r["metadata"]["chosen_compile"] for r in rows) / n, 4),
        "mean_rejected_compile": round(sum(r["metadata"]["rejected_compile"] for r in rows) / n, 4),
        "mean_chosen_tokens": round(sum(r["metadata"]["chosen_tokens"] for r in rows) / n, 1),
        "mean_rejected_tokens": round(sum(r["metadata"]["rejected_tokens"] for r in rows) / n, 1),
        "chosen_trunc_rate": round(sum(1 for r in rows if r["metadata"]["chosen_truncated"]) / n, 4),
        "rejected_trunc_rate": round(sum(1 for r in rows if r["metadata"]["rejected_truncated"]) / n, 4),
    }
    out_meta.write_text(json.dumps(meta, indent=2), encoding="utf-8")
    print("[extract_selfplay_pairs]", json.dumps(meta, indent=2), flush=True)
    return meta


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--rollouts", required=True)
    parser.add_argument("--out", required=True)
    parser.add_argument("--meta", required=True)
    args = parser.parse_args()
    extract_pairs(DATA_DIR / args.rollouts, DATA_DIR / args.out, DATA_DIR / args.meta)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
