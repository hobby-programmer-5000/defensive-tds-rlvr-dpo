"""Independent Blind, Position-Debiased LLM-as-a-Judge Evaluation on the 50 Held-Out Scenarios.

Mitigates reward-hacking / Goodhart's Law concerns by evaluating our best aligned 1.5B model
against baselines (`M0_base_15b`, `M1_sft_15b`, `M2_synth_dpo_15b`, `M3_onpolicy_dpo_15b`, `B1_ollama_7b`)
using `gemini-3.5-flash-lite` with deterministic alternating A/B position swapping (`idx % 2 == 1`).
Shares the atomic `$4.00` Decimal USD budget ledger (`paper_study/data/api_cost_ledger.json`).
"""

from __future__ import annotations

import argparse
import json
import sys
import threading
from concurrent.futures import ThreadPoolExecutor, as_completed
from decimal import Decimal
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from paper_study.build_study_datasets import (
    LEDGER_PATH,
    BudgetLedger,
    _invoke_with_retry,
    _parse_judge_json,
)
from paper_study.rlvr_en import RLAIF_JUDGE_SYSTEM_PROMPT_EN
from reviewer.providers import load_model_registry

DATA_DIR = Path(__file__).resolve().parent / "data"
RESULTS_DIR = Path(__file__).resolve().parent / "results"


def _load_eval_map(tag: str) -> dict[str, dict[str, Any]]:
    p = RESULTS_DIR / f"eval_{tag}.jsonl"
    out: dict[str, dict[str, Any]] = {}
    for line in p.read_text(encoding="utf-8").splitlines():
        if line.strip():
            r = json.loads(line)
            out[str(r["scenario_id"])] = r
    return out


def judge_head_to_head(
    primary_tag: str,
    opponent_tag: str,
    heldout: list[dict[str, Any]],
    judge_profile: Any,
    ledger: BudgetLedger,
    *,
    workers: int = 4,
) -> dict[str, Any]:
    primary_map = _load_eval_map(primary_tag)
    opp_map = _load_eval_map(opponent_tag)
    out_jsonl = RESULTS_DIR / f"blind_judge_{primary_tag}_vs_{opponent_tag}.jsonl"

    done_ids: set[str] = set()
    if out_jsonl.exists():
        for line in out_jsonl.read_text(encoding="utf-8").splitlines():
            if line.strip():
                done_ids.add(str(json.loads(line)["scenario_id"]))

    todo = [(idx, sc) for idx, sc in enumerate(heldout) if sc["scenario_id"] not in done_ids]
    print(f"[blind_judge] {primary_tag} vs {opponent_tag}: todo={len(todo)}/{len(heldout)}", flush=True)

    write_lock = threading.Lock()
    stopped = threading.Event()

    def _run_one(idx: int, sc: dict[str, Any]) -> dict[str, Any] | None:
        if stopped.is_set() or not ledger.can_spend(Decimal("0.004")):
            stopped.set()
            return None
        sid = sc["scenario_id"]
        p_txt = primary_map[sid]["response"]
        o_txt = opp_map[sid]["response"]
        swap = (idx % 2 == 1)
        resp_a, resp_b = (o_txt, p_txt) if swap else (p_txt, o_txt)
        audit_compact = json.dumps(sc["audit_json"], indent=2)
        prompt = (
            f"Ground-Truth Static Audit JSON (stack={sc['stack']}):\n```json\n{audit_compact}\n```\n\n"
            f"=== Response A ===\n{resp_a}\n\n"
            f"=== Response B ===\n{resp_b}\n\n"
            "Return ONLY the JSON verdict."
        )
        res = _invoke_with_retry(judge_profile, prompt, RLAIF_JUDGE_SYSTEM_PROMPT_EN)
        ledger.record(f"blind_judge_{primary_tag}_vs_{opponent_tag}", res)
        try:
            parsed = _parse_judge_json(res.text)
            w_raw = parsed["winner_raw"]
            if swap:
                winner = opponent_tag if w_raw == "A" else primary_tag
                s_prim, s_opp = parsed["score_b"], parsed["score_a"]
            else:
                winner = primary_tag if w_raw == "A" else opponent_tag
                s_prim, s_opp = parsed["score_a"], parsed["score_b"]
            ok = True
            reason = parsed["reason"]
        except Exception as exc:
            winner = "PARSE_ERR"
            s_prim, s_opp = 0, 0
            ok = False
            reason = f"parse_error: {exc}"

        row = {
            "scenario_id": sid,
            "stack": sc["stack"],
            "is_real_oss": bool(sc.get("is_real_oss", False)),
            "swap_positions": swap,
            "winner": winner,
            "score_primary": s_prim,
            "score_opponent": s_opp,
            "parse_ok": ok,
            "reason": reason,
        }
        with write_lock:
            with out_jsonl.open("a", encoding="utf-8") as f:
                f.write(json.dumps(row, ensure_ascii=False) + "\n")
        return row

    if todo:
        with ThreadPoolExecutor(max_workers=workers) as ex:
            futs = [ex.submit(_run_one, idx, sc) for idx, sc in todo]
            for fut in as_completed(futs):
                fut.result()

    rows = [json.loads(l) for l in out_jsonl.read_text(encoding="utf-8").splitlines() if l.strip()]
    valid = [r for r in rows if r.get("parse_ok")]
    p_wins = sum(1 for r in valid if r["winner"] == primary_tag)
    o_wins = sum(1 for r in valid if r["winner"] == opponent_tag)
    s0 = [r for r in valid if not r["swap_positions"]]
    s1 = [r for r in valid if r["swap_positions"]]
    wr0 = sum(1 for r in s0 if r["winner"] == primary_tag) / max(1, len(s0))
    wr1 = sum(1 for r in s1 if r["winner"] == primary_tag) / max(1, len(s1))

    return {
        "primary": primary_tag,
        "opponent": opponent_tag,
        "n_valid": len(valid),
        "primary_wins": p_wins,
        "opponent_wins": o_wins,
        "primary_win_rate": round(p_wins / max(1, len(valid)), 4),
        "mean_score_primary_15": round(sum(r["score_primary"] for r in valid) / max(1, len(valid)), 2),
        "mean_score_opponent_15": round(sum(r["score_opponent"] for r in valid) / max(1, len(valid)), 2),
        "swap_false_win_rate": round(wr0, 4),
        "swap_true_win_rate": round(wr1, 4),
        "position_delta_pp": round(abs(wr0 - wr1) * 100.0, 2),
    }


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--primary", default="M4_sft_dpo_15b")
    parser.add_argument(
        "--opponents",
        nargs="+",
        default=["M0_base_15b", "M1_sft_15b", "M2_synth_dpo_15b", "B1_ollama_7b"],
    )
    parser.add_argument("--budget-usd", default="4.00")
    parser.add_argument("--workers", type=int, default=4)
    args = parser.parse_args()

    _, profiles = load_model_registry()
    judge_profile = profiles["gemini_flash_lite"]
    ledger = BudgetLedger(LEDGER_PATH, Decimal(args.budget_usd))
    heldout = json.loads((DATA_DIR / "heldout_50.json").read_text(encoding="utf-8"))

    summary: dict[str, Any] = {"primary": args.primary, "matchups": {}, "total_api_usd_after": None}
    for opp in args.opponents:
        res = judge_head_to_head(args.primary, opp, heldout, judge_profile, ledger, workers=args.workers)
        summary["matchups"][opp] = res
        print(f"[blind_judge] {args.primary} vs {opp}: {json.dumps(res)}", flush=True)

    summary["total_api_usd_after"] = float(ledger.spent())
    (RESULTS_DIR / "blind_judge_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print("[blind_judge] Total cumulative API spend:", f"${ledger.spent()}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
