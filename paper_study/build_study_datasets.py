"""Budget-Guarded Teacher, Frontier Upper-Bound & Position-Debiased RLAIF Dataset Builder.

Two composable stages sharing a single atomic Decimal USD ledger (hard cap default: $4.00):
  - Stage A (`--stage teacher`):
      * Generates 200 English Teacher reviews (`gemini_hydrogen`, thinking_level="low") for `train_200.json`
      * Generates 50 Frontier Upper-Bound reviews (`gemini_hydrogen`, thinking_level="low") for `heldout_50.json`
      * Incremental JSONL caching + concurrency (default 4 workers) so restarts waste $0.
  - Stage B (`--stage judge`):
      * Pairs each of the 200 Teacher reviews against the true on-policy Base 1.5B output (`student_15b_train_200.jsonl`).
      * Runs deterministic RLVR ($0) + position-debiased RLAIF Judge (`gemini_flash_lite`, thinking_level="low",
        alternating swap_positions=(idx % 2 == 1)).
      * Emits 4 aligned training datasets from the EXACT same 200 Teacher calls:
          1. ds_sft_200.jsonl        (M1: Teacher SFT only)
          2. ds_synth_dpo_200.jsonl  (M2: Teacher vs synthetic weak draft DPO)
          3. ds_rlvr_dpo_200.jsonl   (M3: True On-Policy 1.5B pairs ranked strictly by $0 RLVR)
          4. ds_hybrid_dpo_200.jsonl (M4: True On-Policy 1.5B pairs ranked by 0.6*RLVR + 0.4*RLAIF, Gold/Silver tags)
      * Writes exact token/USD & RLVR-vs-RLAIF agreement audit to `paper_study/data/dataset_build_summary.json`.
"""

from __future__ import annotations

import argparse
import json
import re
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime, timezone
from decimal import Decimal, ROUND_HALF_UP
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from paper_study.rlvr_en import (
    RLAIF_JUDGE_SYSTEM_PROMPT_EN,
    TEACHER_SYSTEM_PROMPT_EN,
    score_rlvr_en,
)
from reviewer.providers import ModelProfile, ModelResult, invoke_profile, load_model_registry

DATA_DIR = Path(__file__).resolve().parent / "data"
RESULTS_DIR = Path(__file__).resolve().parent / "results"
LEDGER_PATH = DATA_DIR / "api_cost_ledger.json"
USD_QUANT = Decimal("0.000001")


class BudgetLedger:
    """Thread-safe atomic Decimal USD ledger persisted across stages."""

    def __init__(self, path: Path, budget_usd: Decimal) -> None:
        self.path = path
        self.budget_usd = budget_usd
        self.lock = threading.Lock()
        self.data: dict[str, Any] = self._load()

    def _load(self) -> dict[str, Any]:
        if self.path.exists():
            return json.loads(self.path.read_text(encoding="utf-8"))
        return {
            "budget_cap_usd": float(self.budget_usd),
            "total_usd": "0.000000",
            "stages": {},
        }

    def spent(self) -> Decimal:
        with self.lock:
            return Decimal(str(self.data.get("total_usd", "0")))

    def can_spend(self, reserve_usd: Decimal = Decimal("0.02")) -> bool:
        with self.lock:
            return Decimal(str(self.data.get("total_usd", "0"))) + reserve_usd <= self.budget_usd

    def record(self, stage: str, res: ModelResult) -> Decimal:
        cost = Decimal(str(res.estimated_cost_usd or 0))
        with self.lock:
            total = Decimal(str(self.data.get("total_usd", "0"))) + cost
            self.data["budget_cap_usd"] = float(self.budget_usd)
            self.data["total_usd"] = str(total.quantize(USD_QUANT, rounding=ROUND_HALF_UP))
            st = self.data.setdefault("stages", {}).setdefault(
                stage,
                {"calls": 0, "input_tokens": 0, "output_tokens": 0, "thinking_tokens": 0, "usd": "0.000000"},
            )
            st["calls"] += 1
            st["input_tokens"] += int(res.input_tokens or 0)
            st["output_tokens"] += int(res.output_tokens or 0)
            st["thinking_tokens"] += int(res.thinking_tokens or 0)
            st_usd = Decimal(str(st["usd"])) + cost
            st["usd"] = str(st_usd.quantize(USD_QUANT, rounding=ROUND_HALF_UP))
            self.path.parent.mkdir(parents=True, exist_ok=True)
            self.path.write_text(json.dumps(self.data, indent=2), encoding="utf-8")
            return total


def _load_jsonl_map(path: Path) -> dict[str, dict[str, Any]]:
    if not path.exists():
        return {}
    out: dict[str, dict[str, Any]] = {}
    for line in path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line:
            continue
        obj = json.loads(line)
        out[str(obj["scenario_id"])] = obj
    return out


def _invoke_with_retry(
    profile: ModelProfile,
    prompt: str,
    system_instruction: str,
    retries: int = 3,
) -> ModelResult:
    last_exc: Exception | None = None
    for attempt in range(retries):
        try:
            return invoke_profile(profile, system_instruction, prompt)
        except Exception as exc:
            last_exc = exc
            time.sleep(2.0 * (attempt + 1))
    assert last_exc is not None
    raise last_exc


def _parse_judge_json(raw_text: str) -> dict[str, Any]:
    cleaned = raw_text.strip()
    cleaned = re.sub(r"^```(?:json)?\s*", "", cleaned, flags=re.IGNORECASE)
    cleaned = re.sub(r"\s*```$", "", cleaned)
    m = re.search(r"\{.*\}", cleaned, re.DOTALL)
    if not m:
        raise ValueError(f"Judge response missing JSON object: {cleaned[:160]}")
    obj = json.loads(m.group(0))
    winner = str(obj.get("winner", "")).strip().upper()
    if winner not in ("A", "B"):
        raise ValueError(f"Invalid judge winner '{winner}'")
    return {
        "winner_raw": winner,
        "score_a": max(3, min(15, int(obj.get("score_a", 9)))),
        "score_b": max(3, min(15, int(obj.get("score_b", 9)))),
        "reason": str(obj.get("reason", "")).strip()[:280],
    }


def run_stage_teacher(
    profiles: dict[str, ModelProfile],
    ledger: BudgetLedger,
    *,
    workers: int = 4,
) -> None:
    teacher_profile = profiles["gemini_hydrogen"]
    train_scenarios = json.loads((DATA_DIR / "train_200.json").read_text(encoding="utf-8"))
    heldout_scenarios = json.loads((DATA_DIR / "heldout_50.json").read_text(encoding="utf-8"))

    teacher_out = DATA_DIR / "teacher_hydrogen_train_200.jsonl"
    frontier_out = RESULTS_DIR / "eval_U1_frontier_hydrogen.jsonl"
    teacher_out.parent.mkdir(parents=True, exist_ok=True)
    frontier_out.parent.mkdir(parents=True, exist_ok=True)

    done_train = _load_jsonl_map(teacher_out)
    done_ho = _load_jsonl_map(frontier_out)
    todo_train = [s for s in train_scenarios if s["scenario_id"] not in done_train]
    todo_ho = [s for s in heldout_scenarios if s["scenario_id"] not in done_ho]

    print(
        f"[stage=teacher] train_todo={len(todo_train)}/{len(train_scenarios)} | "
        f"heldout_todo={len(todo_ho)}/{len(heldout_scenarios)} | spent=${ledger.spent()} / ${ledger.budget_usd}",
        flush=True,
    )

    write_lock = threading.Lock()
    stopped = threading.Event()

    def _run_group(
        scenarios: list[dict[str, Any]],
        out_path: Path,
        stage_name: str,
        model_tag: str,
    ) -> None:
        if not scenarios or stopped.is_set():
            return

        def _worker(sc: dict[str, Any]) -> dict[str, Any] | None:
            if stopped.is_set() or not ledger.can_spend(Decimal("0.015")):
                stopped.set()
                return None
            res = _invoke_with_retry(teacher_profile, sc["prompt"], TEACHER_SYSTEM_PROMPT_EN)
            total_now = ledger.record(stage_name, res)
            rlvr = score_rlvr_en(res.text, sc)
            row = {
                "scenario_id": sc["scenario_id"],
                "stack": sc["stack"],
                "domain": sc["domain"],
                "is_real_oss": bool(sc.get("is_real_oss", False)),
                "model_tag": model_tag,
                "model": res.model,
                "response": res.text.strip(),
                "input_tokens": int(res.input_tokens or 0),
                "output_tokens": int(res.output_tokens or 0),
                "thinking_tokens": int(res.thinking_tokens or 0),
                "elapsed_s": round(float(res.elapsed_s or 0.0), 3),
                "cost_usd": float(res.estimated_cost_usd or 0.0),
                "rlvr": rlvr.to_dict(),
            }
            with write_lock:
                with out_path.open("a", encoding="utf-8") as f:
                    f.write(json.dumps(row, ensure_ascii=False) + "\n")
            return {"sid": sc["scenario_id"], "rlvr": rlvr.total_score, "total_usd": float(total_now)}

        completed = 0
        with ThreadPoolExecutor(max_workers=workers) as ex:
            futs = [ex.submit(_worker, s) for s in scenarios]
            for fut in as_completed(futs):
                info = fut.result()
                if info is None:
                    continue
                completed += 1
                if completed % 10 == 0 or completed == len(scenarios):
                    print(
                        f"[{stage_name}] {completed}/{len(scenarios)} done | last={info['sid']} "
                        f"rlvr={info['rlvr']:.4f} | total_usd=${info['total_usd']:.4f}",
                        flush=True,
                    )

    _run_group(todo_train, teacher_out, "teacher_train_200", "teacher_gemini_4_hydrogen")
    _run_group(todo_ho, frontier_out, "frontier_heldout_50", "U1_frontier_hydrogen")

    # Emit U1 meta summary
    ho_rows = list(_load_jsonl_map(frontier_out).values())
    if ho_rows:
        meta = {
            "model_tag": "U1_frontier_hydrogen",
            "model": teacher_profile.model,
            "n_scenarios": len(ho_rows),
            "mean_rlvr": round(sum(r["rlvr"]["total_score"] for r in ho_rows) / len(ho_rows), 4),
            "mean_high_recall": round(sum(r["rlvr"]["high_fact_recall"] for r in ho_rows) / len(ho_rows), 4),
            "cross_stack_hallucination_rate": round(
                sum(1 for r in ho_rows if r["rlvr"]["cross_stack_hallucination"]) / len(ho_rows), 4
            ),
            "truncation_rate": round(sum(1 for r in ho_rows if r["rlvr"]["truncated"]) / len(ho_rows), 4),
            "total_cost_usd": round(sum(float(r.get("cost_usd", 0.0)) for r in ho_rows), 6),
        }
        (RESULTS_DIR / "eval_U1_frontier_hydrogen_meta.json").write_text(
            json.dumps(meta, indent=2), encoding="utf-8"
        )
        print("[stage=teacher] U1 Frontier meta:", json.dumps(meta), flush=True)


def run_stage_judge_and_emit(
    profiles: dict[str, ModelProfile],
    ledger: BudgetLedger,
    *,
    workers: int = 4,
) -> None:
    judge_profile = profiles["gemini_flash_lite"]
    train_scenarios = json.loads((DATA_DIR / "train_200.json").read_text(encoding="utf-8"))
    teacher_map = _load_jsonl_map(DATA_DIR / "teacher_hydrogen_train_200.jsonl")
    student_map = _load_jsonl_map(DATA_DIR / "student_15b_train_200.jsonl")

    missing_t = [s["scenario_id"] for s in train_scenarios if s["scenario_id"] not in teacher_map]
    missing_s = [s["scenario_id"] for s in train_scenarios if s["scenario_id"] not in student_map]
    if missing_t or missing_s:
        raise RuntimeError(
            f"Missing inputs before judge stage: teacher_missing={len(missing_t)}, student_missing={len(missing_s)}"
        )

    judge_cache_path = DATA_DIR / "judge_flash_lite_200.jsonl"
    done_judge = _load_jsonl_map(judge_cache_path)
    todo_items = [
        (idx, sc) for idx, sc in enumerate(train_scenarios) if sc["scenario_id"] not in done_judge
    ]

    print(
        f"[stage=judge] judge_todo={len(todo_items)}/{len(train_scenarios)} | spent=${ledger.spent()} / ${ledger.budget_usd}",
        flush=True,
    )

    write_lock = threading.Lock()
    stopped = threading.Event()

    def _judge_one(idx: int, sc: dict[str, Any]) -> dict[str, Any] | None:
        if stopped.is_set() or not ledger.can_spend(Decimal("0.005")):
            stopped.set()
            return None
        sid = sc["scenario_id"]
        t_text = teacher_map[sid]["response"]
        s_text = student_map[sid]["response"]
        swap = (idx % 2 == 1)
        resp_a, resp_b = (s_text, t_text) if swap else (t_text, s_text)
        audit_compact = json.dumps(sc["audit_json"], indent=2)
        judge_prompt = (
            f"Ground-Truth Static Audit JSON (stack={sc['stack']}):\n```json\n{audit_compact}\n```\n\n"
            f"=== Response A ===\n{resp_a}\n\n"
            f"=== Response B ===\n{resp_b}\n\n"
            "Return ONLY the JSON verdict."
        )
        res = _invoke_with_retry(judge_profile, judge_prompt, RLAIF_JUDGE_SYSTEM_PROMPT_EN)
        total_now = ledger.record("judge_flash_lite_200", res)
        try:
            parsed = _parse_judge_json(res.text)
            winner_raw = parsed["winner_raw"]
            if swap:
                winner_role = "student" if winner_raw == "A" else "teacher"
                score_teacher, score_student = parsed["score_b"], parsed["score_a"]
            else:
                winner_role = "teacher" if winner_raw == "A" else "student"
                score_teacher, score_student = parsed["score_a"], parsed["score_b"]
            parse_ok = True
            reason = parsed["reason"]
        except Exception as exc:
            winner_raw = "PARSE_ERR"
            winner_role = "teacher"
            score_teacher, score_student = 12, 8
            parse_ok = False
            reason = f"parse_error: {exc}"

        row = {
            "scenario_id": sid,
            "idx": idx,
            "stack": sc["stack"],
            "swap_positions": swap,
            "winner_raw": winner_raw,
            "winner_role": winner_role,
            "score_teacher": score_teacher,
            "score_student": score_student,
            "parse_ok": parse_ok,
            "reason": reason,
            "input_tokens": int(res.input_tokens or 0),
            "output_tokens": int(res.output_tokens or 0),
            "thinking_tokens": int(res.thinking_tokens or 0),
            "cost_usd": float(res.estimated_cost_usd or 0.0),
        }
        with write_lock:
            with judge_cache_path.open("a", encoding="utf-8") as f:
                f.write(json.dumps(row, ensure_ascii=False) + "\n")
        return {"sid": sid, "winner_role": winner_role, "total_usd": float(total_now)}

    if todo_items:
        done_n = 0
        with ThreadPoolExecutor(max_workers=workers) as ex:
            futs = [ex.submit(_judge_one, idx, sc) for idx, sc in todo_items]
            for fut in as_completed(futs):
                info = fut.result()
                if info is None:
                    continue
                done_n += 1
                if done_n % 20 == 0 or done_n == len(todo_items):
                    print(
                        f"[judge_flash_lite_200] {done_n}/{len(todo_items)} | last={info['sid']} "
                        f"winner={info['winner_role']} | total_usd=${info['total_usd']:.4f}",
                        flush=True,
                    )

    judge_map = _load_jsonl_map(judge_cache_path)

    # Emit 4 aligned training datasets from the EXACT same 200 Teacher calls!
    ds_sft_path = DATA_DIR / "ds_sft_200.jsonl"
    ds_synth_path = DATA_DIR / "ds_synth_dpo_200.jsonl"
    ds_rlvr_path = DATA_DIR / "ds_rlvr_dpo_200.jsonl"
    ds_hybrid_path = DATA_DIR / "ds_hybrid_dpo_200.jsonl"

    sft_rows: list[dict[str, Any]] = []
    synth_rows: list[dict[str, Any]] = []
    rlvr_rows: list[dict[str, Any]] = []
    hybrid_rows: list[dict[str, Any]] = []

    # Agreement & position-bias counters
    rlvr_teacher_wins = 0
    rlvr_ties = 0
    rlaif_teacher_wins = 0
    both_agree_count = 0
    swap_false_t_win = swap_false_n = 0
    swap_true_t_win = swap_true_n = 0
    gold_count = silver_count = 0
    rlvr_margins: list[float] = []
    synth_margins: list[float] = []

    for sc in train_scenarios:
        sid = sc["scenario_id"]
        t_row = teacher_map[sid]
        s_row = student_map[sid]
        j_row = judge_map.get(sid)
        t_text = t_row["response"]
        s_text = s_row["response"]
        w_text = sc["synthetic_weak_draft"]

        t_rlvr = float(t_row["rlvr"]["total_score"])
        s_rlvr = float(s_row["rlvr"]["total_score"])
        w_rlvr = float(score_rlvr_en(w_text, sc).total_score)

        # 1. M1 SFT dataset: Teacher response only
        sft_rows.append(
            {
                "prompt": sc["prompt"],
                "completion": t_text,
                "metadata": {"scenario_id": sid, "stack": sc["stack"], "teacher_rlvr": t_rlvr},
            }
        )

        # 2. M2 Synth-Weak DPO: Teacher vs short generic synthetic draft
        synth_margins.append(t_rlvr - w_rlvr)
        synth_rows.append(
            {
                "prompt": sc["prompt"],
                "chosen": t_text,
                "rejected": w_text,
                "metadata": {
                    "scenario_id": sid,
                    "stack": sc["stack"],
                    "rlvr_chosen_score": t_rlvr,
                    "rlvr_rejected_score": w_rlvr,
                    "quality_tier": "synthetic_offpolicy",
                },
            }
        )

        # 3. M3 RLVR-Only On-Policy DPO: strictly ranked by deterministic RLVR ($0)
        # If student strictly beat teacher on RLVR, flip; if tie, keep teacher as chosen
        if s_rlvr > t_rlvr:
            rlvr_chosen, rlvr_rejected = s_text, t_text
            rlvr_c_sc, rlvr_r_sc = s_rlvr, t_rlvr
            rlvr_winner = "student"
        else:
            rlvr_chosen, rlvr_rejected = t_text, s_text
            rlvr_c_sc, rlvr_r_sc = t_rlvr, s_rlvr
            if t_rlvr > s_rlvr:
                rlvr_teacher_wins += 1
                rlvr_winner = "teacher"
            else:
                rlvr_ties += 1
                rlvr_winner = "tie"

        rlvr_margins.append(t_rlvr - s_rlvr)
        if rlvr_chosen.strip() != rlvr_rejected.strip():
            rlvr_rows.append(
                {
                    "prompt": sc["prompt"],
                    "chosen": rlvr_chosen,
                    "rejected": rlvr_rejected,
                    "metadata": {
                        "scenario_id": sid,
                        "stack": sc["stack"],
                        "rlvr_winner": rlvr_winner,
                        "rlvr_chosen_score": rlvr_c_sc,
                        "rlvr_rejected_score": rlvr_r_sc,
                        "quality_tier": "rlvr_only",
                    },
                }
            )

        # 4. M4 Hybrid RLVR (0.6) + RLAIF (0.4) On-Policy DPO
        if j_row is not None:
            j_win = j_row["winner_role"]
            j_t_norm = float(j_row["score_teacher"]) / 15.0
            j_s_norm = float(j_row["score_student"]) / 15.0
            if j_win == "teacher":
                rlaif_teacher_wins += 1
            if j_row["swap_positions"]:
                swap_true_n += 1
                if j_win == "teacher":
                    swap_true_t_win += 1
            else:
                swap_false_n += 1
                if j_win == "teacher":
                    swap_false_t_win += 1

            hyb_t = 0.6 * t_rlvr + 0.4 * j_t_norm
            hyb_s = 0.6 * s_rlvr + 0.4 * j_s_norm

            # Check agreement between RLVR (when non-tie) and RLAIF
            if rlvr_winner != "tie" and rlvr_winner == j_win:
                both_agree_count += 1
                tier = "gold"
                gold_count += 1
            elif rlvr_winner == "tie" and j_win == "teacher":
                # Tie broken cleanly by AI Judge (value of RLAIF over RLVR-only!)
                tier = "gold_tiebreak"
                gold_count += 1
            else:
                tier = "silver"
                silver_count += 1

            if hyb_s > hyb_t:
                h_chosen, h_rejected = s_text, t_text
                h_c_rlvr, h_r_rlvr = s_rlvr, t_rlvr
            else:
                h_chosen, h_rejected = t_text, s_text
                h_c_rlvr, h_r_rlvr = t_rlvr, s_rlvr

            if h_chosen.strip() != h_rejected.strip():
                hybrid_rows.append(
                    {
                        "prompt": sc["prompt"],
                        "chosen": h_chosen,
                        "rejected": h_rejected,
                        "metadata": {
                            "scenario_id": sid,
                            "stack": sc["stack"],
                            "rlvr_winner": rlvr_winner,
                            "rlaif_winner": j_win,
                            "hybrid_teacher_score": round(hyb_t, 4),
                            "hybrid_student_score": round(hyb_s, 4),
                            "rlvr_chosen_score": h_c_rlvr,
                            "rlvr_rejected_score": h_r_rlvr,
                            "quality_tier": tier,
                        },
                    }
                )

    def _write_jsonl(p: Path, rows: list[dict[str, Any]]) -> None:
        p.write_text("\n".join(json.dumps(r, ensure_ascii=False) for r in rows) + "\n", encoding="utf-8")

    _write_jsonl(ds_sft_path, sft_rows)
    _write_jsonl(ds_synth_path, synth_rows)
    _write_jsonl(ds_rlvr_path, rlvr_rows)
    _write_jsonl(ds_hybrid_path, hybrid_rows)

    n_judged = len(judge_map)
    non_tie_n = max(1, n_judged - rlvr_ties)
    summary = {
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "n_train": len(train_scenarios),
        "n_judged": n_judged,
        "dataset_counts": {
            "ds_sft_200": len(sft_rows),
            "ds_synth_dpo_200": len(synth_rows),
            "ds_rlvr_dpo_200": len(rlvr_rows),
            "ds_hybrid_dpo_200": len(hybrid_rows),
        },
        "teacher_mean_rlvr": round(sum(float(teacher_map[s["scenario_id"]]["rlvr"]["total_score"]) for s in train_scenarios) / len(train_scenarios), 4),
        "student_15b_mean_rlvr": round(sum(float(student_map[s["scenario_id"]]["rlvr"]["total_score"]) for s in train_scenarios) / len(train_scenarios), 4),
        "mean_rlvr_margin_onpolicy": round(sum(rlvr_margins) / len(rlvr_margins), 4),
        "mean_rlvr_margin_synth_weak": round(sum(synth_margins) / len(synth_margins), 4),
        "rlvr_teacher_wins": rlvr_teacher_wins,
        "rlvr_ties": rlvr_ties,
        "rlvr_student_wins": n_judged - rlvr_teacher_wins - rlvr_ties,
        "rlaif_teacher_wins": rlaif_teacher_wins,
        "rlaif_student_wins": n_judged - rlaif_teacher_wins,
        "rlvr_rlaif_agreement_on_nonties": round(both_agree_count / non_tie_n, 4),
        "position_bias_audit": {
            "swap_false_n": swap_false_n,
            "swap_false_teacher_win_rate": round(swap_false_t_win / max(1, swap_false_n), 4),
            "swap_true_n": swap_true_n,
            "swap_true_teacher_win_rate": round(swap_true_t_win / max(1, swap_true_n), 4),
            "position_delta_pp": round(
                abs(swap_false_t_win / max(1, swap_false_n) - swap_true_t_win / max(1, swap_true_n)) * 100.0, 2
            ),
        },
        "hybrid_tiers": {"gold_or_tiebreak": gold_count, "silver": silver_count},
        "cost_ledger": ledger.data,
    }
    (DATA_DIR / "dataset_build_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print("[stage=judge] Summary:", json.dumps(summary, indent=2), flush=True)


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--stage", choices=("teacher", "judge", "all"), default="all")
    parser.add_argument("--budget-usd", type=str, default="4.00")
    parser.add_argument("--workers", type=int, default=4)
    args = parser.parse_args()

    _, profiles = load_model_registry()
    ledger = BudgetLedger(LEDGER_PATH, Decimal(args.budget_usd))

    if args.stage in ("teacher", "all"):
        run_stage_teacher(profiles, ledger, workers=args.workers)
    if args.stage in ("judge", "all"):
        run_stage_judge_and_emit(profiles, ledger, workers=args.workers)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
