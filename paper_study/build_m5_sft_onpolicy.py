"""Build True pi_SFT-On-Policy + Real-Compiler Execution-Verified Preference Dataset for M5 (and D5).

Fixes Weakness #4 (why M4's stale M0-negative Stage-2 DPO only gained +0.0181 over M1):
  1. Samples K=4 stochastic rollouts directly from the Stage-1 SFT policy pi_SFT (M1 or D1)
     on train_200.json at $0 marginal API cost using fast batched native-fp16 inference.
  2. Verifies EVERY rollout with BOTH:
       - Deterministic RLVR (`score_rlvr_en`)
       - Real 5-language native compiler/parser verification (`verify_review_code_blocks`:
         Python ast/compile, Node v24 TS stripTypeScriptTypes, javac, gofmt -e, rustc --edition 2021)
       - Edge-budget completion fit (`not truncated` & fits cleanly inside <= 620 tokens)
  3. Constructs strictly pi_SFT-on-policy preference pairs (chosen, rejected):
       - rejected: ALWAYS the worst-scoring rollout sampled directly from pi_SFT (zero stale M0 negatives!).
       - chosen:   Pure pi_SFT self-play winner when pi_SFT produces a verified complete, compiling,
                   concise rollout (high_recall=1.0, fact_recall=1.0, loc=1.0, stack_consistent,
                   compile_rate=1.0, not truncated, tokens<=620); otherwise the highest-reward
                   verified candidate among {pi_SFT best rollout, existing ds_sft_200 Teacher}.
     Uses ZERO new cloud Teacher completions so Stage-2 M5 is 100% controlled against M1 and M4.
"""

from __future__ import annotations

import argparse
import gc
import json
import sys
import time
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from paper_study.exec_verifier import verify_review_code_blocks
from paper_study.rlvr_en import TEACHER_SYSTEM_PROMPT_EN, score_rlvr_en

DATA_DIR = Path(__file__).resolve().parent / "data"
MODELS_DIR = Path(__file__).resolve().parent / "models"


def compute_exec_rlvr_reward(
    text: str,
    scenario: dict[str, Any],
    output_tokens: int,
    *,
    edge_cap: int = 580,
    max_cap: int = 720,
) -> dict[str, Any]:
    """Composite verifiable reward combining RLVR + real compiler validity + edge-budget completion."""
    rlvr = score_rlvr_en(text, scenario)
    comp = verify_review_code_blocks(text, str(scenario.get("stack", "fastapi")))
    compile_rate = comp.code_validity_rate if comp.checked_blocks > 0 else 0.0

    # Budget-fit term strongly rewards complete, non-truncated reviews fitting inside the 640-token edge cap
    if rlvr.truncated or comp.has_unclosed_fence:
        budget_fit = 0.0
    elif output_tokens <= edge_cap:
        budget_fit = 1.0
    elif output_tokens <= 635:
        budget_fit = round(0.75 + 0.25 * (635 - output_tokens) / max(1, 635 - edge_cap), 4)
    elif output_tokens <= max_cap:
        budget_fit = round(max(0.20, 0.65 - 0.45 * (output_tokens - 635) / max(1, max_cap - 635)), 4)
    else:
        budget_fit = 0.15

    composite = round(
        max(0.0, min(1.0, 0.60 * rlvr.total_score + 0.20 * compile_rate + 0.20 * budget_fit)),
        4,
    )
    return {
        "composite": composite,
        "rlvr_score": rlvr.total_score,
        "high_fact_recall": rlvr.high_fact_recall,
        "fact_recall": rlvr.fact_recall,
        "location_grounding": rlvr.location_grounding,
        "stack_consistent": rlvr.stack_consistent,
        "cross_stack_hallucination": rlvr.cross_stack_hallucination,
        "truncated": rlvr.truncated,
        "compile_rate": compile_rate,
        "checked_blocks": comp.checked_blocks,
        "valid_blocks": comp.valid_blocks,
        "compile_errors": comp.errors,
        "budget_fit": budget_fit,
        "output_tokens": output_tokens,
    }


def _format_chat(tokenizer: Any, user_prompt: str) -> str:
    messages = [
        {"role": "system", "content": TEACHER_SYSTEM_PROMPT_EN},
        {"role": "user", "content": user_prompt},
    ]
    try:
        return tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
    except Exception:
        # Fallback for models whose template merges system into first user turn
        merged = [{"role": "user", "content": f"{TEACHER_SYSTEM_PROMPT_EN}\n\n{user_prompt}"}]
        return tokenizer.apply_chat_template(merged, tokenize=False, add_generation_prompt=True)


def build_onpolicy_exec_dataset(
    *,
    base_model: str,
    sft_adapter_dir: Path,
    out_rollouts_jsonl: Path,
    out_dpo_jsonl: Path,
    out_meta_json: Path,
    k_rollouts: int = 4,
    batch_prompts: int = 2,
    max_new_tokens: int = 768,
    temperature: float = 0.85,
    top_p: float = 0.95,
    seed: int = 42,
    limit: int = 0,
) -> dict[str, Any]:
    import torch
    from peft import PeftModel
    from transformers import AutoModelForCausalLM, AutoTokenizer

    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)

    train_scenarios = json.loads((DATA_DIR / "train_200.json").read_text(encoding="utf-8"))
    if limit > 0:
        train_scenarios = train_scenarios[:limit]

    # Load existing Stage-1 Teacher completions (zero new API calls!)
    teacher_rows = [
        json.loads(line)
        for line in (DATA_DIR / "ds_sft_200.jsonl").read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    teacher_by_prompt = {r["prompt"]: r["completion"] for r in teacher_rows}

    # Resume support for rollout cache
    existing_rollouts: dict[str, dict[str, Any]] = {}
    if out_rollouts_jsonl.exists():
        for line in out_rollouts_jsonl.read_text(encoding="utf-8").splitlines():
            if line.strip():
                obj = json.loads(line)
                existing_rollouts[str(obj["scenario_id"])] = obj

    todo = [s for s in train_scenarios if s["scenario_id"] not in existing_rollouts]
    print(
        f"[build_m5] base={base_model} sft={sft_adapter_dir.name} total={len(train_scenarios)} "
        f"cached={len(existing_rollouts)} todo={len(todo)} K={k_rollouts}",
        flush=True,
    )

    tokenizer = AutoTokenizer.from_pretrained(base_model)
    tokenizer.padding_side = "left"
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    t0_all = time.perf_counter()
    peak_mb = 0.0

    if todo:
        base = AutoModelForCausalLM.from_pretrained(
            base_model,
            dtype=torch.float16,
            device_map="cuda:0",
        )
        merged = PeftModel.from_pretrained(base, str(sft_adapter_dir)).merge_and_unload()
        merged.eval()
        torch.cuda.reset_peak_memory_stats()

        out_rollouts_jsonl.parent.mkdir(parents=True, exist_ok=True)
        with out_rollouts_jsonl.open("a", encoding="utf-8") as fout:
            for start in range(0, len(todo), batch_prompts):
                batch = todo[start : start + batch_prompts]
                texts = [_format_chat(tokenizer, s["prompt"]) for s in batch]
                enc = tokenizer(
                    texts,
                    return_tensors="pt",
                    padding=True,
                    truncation=True,
                    max_length=1024,
                ).to(merged.device)
                input_len = int(enc["input_ids"].shape[1])

                t0 = time.perf_counter()
                with torch.inference_mode():
                    out_ids = merged.generate(
                        **enc,
                        max_new_tokens=max_new_tokens,
                        do_sample=True,
                        temperature=temperature,
                        top_p=top_p,
                        num_return_sequences=k_rollouts,
                        pad_token_id=tokenizer.pad_token_id,
                        eos_token_id=tokenizer.eos_token_id,
                    )
                dt = time.perf_counter() - t0

                for bi, sc in enumerate(batch):
                    cands: list[dict[str, Any]] = []
                    for ki in range(k_rollouts):
                        row_idx = bi * k_rollouts + ki
                        gen_slice = out_ids[row_idx, input_len:]
                        # Stop counting at first eos if padded after eos
                        tok_list = gen_slice.tolist()
                        if tokenizer.eos_token_id in tok_list:
                            n_tok = tok_list.index(tokenizer.eos_token_id) + 1
                        else:
                            n_tok = int((gen_slice != tokenizer.pad_token_id).sum().item())
                        resp = tokenizer.decode(gen_slice[:n_tok], skip_special_tokens=True).strip()
                        metrics = compute_exec_rlvr_reward(resp, sc, n_tok)
                        cands.append({"k": ki, "response": resp, "metrics": metrics})

                    rec = {
                        "scenario_id": sc["scenario_id"],
                        "stack": sc["stack"],
                        "rollouts": cands,
                    }
                    fout.write(json.dumps(rec, ensure_ascii=False) + "\n")
                    existing_rollouts[sc["scenario_id"]] = rec
                fout.flush()

                done_n = len(existing_rollouts)
                peak_mb = max(peak_mb, torch.cuda.max_memory_allocated() / (1024 * 1024))
                print(
                    f"[build_m5] {done_n}/{len(train_scenarios)} | batch_gen={dt:.1f}s | peak_vram={peak_mb:.0f}MiB",
                    flush=True,
                )

        del merged, base
        gc.collect()
        torch.cuda.empty_cache()

    # Construct Execution-Verified pi_SFT-On-Policy preference pairs
    dpo_rows: list[dict[str, Any]] = []
    n_selfplay_chosen = 0
    n_teacher_chosen = 0
    n_rejected_truncated = 0
    n_rejected_compile_fail = 0
    n_rejected_cross_stack = 0
    chosen_scores: list[float] = []
    rejected_scores: list[float] = []
    chosen_lens: list[int] = []
    rejected_lens: list[int] = []
    chosen_compiles: list[float] = []
    rejected_compiles: list[float] = []

    for sc in train_scenarios:
        sid = sc["scenario_id"]
        cands = existing_rollouts[sid]["rollouts"]
        # Sort rollouts by composite reward ascending; break ties favoring shorter for chosen and longer/worse for rejected
        sorted_cands = sorted(
            cands,
            key=lambda c: (c["metrics"]["composite"], c["metrics"]["rlvr_score"], c["metrics"]["compile_rate"], -c["metrics"]["output_tokens"]),
        )
        worst = sorted_cands[0]
        best_sft = sorted_cands[-1]
        bm = best_sft["metrics"]
        wm = worst["metrics"]

        t_text = teacher_by_prompt[sc["prompt"]]
        t_toks = len(tokenizer.encode(t_text, add_special_tokens=False))
        tm = compute_exec_rlvr_reward(t_text, sc, t_toks)

        # Pure on-policy self-play winner when pi_SFT already produces a complete, compiling, concise review
        is_perfect_selfplay = (
            bm["high_fact_recall"] >= 1.0
            and bm["fact_recall"] >= 1.0
            and bm["location_grounding"] >= 1.0
            and bm["stack_consistent"]
            and bm["compile_rate"] >= 1.0
            and not bm["truncated"]
            and bm["output_tokens"] <= 640
            and (bm["composite"] - wm["composite"]) >= 0.05
        )
        # Or when pi_SFT's best rollout strictly beats Teacher on our budget-aware execution reward AND has perfect HIGH recall + compile
        sft_beats_teacher = (
            bm["high_fact_recall"] >= 1.0
            and bm["compile_rate"] >= 1.0
            and not bm["truncated"]
            and bm["composite"] >= tm["composite"]
            and (bm["composite"] - wm["composite"]) >= 0.05
        )

        if is_perfect_selfplay or sft_beats_teacher:
            chosen_text = best_sft["response"]
            chosen_m = bm
            chosen_src = "pi_sft_selfplay"
            n_selfplay_chosen += 1
        else:
            chosen_text = t_text
            chosen_m = tm
            chosen_src = "teacher_verified"
            n_teacher_chosen += 1

        if wm["truncated"]:
            n_rejected_truncated += 1
        if wm["compile_rate"] < 1.0:
            n_rejected_compile_fail += 1
        if wm["cross_stack_hallucination"]:
            n_rejected_cross_stack += 1

        chosen_scores.append(chosen_m["composite"])
        rejected_scores.append(wm["composite"])
        chosen_lens.append(chosen_m["output_tokens"])
        rejected_lens.append(wm["output_tokens"])
        chosen_compiles.append(chosen_m["compile_rate"])
        rejected_compiles.append(wm["compile_rate"])

        dpo_rows.append(
            {
                "prompt": sc["prompt"],
                "chosen": chosen_text,
                "rejected": worst["response"],
                "metadata": {
                    "scenario_id": sid,
                    "stack": sc["stack"],
                    "chosen_source": chosen_src,
                    "chosen_composite": chosen_m["composite"],
                    "rejected_composite": wm["composite"],
                    "margin": round(chosen_m["composite"] - wm["composite"], 4),
                    "chosen_rlvr": chosen_m["rlvr_score"],
                    "rejected_rlvr": wm["rlvr_score"],
                    "chosen_compile": chosen_m["compile_rate"],
                    "rejected_compile": wm["compile_rate"],
                    "chosen_tokens": chosen_m["output_tokens"],
                    "rejected_tokens": wm["output_tokens"],
                },
            }
        )

    out_dpo_jsonl.parent.mkdir(parents=True, exist_ok=True)
    with out_dpo_jsonl.open("w", encoding="utf-8") as f:
        for r in dpo_rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")

    n = max(1, len(dpo_rows))
    meta = {
        "base_model": base_model,
        "sft_adapter": sft_adapter_dir.name,
        "n_pairs": len(dpo_rows),
        "k_rollouts": k_rollouts,
        "max_new_tokens": max_new_tokens,
        "temperature": temperature,
        "seed": seed,
        "n_selfplay_chosen": n_selfplay_chosen,
        "n_teacher_chosen": n_teacher_chosen,
        "selfplay_chosen_rate": round(n_selfplay_chosen / n, 4),
        "rejected_truncated_rate": round(n_rejected_truncated / n, 4),
        "rejected_compile_fail_rate": round(n_rejected_compile_fail / n, 4),
        "rejected_cross_stack_rate": round(n_rejected_cross_stack / n, 4),
        "mean_chosen_composite": round(sum(chosen_scores) / n, 4),
        "mean_rejected_composite": round(sum(rejected_scores) / n, 4),
        "mean_margin": round(sum(c - r for c, r in zip(chosen_scores, rejected_scores)) / n, 4),
        "mean_chosen_compile": round(sum(chosen_compiles) / n, 4),
        "mean_rejected_compile": round(sum(rejected_compiles) / n, 4),
        "mean_chosen_tokens": round(sum(chosen_lens) / n, 1),
        "mean_rejected_tokens": round(sum(rejected_lens) / n, 1),
        "wall_time_s": round(time.perf_counter() - t0_all, 2),
        "peak_vram_mib": round(peak_mb, 1),
    }
    out_meta_json.write_text(json.dumps(meta, indent=2), encoding="utf-8")
    print("[build_m5] SUMMARY:", json.dumps(meta, indent=2), flush=True)
    return meta


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--base-model", default="Qwen/Qwen2.5-Coder-1.5B-Instruct")
    parser.add_argument("--sft-adapter", default="M1_sft_15b")
    parser.add_argument("--tag", default="m5_qwen_s42")
    parser.add_argument("--k-rollouts", type=int, default=4)
    parser.add_argument("--batch-prompts", type=int, default=2)
    parser.add_argument("--max-new-tokens", type=int, default=768)
    parser.add_argument("--temperature", type=float, default=0.85)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--limit", type=int, default=0)
    args = parser.parse_args()

    build_onpolicy_exec_dataset(
        base_model=args.base_model,
        sft_adapter_dir=MODELS_DIR / args.sft_adapter,
        out_rollouts_jsonl=DATA_DIR / f"rollouts_{args.tag}.jsonl",
        out_dpo_jsonl=DATA_DIR / f"ds_{args.tag}_dpo_200.jsonl",
        out_meta_json=DATA_DIR / f"ds_{args.tag}_meta.json",
        k_rollouts=args.k_rollouts,
        batch_prompts=args.batch_prompts,
        max_new_tokens=args.max_new_tokens,
        temperature=args.temperature,
        seed=args.seed,
        limit=args.limit,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
