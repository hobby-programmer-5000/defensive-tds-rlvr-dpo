"""Build Dual-Execution On-Policy Self-Play Preference Dataset for v3.0 (`M6_rpo` / `D6_rpo`).

Zero extra cloud API cost ($0). Given a Stage-1 Multi-Task SFT adapter (`M6_sft_*` or `D6_sft`):
  1. Review Rollouts (200 train prompts x K=3 samples):
       - Scored by deterministic RLVR + 5-language native compilers (`exec_verifier.py`).
       - Extracts 100% pure pi_SFT self-play preference pairs (no Teacher fallback) where chosen
         dominates rejected on composite quality (RLVR + native compiler validity + non-truncation).
  2. Live Runnable Patch Rollouts (32 strictly disjoint training patch tasks x K=4 samples):
       - Executed LIVE via `pytest`, `node --test`, `javac`+`java`, `go test`, `rustc --test`.
       - Extracts preference pairs where `chosen` passes live unit tests (`exec_pass=True`) and
         `rejected` fails (`exec_pass=False` or `compile_pass=False`).
       - If a model fails all K rollouts on a training task (0/K pass), pairs the on-policy failed
         rollout against the Stage-1 verified stdlib reference patch (logged transparently in meta).

Saves combined preference dataset (`ds_v3_dual_<tag>.jsonl`) + metadata (`ds_v3_dual_<tag>_meta.json`)
with incremental rollout resume support so interrupted PowerShell runs never repeat work.
"""

from __future__ import annotations

import argparse
import gc
import json
import random
import sys
import time
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from paper_study.eval_v2_all import _run_exec_task_safe
from paper_study.exec_verifier import verify_review_code_blocks
from paper_study.executable_patch_bench import EXEC_PATCH_SYSTEM_PROMPT, extract_code_from_output, prewarm_toolchains
from paper_study.patch_train_bench import get_train_patch_tasks
from paper_study.rlvr_en import TEACHER_SYSTEM_PROMPT_EN, score_rlvr_en

DATA_DIR = Path(__file__).resolve().parent / "data"
MODELS_DIR = Path(__file__).resolve().parent / "models"


def _supports_system_role(tokenizer: Any) -> bool:
    try:
        out = tokenizer.apply_chat_template(
            [{"role": "system", "content": "SYS"}, {"role": "user", "content": "USR"}],
            tokenize=False,
            add_generation_prompt=True,
        )
        return "SYS" in out and "USR" in out
    except Exception:
        return False


def _format_prompt(tokenizer: Any, system_prompt: str, user_prompt: str, supports_sys: bool) -> str:
    if supports_sys:
        msgs = [{"role": "system", "content": system_prompt}, {"role": "user", "content": user_prompt}]
    else:
        msgs = [{"role": "user", "content": f"{system_prompt}\n\n{user_prompt}"}]
    return tokenizer.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)


def _review_utility(row: dict[str, Any]) -> float:
    return (
        0.55 * float(row["rlvr"])
        + 0.35 * float(row["compile_validity"])
        + (0.10 if not row["truncated"] else 0.0)
    )


def build_dual_selfplay(
    *,
    tag: str,
    base_model: str,
    sft_adapter: str,
    k_review: int = 3,
    k_patch: int = 4,
    batch_prompts: int = 4,
    max_new_tokens: int = 768,
    temperature: float = 0.7,
    seed: int = 42,
    qlora_4bit: bool = False,
) -> Path:
    import torch
    from peft import PeftModel
    from transformers import AutoModelForCausalLM, AutoTokenizer

    prewarm_toolchains()
    torch.manual_seed(seed)
    random.seed(seed)

    adapter_dir = MODELS_DIR / sft_adapter
    tokenizer = AutoTokenizer.from_pretrained(base_model)
    tokenizer.padding_side = "left"
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    supports_sys = _supports_system_role(tokenizer)

    dtype = torch.bfloat16 if (torch.cuda.is_available() and torch.cuda.get_device_capability(0)[0] >= 8 and torch.cuda.is_bf16_supported()) else torch.float16
    if qlora_4bit:
        from transformers import BitsAndBytesConfig

        qcfg = BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_quant_type="nf4",
            bnb_4bit_compute_dtype=dtype,
            bnb_4bit_use_double_quant=True,
        )
        model = AutoModelForCausalLM.from_pretrained(base_model, quantization_config=qcfg, device_map={"": 0})
        model = PeftModel.from_pretrained(model, str(adapter_dir))
    else:
        model = AutoModelForCausalLM.from_pretrained(base_model, dtype=dtype, device_map={"": 0})
        model = PeftModel.from_pretrained(model, str(adapter_dir)).merge_and_unload()
    model.eval()

    def _sample_batch(prompts: list[str], system_prompt: str, k_roll: int, max_tok: int) -> list[list[tuple[str, int]]]:
        formatted = [_format_prompt(tokenizer, system_prompt, p, supports_sys) for p in prompts]
        expanded = [fp for fp in formatted for _ in range(k_roll)]
        enc = tokenizer(expanded, return_tensors="pt", padding=True, truncation=True, max_length=2048).to(model.device)
        in_len = enc["input_ids"].shape[1]
        with torch.inference_mode():
            out_ids = model.generate(
                **enc,
                max_new_tokens=max_tok,
                do_sample=True,
                temperature=temperature,
                top_p=0.95,
                pad_token_id=tokenizer.pad_token_id,
            )
        gen_only = out_ids[:, in_len:]
        texts = tokenizer.batch_decode(gen_only, skip_special_tokens=True)
        grouped: list[list[tuple[str, int]]] = []
        for idx in range(len(prompts)):
            chunk = []
            for j in range(k_roll):
                gi = idx * k_roll + j
                n_tok = int((gen_only[gi] != tokenizer.pad_token_id).sum().item())
                chunk.append((texts[gi].strip(), n_tok))
            grouped.append(chunk)
        return grouped

    # 1. Review rollouts (200 train scenarios, incremental resume)
    train_scenarios = json.loads((DATA_DIR / "train_200.json").read_text(encoding="utf-8"))
    rev_roll_path = DATA_DIR / f"rollouts_v3_rev_{tag}.jsonl"
    done_rev: dict[str, dict[str, Any]] = {}
    if rev_roll_path.exists():
        for l in rev_roll_path.read_text(encoding="utf-8").splitlines():
            if l.strip():
                o = json.loads(l)
                done_rev[o["scenario_id"]] = o

    todo_rev = [s for s in train_scenarios if s["scenario_id"] not in done_rev]
    t0 = time.perf_counter()
    print(f"[v3-selfplay:{tag}] Review rollouts: {len(todo_rev)}/{len(train_scenarios)} remaining (K={k_review})", flush=True)
    with rev_roll_path.open("a", encoding="utf-8") as fout:
        for i in range(0, len(todo_rev), batch_prompts):
            batch = todo_rev[i : i + batch_prompts]
            samples = _sample_batch([s["prompt"] for s in batch], TEACHER_SYSTEM_PROMPT_EN, k_review, max_new_tokens)
            for sc, cands in zip(batch, samples, strict=True):
                scored = []
                for txt, n_tok in cands:
                    rl = score_rlvr_en(txt, sc)
                    ce = verify_review_code_blocks(txt, sc["stack"])
                    scored.append(
                        {
                            "text": txt,
                            "output_tokens": n_tok,
                            "rlvr": float(rl.total_score),
                            "compile_validity": float(ce.code_validity_rate),
                            "truncated": bool(rl.truncated),
                        }
                    )
                rec = {"scenario_id": sc["scenario_id"], "stack": sc["stack"], "prompt": sc["prompt"], "candidates": scored}
                fout.write(json.dumps(rec, ensure_ascii=False) + "\n")
                fout.flush()
                done_rev[sc["scenario_id"]] = rec
            if (i + len(batch)) % 40 == 0 or i + len(batch) >= len(todo_rev):
                print(f"  [rev] {len(done_rev)}/{len(train_scenarios)} ({time.perf_counter() - t0:.1f}s)", flush=True)

    # 2. Standalone patch rollouts (32 disjoint training patch tasks, live unit-test execution!)
    patch_tasks = get_train_patch_tasks()
    pat_roll_path = DATA_DIR / f"rollouts_v3_patch_{tag}.jsonl"
    done_pat: dict[str, dict[str, Any]] = {}
    if pat_roll_path.exists():
        for l in pat_roll_path.read_text(encoding="utf-8").splitlines():
            if l.strip():
                o = json.loads(l)
                done_pat[o["task_id"]] = o

    todo_pat = [t for t in patch_tasks if t.task_id not in done_pat]
    t1 = time.perf_counter()
    print(f"[v3-selfplay:{tag}] Patch rollouts: {len(todo_pat)}/{len(patch_tasks)} remaining (K={k_patch})", flush=True)
    with pat_roll_path.open("a", encoding="utf-8") as fout:
        for i in range(0, len(todo_pat), batch_prompts):
            batch = todo_pat[i : i + batch_prompts]
            samples = _sample_batch([t.build_prompt() for t in batch], EXEC_PATCH_SYSTEM_PROMPT, k_patch, 640)
            for task, cands in zip(batch, samples, strict=True):
                scored = []
                for txt, n_tok in cands:
                    code = extract_code_from_output(txt)
                    er = _run_exec_task_safe(task, code)
                    scored.append(
                        {
                            "text": txt,
                            "output_tokens": n_tok,
                            "compile_pass": bool(er["compile_pass"]),
                            "exec_pass": bool(er["exec_pass"]),
                            "error": str(er.get("error", ""))[:160],
                        }
                    )
                rec = {
                    "task_id": task.task_id,
                    "stack": task.stack,
                    "lang": task.lang,
                    "prompt": task.build_prompt(),
                    "reference_completion": f"```{task.lang}\n{task.reference_patch.strip()}\n```",
                    "candidates": scored,
                }
                fout.write(json.dumps(rec, ensure_ascii=False) + "\n")
                fout.flush()
                done_pat[task.task_id] = rec
    print(f"  [patch] {len(done_pat)}/{len(patch_tasks)} done ({time.perf_counter() - t1:.1f}s)", flush=True)

    del model
    gc.collect()
    torch.cuda.empty_cache()

    # 3. Extract Dual-Execution Self-Play Preference Pairs
    pairs: list[dict[str, Any]] = []
    rev_pairs = 0
    for sc in train_scenarios:
        rec = done_rev[sc["scenario_id"]]
        cands = sorted(rec["candidates"], key=_review_utility, reverse=True)
        best, worst = cands[0], cands[-1]
        margin = _review_utility(best) - _review_utility(worst)
        if margin >= 0.08 and best["compile_validity"] >= 0.67 and not best["truncated"] and best["text"] != worst["text"]:
            pairs.append(
                {
                    "task_type": "review",
                    "scenario_id": sc["scenario_id"],
                    "stack": sc["stack"],
                    "system_prompt": TEACHER_SYSTEM_PROMPT_EN,
                    "prompt": rec["prompt"],
                    "chosen": best["text"],
                    "rejected": worst["text"],
                    "source": "pure_selfplay_review",
                    "margin": round(margin, 4),
                }
            )
            rev_pairs += 1

    pure_patch_pairs = 0
    ref_patch_pairs = 0
    for task in patch_tasks:
        rec = done_pat[task.task_id]
        passed = [c for c in rec["candidates"] if c["exec_pass"]]
        failed = [c for c in rec["candidates"] if not c["exec_pass"]]
        if passed and failed:
            # Pure pi_SFT live-execution self-play pair! Pick shortest passing vs worst failing
            chosen = min(passed, key=lambda c: c["output_tokens"])["text"]
            rejected = sorted(failed, key=lambda c: (c["compile_pass"], c["output_tokens"]))[0]["text"]
            pairs.append(
                {
                    "task_type": "standalone_patch",
                    "scenario_id": task.task_id,
                    "stack": task.stack,
                    "system_prompt": EXEC_PATCH_SYSTEM_PROMPT,
                    "prompt": rec["prompt"],
                    "chosen": chosen,
                    "rejected": rejected,
                    "source": "pure_selfplay_patch",
                }
            )
            pure_patch_pairs += 1
        elif failed and not passed:
            # 0/K passed -> pair Stage-1 verified stdlib reference vs on-policy failure
            rejected = sorted(failed, key=lambda c: (c["compile_pass"], c["output_tokens"]))[0]["text"]
            pairs.append(
                {
                    "task_type": "standalone_patch",
                    "scenario_id": task.task_id,
                    "stack": task.stack,
                    "system_prompt": EXEC_PATCH_SYSTEM_PROMPT,
                    "prompt": rec["prompt"],
                    "chosen": rec["reference_completion"],
                    "rejected": rejected,
                    "source": "sft_ref_vs_onpolicy_fail_patch",
                }
            )
            ref_patch_pairs += 1

    rng = random.Random(seed)
    rng.shuffle(pairs)
    out_path = DATA_DIR / f"ds_v3_dual_{tag}.jsonl"
    with out_path.open("w", encoding="utf-8") as f:
        for row in pairs:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")

    meta = {
        "tag": tag,
        "base_model": base_model,
        "sft_adapter": sft_adapter,
        "total_pairs": len(pairs),
        "pure_selfplay_review_pairs": rev_pairs,
        "pure_selfplay_patch_pairs": pure_patch_pairs,
        "sft_ref_vs_onpolicy_patch_pairs": ref_patch_pairs,
        "extra_api_cost_usd": 0.0,
    }
    (DATA_DIR / f"ds_v3_dual_{tag}_meta.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    print(f"[v3-selfplay:{tag}] DATASET READY:", json.dumps(meta), flush=True)
    return out_path


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--tag", required=True)
    ap.add_argument("--base-model", default="Qwen/Qwen2.5-Coder-1.5B-Instruct")
    ap.add_argument("--sft-adapter", required=True)
    ap.add_argument("--k-review", type=int, default=3)
    ap.add_argument("--k-patch", type=int, default=4)
    ap.add_argument("--batch-prompts", type=int, default=4)
    ap.add_argument("--max-new-tokens", type=int, default=768)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--qlora-4bit", action="store_true")
    args = ap.parse_args()
    build_dual_selfplay(
        tag=args.tag,
        base_model=args.base_model,
        sft_adapter=args.sft_adapter,
        k_review=args.k_review,
        k_patch=args.k_patch,
        batch_prompts=args.batch_prompts,
        max_new_tokens=args.max_new_tokens,
        seed=args.seed,
        qlora_4bit=args.qlora_4bit,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
