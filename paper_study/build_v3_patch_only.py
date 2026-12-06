"""Build Dual-LoRA Specialized Patch-Only SFT & Live-Execution Self-Play RPO Datasets (`P1`/`P2`, `DP1`/`DP2`).

Why Dual-LoRA Routing (v3.0 Mechanistic Solution to the -12.5 pp Alignment Tax):
  - In v3.0, naive row-level multi-task SFT (`M6`: 200 review + 64 patch rows) achieves a new
    local SOTA on `oss50` (0.9698 RLVR, 88.1% native compile, 98.0% stack consistency), yet
    degrades `exec16` from 6/16 (37.5%) -> 2/16 (12.5%) because of 23:1 completion-token
    asymmetry (95.8% review tokens vs 4.2% patch tokens) and framework-import negative transfer
    (`from django...`, `from fastapi...`, `org.springframework.*`, `import { NextRequest }...`).
  - Rather than forcing a single r=8 1.5B LoRA to compromise between long framework-heavy review
    prose and strict stdlib drop-in patching, Modular Dual-LoRA Routing keeps ONE frozen base
    model in VRAM and hot-swaps a ~35 MB task-specialized adapter:
      * Review adapter (`M6_multitask_rpo_15b` / `D6_deepseek_multitask_rpo`): handles `oss50`
      * Patch adapter  (`P2_patch_exec_rpo_15b` / `DP2_deepseek_patch_exec_rpo`): trained 100%
        on the 32 strictly disjoint stdlib training patch tasks (`patch_train_bench.py`) with
        Stage-1 SFT (`P1`/`DP1`) + Stage-2 K=8 live-execution self-play RPO (`P2`/`DP2`).

Strict Zero-Leakage & $0 API Cost:
  - Programmatically verifies 0% overlap in `task_id`, `filename`, and primary function/class
    symbols against the 16 held-out evaluation tasks in `executable_patch_bench.py` (`exec16`).
  - 100% local execution via `pytest`, `node --test`, `javac`+`java`, `go test`, `rustc --test`.
"""

from __future__ import annotations

import argparse
import gc
import json
import random
import re
import sys
import time
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from paper_study.eval_v2_all import _run_exec_task_safe
from paper_study.executable_patch_bench import (
    EXEC_PATCH_SYSTEM_PROMPT,
    ExecTask,
    extract_code_from_output,
    get_exec_tasks,
    prewarm_toolchains,
)
from paper_study.patch_train_bench import get_train_patch_tasks

DATA_DIR = Path(__file__).resolve().parent / "data"
MODELS_DIR = Path(__file__).resolve().parent / "models"

_SYMBOL_RE = re.compile(
    r"(?:^|\n)\s*(?:def|class|function|pub\s+fn|func|public\s+class)\s+([A-Za-z_][A-Za-z0-9_]*)"
)


def _extract_primary_symbols(code: str) -> set[str]:
    return set(_SYMBOL_RE.findall(code))


def assert_zero_leakage(train_tasks: list[ExecTask], heldout_tasks: list[ExecTask]) -> dict[str, int]:
    """Programmatically verify 0% task_id, filename, and symbol overlap with held-out exec16."""
    heldout_ids = {t.task_id for t in heldout_tasks}
    train_ids = {t.task_id for t in train_tasks}
    assert heldout_ids.isdisjoint(train_ids), f"Leakage in task_id: {heldout_ids & train_ids}"

    heldout_files = {t.filename for t in heldout_tasks}
    train_files = {t.filename for t in train_tasks}
    assert heldout_files.isdisjoint(train_files), f"Leakage in filename: {heldout_files & train_files}"

    heldout_syms: set[str] = set()
    for t in heldout_tasks:
        heldout_syms |= _extract_primary_symbols(t.vulnerable_code)
    train_syms: set[str] = set()
    for t in train_tasks:
        train_syms |= _extract_primary_symbols(t.vulnerable_code)
    assert heldout_syms.isdisjoint(train_syms), f"Leakage in symbols: {heldout_syms & train_syms}"

    return {
        "n_train_tasks": len(train_tasks),
        "n_heldout_tasks": len(heldout_tasks),
        "n_train_symbols": len(train_syms),
        "n_heldout_symbols": len(heldout_syms),
    }


def build_patch_only_sft_dataset(patch_repeat: int = 2, seed: int = 42, out_path: Path | None = None) -> Path:
    """Build 100% standalone-patch Stage-1 SFT dataset (64 rows = 32 disjoint tasks x 2)."""
    train_tasks = get_train_patch_tasks()
    heldout_tasks = get_exec_tasks()
    leak_stats = assert_zero_leakage(train_tasks, heldout_tasks)

    rows: list[dict[str, Any]] = []
    for rep in range(patch_repeat):
        for t in train_tasks:
            completion = f"```{t.lang}\n{t.reference_patch.strip()}\n```"
            rows.append(
                {
                    "task_type": "standalone_patch",
                    "scenario_id": f"{t.task_id}_rep{rep}",
                    "stack": t.stack,
                    "lang": t.lang,
                    "system_prompt": EXEC_PATCH_SYSTEM_PROMPT,
                    "prompt": t.build_prompt(),
                    "completion": completion,
                }
            )

    rng = random.Random(seed)
    rng.shuffle(rows)

    target_path = out_path or (DATA_DIR / "ds_sft_patch_only_v3.jsonl")
    target_path.parent.mkdir(parents=True, exist_ok=True)
    with target_path.open("w", encoding="utf-8") as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")

    meta = {
        "dataset": target_path.name,
        "total_rows": len(rows),
        "unique_train_patch_tasks": len(train_tasks),
        "patch_repeat": patch_repeat,
        "patch_token_share_pct": 100.0,
        "seed": seed,
        "disjoint_from_exec16": True,
        "leakage_audit": leak_stats,
        "extra_api_cost_usd": 0.0,
    }
    meta_path = target_path.with_name(target_path.stem + "_meta.json")
    meta_path.write_text(json.dumps(meta, indent=2), encoding="utf-8")
    print("[build_v3_patch_only:sft_ds] DONE:", json.dumps(meta), flush=True)
    return target_path


def extract_patch_preference_pairs(
    patch_tasks: list[ExecTask],
    done_pat: dict[str, dict[str, Any]],
    *,
    max_pairs_per_task: int = 2,
    seed: int = 42,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Deterministically build high-contrast execution-grounded preference pairs from live rollouts."""
    pairs: list[dict[str, Any]] = []
    pure_patch_pairs = 0
    ref_patch_pairs = 0
    all_pass_tasks = 0
    any_pass_tasks = 0
    total_cands = 0
    compile_cands = 0
    exec_cands = 0
    by_stack: dict[str, dict[str, int]] = {}

    for task in patch_tasks:
        rec = done_pat[task.task_id]
        cands = rec["candidates"]
        total_cands += len(cands)
        c_comp = sum(1 for c in cands if c["compile_pass"])
        c_exec = sum(1 for c in cands if c["exec_pass"])
        compile_cands += c_comp
        exec_cands += c_exec

        st = by_stack.setdefault(task.stack, {"n": 0, "compile": 0, "exec": 0})
        st["n"] += len(cands)
        st["compile"] += c_comp
        st["exec"] += c_exec

        passed = [c for c in cands if c["exec_pass"]]
        failed = [c for c in cands if not c["exec_pass"]]
        if passed:
            any_pass_tasks += 1
        if passed and not failed:
            all_pass_tasks += 1
            continue

        # Sort failures to prioritize compile/import failures first (strongest anti-hallucination signal)
        failed_sorted = sorted(failed, key=lambda c: (bool(c["compile_pass"]), int(c["output_tokens"])))
        unique_failed: list[dict[str, Any]] = []
        seen_fail_txt: set[str] = set()
        for fc in failed_sorted:
            key = fc["text"].strip()
            if key and key not in seen_fail_txt:
                seen_fail_txt.add(key)
                unique_failed.append(fc)

        if passed and unique_failed:
            passed_sorted = sorted(passed, key=lambda c: int(c["output_tokens"]))
            unique_passed: list[dict[str, Any]] = []
            seen_pass_txt: set[str] = set()
            for pc in passed_sorted:
                key = pc["text"].strip()
                if key and key not in seen_pass_txt:
                    seen_pass_txt.add(key)
                    unique_passed.append(pc)

            n_emit = min(max_pairs_per_task, len(unique_failed))
            for idx in range(n_emit):
                chosen_obj = unique_passed[min(idx, len(unique_passed) - 1)]
                rejected_obj = unique_failed[idx]
                if chosen_obj["text"].strip() == rejected_obj["text"].strip():
                    continue
                pairs.append(
                    {
                        "task_type": "standalone_patch",
                        "scenario_id": f"{task.task_id}_p{idx}",
                        "stack": task.stack,
                        "lang": task.lang,
                        "system_prompt": EXEC_PATCH_SYSTEM_PROMPT,
                        "prompt": rec["prompt"],
                        "chosen": chosen_obj["text"],
                        "rejected": rejected_obj["text"],
                        "source": "pure_selfplay_patch",
                        "rejected_compile_pass": bool(rejected_obj["compile_pass"]),
                    }
                )
                pure_patch_pairs += 1
        elif unique_failed and not passed:
            # 0/K passed -> pair Stage-1 verified stdlib reference vs worst on-policy failure
            rejected_obj = unique_failed[0]
            if rec["reference_completion"].strip() != rejected_obj["text"].strip():
                pairs.append(
                    {
                        "task_type": "standalone_patch",
                        "scenario_id": f"{task.task_id}_ref0",
                        "stack": task.stack,
                        "lang": task.lang,
                        "system_prompt": EXEC_PATCH_SYSTEM_PROMPT,
                        "prompt": rec["prompt"],
                        "chosen": rec["reference_completion"],
                        "rejected": rejected_obj["text"],
                        "source": "sft_ref_vs_onpolicy_fail_patch",
                        "rejected_compile_pass": bool(rejected_obj["compile_pass"]),
                    }
                )
                ref_patch_pairs += 1

    rng = random.Random(seed)
    rng.shuffle(pairs)
    stats = {
        "total_pairs": len(pairs),
        "pure_selfplay_patch_pairs": pure_patch_pairs,
        "sft_ref_vs_onpolicy_patch_pairs": ref_patch_pairs,
        "tasks_any_pass": any_pass_tasks,
        "tasks_all_pass": all_pass_tasks,
        "total_candidates_executed": total_cands,
        "cand_compile_rate": round(compile_cands / max(total_cands, 1), 4),
        "cand_exec_rate": round(exec_cands / max(total_cands, 1), 4),
        "by_stack": by_stack,
    }
    return pairs, stats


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


def build_patch_only_rpo_dataset(
    *,
    tag: str,
    base_model: str,
    sft_adapter: str,
    k_patch: int = 8,
    batch_prompts: int = 2,
    max_new_tokens: int = 640,
    temperature: float = 0.75,
    max_pairs_per_task: int = 2,
    seed: int = 42,
) -> Path:
    """Sample K live-executed rollouts per disjoint training patch task and build RPO pairs."""
    import torch
    from peft import PeftModel
    from transformers import AutoModelForCausalLM, AutoTokenizer

    patch_tasks = get_train_patch_tasks()
    heldout_tasks = get_exec_tasks()
    assert_zero_leakage(patch_tasks, heldout_tasks)
    prewarm_toolchains()

    torch.manual_seed(seed)
    random.seed(seed)

    pat_roll_path = DATA_DIR / f"rollouts_v3_patchonly_{tag}.jsonl"
    done_pat: dict[str, dict[str, Any]] = {}
    if pat_roll_path.exists():
        for l in pat_roll_path.read_text(encoding="utf-8").splitlines():
            if l.strip():
                o = json.loads(l)
                done_pat[o["task_id"]] = o

    todo_pat = [t for t in patch_tasks if t.task_id not in done_pat]
    if todo_pat:
        adapter_dir = MODELS_DIR / sft_adapter
        tokenizer = AutoTokenizer.from_pretrained(base_model)
        tokenizer.padding_side = "left"
        if tokenizer.pad_token is None:
            tokenizer.pad_token = tokenizer.eos_token
        supports_sys = _supports_system_role(tokenizer)

        dtype = (
            torch.bfloat16
            if (torch.cuda.is_available() and torch.cuda.get_device_capability(0)[0] >= 8 and torch.cuda.is_bf16_supported())
            else torch.float16
        )
        model = AutoModelForCausalLM.from_pretrained(base_model, dtype=dtype, device_map={"": 0})
        model = PeftModel.from_pretrained(model, str(adapter_dir)).merge_and_unload()
        model.eval()

        t0 = time.perf_counter()
        print(
            f"[v3-patch-rpo:{tag}] Live patch rollouts: {len(todo_pat)}/{len(patch_tasks)} remaining (K={k_patch}, batch_prompts={batch_prompts})",
            flush=True,
        )
        with pat_roll_path.open("a", encoding="utf-8") as fout:
            for i in range(0, len(todo_pat), batch_prompts):
                batch = todo_pat[i : i + batch_prompts]
                formatted = [_format_prompt(tokenizer, EXEC_PATCH_SYSTEM_PROMPT, t.build_prompt(), supports_sys) for t in batch]
                expanded = [fp for fp in formatted for _ in range(k_patch)]
                enc = tokenizer(expanded, return_tensors="pt", padding=True, truncation=True, max_length=1536).to(model.device)
                in_len = enc["input_ids"].shape[1]
                with torch.inference_mode():
                    out_ids = model.generate(
                        **enc,
                        max_new_tokens=max_new_tokens,
                        do_sample=True,
                        temperature=temperature,
                        top_p=0.95,
                        pad_token_id=tokenizer.pad_token_id,
                    )
                gen_only = out_ids[:, in_len:]
                texts = tokenizer.batch_decode(gen_only, skip_special_tokens=True)

                for idx, task in enumerate(batch):
                    scored = []
                    for j in range(k_patch):
                        gi = idx * k_patch + j
                        txt = texts[gi].strip()
                        n_tok = int((gen_only[gi] != tokenizer.pad_token_id).sum().item())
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
                print(f"  [patchonly:{tag}] {len(done_pat)}/{len(patch_tasks)} ({time.perf_counter() - t0:.1f}s)", flush=True)

        del model
        gc.collect()
        torch.cuda.empty_cache()
    else:
        print(f"[v3-patch-rpo:{tag}] All {len(patch_tasks)}/{len(patch_tasks)} patch rollouts already cached.", flush=True)

    pairs, stats = extract_patch_preference_pairs(
        patch_tasks,
        done_pat,
        max_pairs_per_task=max_pairs_per_task,
        seed=seed,
    )
    out_path = DATA_DIR / f"ds_v3_patch_rpo_{tag}.jsonl"
    with out_path.open("w", encoding="utf-8") as f:
        for row in pairs:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")

    meta = {
        "tag": tag,
        "base_model": base_model,
        "sft_adapter": sft_adapter,
        "k_patch": k_patch,
        "max_pairs_per_task": max_pairs_per_task,
        "patch_token_share_pct": 100.0,
        "disjoint_from_exec16": True,
        "extra_api_cost_usd": 0.0,
        **stats,
    }
    (DATA_DIR / f"ds_v3_patch_rpo_{tag}_meta.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    print(f"[v3-patch-rpo:{tag}] DATASET READY:", json.dumps(meta), flush=True)
    return out_path


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", choices=("sft_ds", "rpo_ds"), required=True)
    ap.add_argument("--patch-repeat", type=int, default=2)
    ap.add_argument("--tag", default="")
    ap.add_argument("--base-model", default="Qwen/Qwen2.5-Coder-1.5B-Instruct")
    ap.add_argument("--sft-adapter", default="")
    ap.add_argument("--k-patch", type=int, default=8)
    ap.add_argument("--batch-prompts", type=int, default=2)
    ap.add_argument("--max-new-tokens", type=int, default=640)
    ap.add_argument("--temperature", type=float, default=0.75)
    ap.add_argument("--max-pairs-per-task", type=int, default=2)
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    if args.mode == "sft_ds":
        build_patch_only_sft_dataset(patch_repeat=args.patch_repeat, seed=args.seed)
        return 0

    if not args.tag or not args.sft_adapter:
        raise ValueError("--tag and --sft-adapter are required for --mode rpo_ds")
    build_patch_only_rpo_dataset(
        tag=args.tag,
        base_model=args.base_model,
        sft_adapter=args.sft_adapter,
        k_patch=args.k_patch,
        batch_prompts=args.batch_prompts,
        max_new_tokens=args.max_new_tokens,
        temperature=args.temperature,
        max_pairs_per_task=args.max_pairs_per_task,
        seed=args.seed,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
