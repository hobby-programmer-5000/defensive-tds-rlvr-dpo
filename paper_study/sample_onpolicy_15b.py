"""Batched Native-FP16 On-Policy Sampler & Base-Model Evaluator for Qwen2.5-Coder-1.5B-Instruct.

Runs on a single 8GB GPU (e.g., RTX 2070 Max-Q) at $0 marginal cost:
  - Native torch.float16 (~3.1 GB weights) avoids slow 4-bit Windows dequantization kernels.
  - Uses left-padded batched greedy decoding (do_sample=False) for 100% reproducible on-policy outputs.
  - Incrementally writes JSONL so runs are safely resumable.
  - Produces:
      1. paper_study/data/student_15b_train_200.jsonl   (200 true on-policy student outputs)
      2. paper_study/results/eval_M0_base_15b.jsonl     (50 held-out Base 1.5B evaluations)
      3. paper_study/results/eval_M0_base_15b_meta.json (VRAM, latency, throughput, RLVR summary)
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

from paper_study.rlvr_en import TEACHER_SYSTEM_PROMPT_EN, score_rlvr_en

DATA_DIR = Path(__file__).resolve().parent / "data"
RESULTS_DIR = Path(__file__).resolve().parent / "results"
BASE_MODEL = "Qwen/Qwen2.5-Coder-1.5B-Instruct"


def _load_existing_ids(path: Path) -> set[str]:
    if not path.exists():
        return set()
    ids: set[str] = set()
    for line in path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line:
            continue
        try:
            ids.add(str(json.loads(line)["scenario_id"]))
        except Exception:
            continue
    return ids


def generate_batched(
    model: Any,
    tokenizer: Any,
    scenarios: list[dict[str, Any]],
    out_jsonl: Path,
    *,
    batch_size: int = 8,
    max_new_tokens: int = 640,
    tag: str = "M0_base_15b",
) -> dict[str, Any]:
    import torch

    out_jsonl.parent.mkdir(parents=True, exist_ok=True)
    done_ids = _load_existing_ids(out_jsonl)
    todo = [s for s in scenarios if s["scenario_id"] not in done_ids]

    print(f"[{tag}] total={len(scenarios)} already_done={len(done_ids)} remaining={len(todo)} batch_size={batch_size}", flush=True)

    torch.cuda.reset_peak_memory_stats()
    t0_all = time.perf_counter()
    total_gen_tokens = 0
    total_prompt_tokens = 0

    with out_jsonl.open("a", encoding="utf-8") as fout:
        for start in range(0, len(todo), batch_size):
            batch = todo[start : start + batch_size]
            texts = [
                tokenizer.apply_chat_template(
                    [
                        {"role": "system", "content": TEACHER_SYSTEM_PROMPT_EN},
                        {"role": "user", "content": s["prompt"]},
                    ],
                    tokenize=False,
                    add_generation_prompt=True,
                )
                for s in batch
            ]
            enc = tokenizer(
                texts,
                return_tensors="pt",
                padding=True,
                truncation=True,
                max_length=1024,
            ).to(model.device)
            input_len = int(enc["input_ids"].shape[1])

            t0 = time.perf_counter()
            with torch.inference_mode():
                out_ids = model.generate(
                    **enc,
                    max_new_tokens=max_new_tokens,
                    do_sample=False,
                    pad_token_id=tokenizer.pad_token_id,
                    eos_token_id=tokenizer.eos_token_id,
                )
            elapsed_batch = time.perf_counter() - t0
            per_item_s = elapsed_batch / len(batch)

            for i, s in enumerate(batch):
                gen_slice = out_ids[i, input_len:]
                # Count non-pad generated tokens accurately
                non_pad = int((gen_slice != tokenizer.pad_token_id).sum().item())
                p_toks = int(enc["attention_mask"][i].sum().item())
                total_gen_tokens += non_pad
                total_prompt_tokens += p_toks
                resp_text = tokenizer.decode(gen_slice, skip_special_tokens=True).strip()
                rlvr = score_rlvr_en(resp_text, s)
                row = {
                    "scenario_id": s["scenario_id"],
                    "stack": s["stack"],
                    "domain": s["domain"],
                    "is_real_oss": bool(s.get("is_real_oss", False)),
                    "model_tag": tag,
                    "response": resp_text,
                    "prompt_tokens": p_toks,
                    "output_tokens": non_pad,
                    "elapsed_s": round(per_item_s, 3),
                    "rlvr": rlvr.to_dict(),
                }
                fout.write(json.dumps(row, ensure_ascii=False) + "\n")
            fout.flush()

            done_so_far = len(done_ids) + start + len(batch)
            peak_mb = torch.cuda.max_memory_allocated() / (1024 * 1024)
            print(
                f"[{tag}] {done_so_far}/{len(scenarios)} | batch={elapsed_batch:.1f}s ({per_item_s:.2f}s/item) | "
                f"peak_vram={peak_mb:.0f}MiB",
                flush=True,
            )

    total_wall = time.perf_counter() - t0_all
    peak_mb = torch.cuda.max_memory_allocated() / (1024 * 1024)

    # Reload all rows to compute complete summary
    all_rows = [json.loads(line) for line in out_jsonl.read_text(encoding="utf-8").splitlines() if line.strip()]
    avg_rlvr = round(sum(r["rlvr"]["total_score"] for r in all_rows) / max(1, len(all_rows)), 4)
    avg_high = round(sum(r["rlvr"]["high_fact_recall"] for r in all_rows) / max(1, len(all_rows)), 4)
    cross_rate = round(sum(1 for r in all_rows if r["rlvr"]["cross_stack_hallucination"]) / max(1, len(all_rows)), 4)
    trunc_rate = round(sum(1 for r in all_rows if r["rlvr"]["truncated"]) / max(1, len(all_rows)), 4)

    return {
        "model_tag": tag,
        "base_model": BASE_MODEL,
        "n_scenarios": len(all_rows),
        "batch_size": batch_size,
        "max_new_tokens": max_new_tokens,
        "wall_time_s": round(total_wall, 2),
        "tokens_per_sec": round(total_gen_tokens / max(0.01, total_wall), 2),
        "total_prompt_tokens": total_prompt_tokens,
        "total_output_tokens": total_gen_tokens,
        "peak_vram_mib": round(peak_mb, 1),
        "mean_rlvr": avg_rlvr,
        "mean_high_recall": avg_high,
        "cross_stack_hallucination_rate": cross_rate,
        "truncation_rate": trunc_rate,
    }


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--max-new-tokens", type=int, default=640)
    parser.add_argument("--skip-train", action="store_true")
    parser.add_argument("--skip-heldout", action="store_true")
    args = parser.parse_args()

    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    print(f"[sample_onpolicy_15b] Loading {BASE_MODEL} in native fp16...", flush=True)
    tokenizer = AutoTokenizer.from_pretrained(BASE_MODEL)
    tokenizer.padding_side = "left"
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    model = AutoModelForCausalLM.from_pretrained(
        BASE_MODEL,
        torch_dtype=torch.float16,
        device_map="cuda:0",
    )
    model.eval()

    if not args.skip_train:
        train_scenarios = json.loads((DATA_DIR / "train_200.json").read_text(encoding="utf-8"))
        train_meta = generate_batched(
            model,
            tokenizer,
            train_scenarios,
            DATA_DIR / "student_15b_train_200.jsonl",
            batch_size=args.batch_size,
            max_new_tokens=args.max_new_tokens,
            tag="student_15b_train",
        )
        (DATA_DIR / "student_15b_train_200_meta.json").write_text(
            json.dumps(train_meta, indent=2), encoding="utf-8"
        )
        print("[sample_onpolicy_15b] Train summary:", json.dumps(train_meta), flush=True)

    if not args.skip_heldout:
        heldout_scenarios = json.loads((DATA_DIR / "heldout_50.json").read_text(encoding="utf-8"))
        m0_meta = generate_batched(
            model,
            tokenizer,
            heldout_scenarios,
            RESULTS_DIR / "eval_M0_base_15b.jsonl",
            batch_size=args.batch_size,
            max_new_tokens=args.max_new_tokens,
            tag="M0_base_15b",
        )
        (RESULTS_DIR / "eval_M0_base_15b_meta.json").write_text(
            json.dumps(m0_meta, indent=2), encoding="utf-8"
        )
        print("[sample_onpolicy_15b] Held-out M0 summary:", json.dumps(m0_meta), flush=True)

    del model
    gc.collect()
    torch.cuda.empty_cache()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
