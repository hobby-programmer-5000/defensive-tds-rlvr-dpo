"""Fast Batched Evaluator for All Trained 1.5B LoRA Adapters (Merged Native FP16) + Ollama 7B Baseline.

Evaluates on the exact same 50 strictly disjoint held-out scenarios (`paper_study/data/heldout_50.json`):
  - Local merged-LoRA fp16 batched evaluation for: M1_sft_15b, M2_synth_dpo_15b, M3_rlvr_dpo_15b, M4_hybrid_dpo_15b
  - Local Ollama 7B baseline evaluation (`qwen2.5:7b-instruct` via http://127.0.0.1:11434/v1) for B1_ollama_7b
  (M0_base_15b and U1_frontier_hydrogen are already produced during Step 3!)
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
from paper_study.sample_onpolicy_15b import BASE_MODEL, generate_batched

DATA_DIR = Path(__file__).resolve().parent / "data"
MODELS_DIR = Path(__file__).resolve().parent / "models"
RESULTS_DIR = Path(__file__).resolve().parent / "results"


def eval_adapter(
    model_tag: str,
    adapter_dir: Path,
    heldout: list[dict[str, Any]],
    *,
    batch_size: int = 8,
    max_new_tokens: int = 640,
) -> dict[str, Any]:
    import torch
    from peft import PeftModel
    from transformers import AutoModelForCausalLM, AutoTokenizer

    out_jsonl = RESULTS_DIR / f"eval_{model_tag}.jsonl"
    meta_json = RESULTS_DIR / f"eval_{model_tag}_meta.json"
    if out_jsonl.exists():
        out_jsonl.unlink()  # Fresh clean eval for each newly trained adapter

    print(f"\n[eval_adapter] Loading base + merging LoRA adapter from {adapter_dir}...", flush=True)
    tokenizer = AutoTokenizer.from_pretrained(BASE_MODEL)
    tokenizer.padding_side = "left"
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    base = AutoModelForCausalLM.from_pretrained(
        BASE_MODEL,
        dtype=torch.float16,
        device_map="cuda:0",
    )
    stage_meta_path = adapter_dir / "tds_stage_meta.json"
    if stage_meta_path.exists():
        init_name = json.loads(stage_meta_path.read_text(encoding="utf-8")).get("init_adapter")
        if init_name:
            init_dir = MODELS_DIR / init_name
            print(f"[eval_adapter] First merging Stage-1 adapter {init_dir}...", flush=True)
            base = PeftModel.from_pretrained(base, str(init_dir)).merge_and_unload()
    peft_model = PeftModel.from_pretrained(base, str(adapter_dir))
    merged = peft_model.merge_and_unload()
    merged.eval()

    meta = generate_batched(
        merged,
        tokenizer,
        heldout,
        out_jsonl,
        batch_size=batch_size,
        max_new_tokens=max_new_tokens,
        tag=model_tag,
    )
    meta["adapter_dir"] = adapter_dir.name
    meta_json.write_text(json.dumps(meta, indent=2), encoding="utf-8")
    print(f"[eval_adapter] {model_tag} summary:", json.dumps(meta), flush=True)

    del merged, peft_model, base
    gc.collect()
    torch.cuda.empty_cache()
    return meta


def eval_ollama_7b(
    heldout: list[dict[str, Any]],
    *,
    base_url: str = "http://127.0.0.1:11434/v1",
    model_name: str = "qwen2.5:7b-instruct",
    max_tokens: int = 640,
) -> dict[str, Any]:
    import httpx

    out_jsonl = RESULTS_DIR / "eval_B1_ollama_7b.jsonl"
    meta_json = RESULTS_DIR / "eval_B1_ollama_7b_meta.json"

    done_ids: set[str] = set()
    if out_jsonl.exists():
        for line in out_jsonl.read_text(encoding="utf-8").splitlines():
            if line.strip():
                done_ids.add(str(json.loads(line)["scenario_id"]))

    todo = [s for s in heldout if s["scenario_id"] not in done_ids]
    print(f"\n[B1_ollama_7b] model={model_name} total={len(heldout)} todo={len(todo)}", flush=True)

    t0_all = time.perf_counter()
    total_out_toks = 0
    with httpx.Client(timeout=180.0) as client, out_jsonl.open("a", encoding="utf-8") as fout:
        for idx, s in enumerate(todo, start=1):
            t0 = time.perf_counter()
            payload = {
                "model": model_name,
                "messages": [
                    {"role": "system", "content": TEACHER_SYSTEM_PROMPT_EN},
                    {"role": "user", "content": s["prompt"]},
                ],
                "temperature": 0.0,
                "max_tokens": max_tokens,
            }
            resp = client.post(
                f"{base_url.rstrip('/')}/chat/completions",
                headers={"Authorization": "Bearer ollama"},
                json=payload,
            )
            resp.raise_for_status()
            data = resp.json()
            elapsed = time.perf_counter() - t0
            text = str(data["choices"][0]["message"]["content"]).strip()
            usage = data.get("usage") or {}
            p_toks = int(usage.get("prompt_tokens") or 0)
            o_toks = int(usage.get("completion_tokens") or 0)
            total_out_toks += o_toks
            rlvr = score_rlvr_en(text, s)
            row = {
                "scenario_id": s["scenario_id"],
                "stack": s["stack"],
                "domain": s["domain"],
                "is_real_oss": bool(s.get("is_real_oss", False)),
                "model_tag": "B1_ollama_7b",
                "response": text,
                "prompt_tokens": p_toks,
                "output_tokens": o_toks,
                "elapsed_s": round(elapsed, 3),
                "rlvr": rlvr.to_dict(),
            }
            fout.write(json.dumps(row, ensure_ascii=False) + "\n")
            fout.flush()
            if idx % 5 == 0 or idx == len(todo):
                print(
                    f"[B1_ollama_7b] {len(done_ids)+idx}/{len(heldout)} | last={s['scenario_id']} "
                    f"rlvr={rlvr.total_score:.4f} ({elapsed:.1f}s)",
                    flush=True,
                )

    wall_s = time.perf_counter() - t0_all
    all_rows = [json.loads(line) for line in out_jsonl.read_text(encoding="utf-8").splitlines() if line.strip()]
    meta = {
        "model_tag": "B1_ollama_7b",
        "model": model_name,
        "n_scenarios": len(all_rows),
        "wall_time_s": round(wall_s, 2),
        "tokens_per_sec": round(total_out_toks / max(0.01, wall_s), 2),
        "mean_rlvr": round(sum(r["rlvr"]["total_score"] for r in all_rows) / len(all_rows), 4),
        "mean_high_recall": round(sum(r["rlvr"]["high_fact_recall"] for r in all_rows) / len(all_rows), 4),
        "cross_stack_hallucination_rate": round(
            sum(1 for r in all_rows if r["rlvr"]["cross_stack_hallucination"]) / len(all_rows), 4
        ),
        "truncation_rate": round(sum(1 for r in all_rows if r["rlvr"]["truncated"]) / len(all_rows), 4),
    }
    meta_json.write_text(json.dumps(meta, indent=2), encoding="utf-8")
    print("[B1_ollama_7b] summary:", json.dumps(meta), flush=True)

    # Unload Ollama model cleanly from GPU VRAM when finished
    try:
        httpx.post("http://127.0.0.1:11434/api/generate", json={"model": model_name, "keep_alive": 0}, timeout=15.0)
    except Exception:
        pass
    return meta


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--targets",
        nargs="+",
        default=["M1_sft_15b", "M2_synth_dpo_15b", "M3_onpolicy_dpo_15b", "M4_sft_dpo_15b", "B1_ollama_7b"],
    )
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--max-new-tokens", type=int, default=640)
    args = parser.parse_args()

    heldout = json.loads((DATA_DIR / "heldout_50.json").read_text(encoding="utf-8"))
    for t in args.targets:
        if t == "B1_ollama_7b":
            eval_ollama_7b(heldout, max_tokens=args.max_new_tokens)
        else:
            eval_adapter(t, MODELS_DIR / t, heldout, batch_size=args.batch_size, max_new_tokens=args.max_new_tokens)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
