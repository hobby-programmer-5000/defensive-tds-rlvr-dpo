"""Token-Budget Sensitivity Evaluation (max_new_tokens=1024) for M0 Base vs M4 SFT+On-Policy DPO.

Tests whether M4's remaining gap to Frontier U1 under the strict 640-token edge budget
stems purely from clipping the end of Section 3 CI tests, versus M0's structural/recall failures.
"""

from __future__ import annotations

import gc
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from paper_study.sample_onpolicy_15b import BASE_MODEL, generate_batched

DATA_DIR = Path(__file__).resolve().parent / "data"
MODELS_DIR = Path(__file__).resolve().parent / "models"
RESULTS_DIR = Path(__file__).resolve().parent / "results"


def main() -> int:
    import torch
    from peft import PeftModel
    from transformers import AutoModelForCausalLM, AutoTokenizer

    heldout = json.loads((DATA_DIR / "heldout_50.json").read_text(encoding="utf-8"))
    tokenizer = AutoTokenizer.from_pretrained(BASE_MODEL)
    tokenizer.padding_side = "left"
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    out_summary = {}

    # 1. M0 Base 1.5B @ max_new_tokens=1024
    m0_out = RESULTS_DIR / "eval_M0_base_15b_1024.jsonl"
    if m0_out.exists():
        m0_out.unlink()
    base = AutoModelForCausalLM.from_pretrained(BASE_MODEL, dtype=torch.float16, device_map="cuda:0")
    base.eval()
    m0_meta = generate_batched(base, tokenizer, heldout, m0_out, batch_size=8, max_new_tokens=1024, tag="M0_base_15b_1024")
    out_summary["M0_base_15b_1024"] = m0_meta
    print("[sensitivity] M0 @ 1024:", json.dumps(m0_meta), flush=True)

    # 2. M4 SFT+On-Policy DPO @ max_new_tokens=1024 (merge M1 then M4 onto already-loaded base!)
    m4_out = RESULTS_DIR / "eval_M4_sft_dpo_15b_1024.jsonl"
    if m4_out.exists():
        m4_out.unlink()
    merged = PeftModel.from_pretrained(base, str(MODELS_DIR / "M1_sft_15b")).merge_and_unload()
    merged = PeftModel.from_pretrained(merged, str(MODELS_DIR / "M4_sft_dpo_15b")).merge_and_unload()
    merged.eval()
    m4_meta = generate_batched(merged, tokenizer, heldout, m4_out, batch_size=8, max_new_tokens=1024, tag="M4_sft_dpo_15b_1024")
    out_summary["M4_sft_dpo_15b_1024"] = m4_meta
    print("[sensitivity] M4 @ 1024:", json.dumps(m4_meta), flush=True)

    (RESULTS_DIR / "token_budget_sensitivity.json").write_text(json.dumps(out_summary, indent=2), encoding="utf-8")

    del merged, base
    gc.collect()
    torch.cuda.empty_cache()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
