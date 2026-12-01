"""Controlled 4-Model Training Ablation Harness (SFT, Synth-DPO, RLVR-DPO, Hybrid-DPO) on 8GB GPU.

Trains 4 LoRA/QLoRA adapters from the exact same base model (`Qwen/Qwen2.5-Coder-1.5B-Instruct`),
random seed (42), LoRA config (r=8, alpha=16, all 7 projections), ChatML prompt template,
and effective batch size (8):
  - M1_sft_15b        : SFT on 200 Teacher completions (`ds_sft_200.jsonl`)
  - M2_synth_dpo_15b  : DPO on Teacher vs synthetic weak drafts (`ds_synth_dpo_200.jsonl`)
  - M3_rlvr_dpo_15b   : DPO on True On-Policy 1.5B negatives ranked by $0 RLVR (`ds_rlvr_dpo_200.jsonl`)
  - M4_hybrid_dpo_15b : DPO on True On-Policy 1.5B negatives ranked by Hybrid RLVR+RLAIF (`ds_hybrid_dpo_200.jsonl`)

Includes Turing (sm_75, RTX 2070) fp16 + fp32 master LoRA weight fix for TRL 1.19+.
Supports `--quant none` (fast native fp16 LoRA ~5GB VRAM) or `--quant 4bit` (4-bit NF4 QLoRA).
"""

from __future__ import annotations

import argparse
import gc
import inspect
import json
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from paper_study.rlvr_en import TEACHER_SYSTEM_PROMPT_EN

DATA_DIR = Path(__file__).resolve().parent / "data"
MODELS_DIR = Path(__file__).resolve().parent / "models"
RESULTS_DIR = Path(__file__).resolve().parent / "results"
BASE_MODEL = "Qwen/Qwen2.5-Coder-1.5B-Instruct"


def _load_jsonl(path: Path) -> list[dict[str, Any]]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def _cast_trainable_to_fp32(model: Any) -> int:
    import torch

    n_cast = 0
    for param in model.parameters():
        if param.requires_grad and param.dtype != torch.float32:
            param.data = param.data.to(torch.float32)
            n_cast += 1
    return n_cast


def _load_base_and_tokenizer(quant: str, init_adapter_dir: Path | None = None):
    import torch
    from peft import PeftModel
    from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig

    has_cuda = bool(torch.cuda.is_available())
    major = torch.cuda.get_device_capability(0)[0] if has_cuda else 0
    use_bf16 = bool(has_cuda and major >= 8 and torch.cuda.is_bf16_supported())
    compute_dtype = torch.bfloat16 if use_bf16 else torch.float16

    tokenizer = AutoTokenizer.from_pretrained(BASE_MODEL)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    if quant == "4bit":
        if init_adapter_dir is not None:
            raise ValueError("Two-stage init_adapter merge requires quant='none' (native fp16).")
        bnb_config = BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_quant_type="nf4",
            bnb_4bit_use_double_quant=True,
            bnb_4bit_compute_dtype=compute_dtype,
        )
        model = AutoModelForCausalLM.from_pretrained(
            BASE_MODEL,
            quantization_config=bnb_config,
            dtype=compute_dtype,
            device_map={"": 0},
        )
    else:
        model = AutoModelForCausalLM.from_pretrained(
            BASE_MODEL,
            dtype=compute_dtype,
            device_map={"": 0},
        )
        if init_adapter_dir is not None:
            print(f"[init_adapter] Merging Stage-1 adapter {init_adapter_dir.name} into base as pi_ref...", flush=True)
            model = PeftModel.from_pretrained(model, str(init_adapter_dir)).merge_and_unload()
    model.config.use_cache = False
    return model, tokenizer, has_cuda, use_bf16


def train_sft_model(
    run_name: str,
    dataset_path: Path,
    *,
    quant: str = "none",
    epochs: int = 2,
    lr: float = 2e-4,
    max_length: int = 1024,
    batch_size: int = 1,
    grad_accum: int = 8,
    max_steps: int = -1,
    seed: int = 42,
) -> dict[str, Any]:
    import torch
    from datasets import Dataset
    from peft import LoraConfig
    from trl import SFTConfig, SFTTrainer

    rows = _load_jsonl(dataset_path)
    out_dir = MODELS_DIR / run_name
    out_dir.mkdir(parents=True, exist_ok=True)

    model, tokenizer, has_cuda, use_bf16 = _load_base_and_tokenizer(quant)

    # ChatML prompt-completion conversational dataset so completion_only_loss masks prompt tokens cleanly
    formatted = [
        {
            "prompt": [
                {"role": "system", "content": TEACHER_SYSTEM_PROMPT_EN},
                {"role": "user", "content": r["prompt"]},
            ],
            "completion": [
                {"role": "assistant", "content": r["completion"]},
            ],
        }
        for r in rows
    ]
    train_ds = Dataset.from_list(formatted)

    peft_config = LoraConfig(
        r=8,
        lora_alpha=16,
        lora_dropout=0.05,
        bias="none",
        task_type="CAUSAL_LM",
        target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"],
    )

    sft_params = inspect.signature(SFTConfig.__init__).parameters
    sft_kwargs: dict[str, Any] = {
        "output_dir": str(out_dir),
        "learning_rate": lr,
        "num_train_epochs": epochs,
        "max_steps": max_steps,
        "per_device_train_batch_size": batch_size,
        "gradient_accumulation_steps": grad_accum,
        "max_length": max_length,
        "optim": "paged_adamw_8bit" if quant == "4bit" else "adamw_torch",
        "bf16": use_bf16,
        "fp16": has_cuda and not use_bf16,
        "logging_steps": 5,
        "save_strategy": "no",
        "seed": seed,
        "warmup_steps": 3,
        "lr_scheduler_type": "cosine",
        "report_to": "none",
    }
    if "completion_only_loss" in sft_params:
        sft_kwargs["completion_only_loss"] = True
    if "activation_checkpointing" in sft_params:
        sft_kwargs["activation_checkpointing"] = True
        sft_kwargs["activation_checkpointing_kwargs"] = {"use_reentrant": False}
    else:
        sft_kwargs["gradient_checkpointing"] = True
        sft_kwargs["gradient_checkpointing_kwargs"] = {"use_reentrant": False}

    sft_args = SFTConfig(**sft_kwargs)
    trainer = SFTTrainer(
        model=model,
        args=sft_args,
        train_dataset=train_ds,
        processing_class=tokenizer,
        peft_config=peft_config,
    )
    if not use_bf16:
        _cast_trainable_to_fp32(trainer.model)

    torch.cuda.reset_peak_memory_stats()
    t0 = time.perf_counter()
    result = trainer.train()
    elapsed = time.perf_counter() - t0
    peak_vram_mib = torch.cuda.max_memory_allocated() / (1024 * 1024)

    if max_steps < 0:
        trainer.save_model(str(out_dir))
        tokenizer.save_pretrained(str(out_dir))

    log_history = [h for h in trainer.state.log_history if "loss" in h]
    summary = {
        "run_name": run_name,
        "method": "SFT",
        "dataset": dataset_path.name,
        "n_rows": len(rows),
        "quant": quant,
        "epochs": epochs,
        "max_steps": max_steps,
        "lr": lr,
        "global_step": int(result.global_step),
        "train_loss": round(float(result.training_loss), 4),
        "first_loss": round(float(log_history[0]["loss"]), 4) if log_history else None,
        "last_loss": round(float(log_history[-1]["loss"]), 4) if log_history else None,
        "wall_time_s": round(elapsed, 2),
        "peak_vram_mib": round(peak_vram_mib, 1),
        "finished_at_utc": datetime.now(timezone.utc).isoformat(),
    }

    del trainer, model
    gc.collect()
    torch.cuda.empty_cache()
    return summary


def train_dpo_model(
    run_name: str,
    dataset_path: Path,
    *,
    init_adapter_dir: Path | None = None,
    quant: str = "none",
    epochs: int = 2,
    lr: float = 5e-5,
    beta: float = 0.1,
    max_length: int = 1024,
    batch_size: int = 1,
    grad_accum: int = 8,
    max_steps: int = -1,
    seed: int = 42,
) -> dict[str, Any]:
    import torch
    from datasets import Dataset
    from peft import LoraConfig
    from trl import DPOConfig, DPOTrainer

    rows = _load_jsonl(dataset_path)
    out_dir = MODELS_DIR / run_name
    out_dir.mkdir(parents=True, exist_ok=True)

    model, tokenizer, has_cuda, use_bf16 = _load_base_and_tokenizer(quant, init_adapter_dir=init_adapter_dir)

    formatted = [
        {
            "prompt": [
                {"role": "system", "content": TEACHER_SYSTEM_PROMPT_EN},
                {"role": "user", "content": r["prompt"]},
            ],
            "chosen": [{"role": "assistant", "content": r["chosen"]}],
            "rejected": [{"role": "assistant", "content": r["rejected"]}],
        }
        for r in rows
    ]
    train_ds = Dataset.from_list(formatted)

    peft_config = LoraConfig(
        r=8,
        lora_alpha=16,
        lora_dropout=0.05,
        bias="none",
        task_type="CAUSAL_LM",
        target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"],
    )

    dpo_params = inspect.signature(DPOConfig.__init__).parameters
    dpo_kwargs: dict[str, Any] = {
        "output_dir": str(out_dir),
        "beta": beta,
        "learning_rate": lr,
        "num_train_epochs": epochs,
        "max_steps": max_steps,
        "per_device_train_batch_size": batch_size,
        "gradient_accumulation_steps": grad_accum,
        "max_length": max_length,
        "optim": "paged_adamw_8bit" if quant == "4bit" else "adamw_torch",
        "bf16": use_bf16,
        "fp16": has_cuda and not use_bf16,
        "logging_steps": 5,
        "save_strategy": "no",
        "seed": seed,
        "warmup_steps": 3,
        "lr_scheduler_type": "cosine",
        "report_to": "none",
    }
    if "activation_checkpointing" in dpo_params:
        dpo_kwargs["activation_checkpointing"] = True
        dpo_kwargs["activation_checkpointing_kwargs"] = {"use_reentrant": False}
    else:
        dpo_kwargs["gradient_checkpointing"] = True
        dpo_kwargs["gradient_checkpointing_kwargs"] = {"use_reentrant": False}

    dpo_args = DPOConfig(**dpo_kwargs)
    trainer = DPOTrainer(
        model=model,
        ref_model=None,
        args=dpo_args,
        train_dataset=train_ds,
        processing_class=tokenizer,
        peft_config=peft_config,
    )
    if not use_bf16:
        _cast_trainable_to_fp32(trainer.model)

    torch.cuda.reset_peak_memory_stats()
    t0 = time.perf_counter()
    result = trainer.train()
    elapsed = time.perf_counter() - t0
    peak_vram_mib = torch.cuda.max_memory_allocated() / (1024 * 1024)

    if max_steps < 0:
        trainer.save_model(str(out_dir))
        tokenizer.save_pretrained(str(out_dir))
        if init_adapter_dir is not None:
            (out_dir / "tds_stage_meta.json").write_text(
                json.dumps({"init_adapter": init_adapter_dir.name}, indent=2), encoding="utf-8"
            )

    log_history = [h for h in trainer.state.log_history if "loss" in h]
    summary = {
        "run_name": run_name,
        "method": "SFT+DPO" if init_adapter_dir is not None else "DPO",
        "init_adapter": init_adapter_dir.name if init_adapter_dir is not None else None,
        "dataset": dataset_path.name,
        "n_rows": len(rows),
        "quant": quant,
        "epochs": epochs,
        "max_steps": max_steps,
        "lr": lr,
        "beta": beta,
        "global_step": int(result.global_step),
        "train_loss": round(float(result.training_loss), 4),
        "first_loss": round(float(log_history[0]["loss"]), 4) if log_history else None,
        "last_loss": round(float(log_history[-1]["loss"]), 4) if log_history else None,
        "last_reward_margin": round(float(log_history[-1].get("rewards/margins", 0.0)), 4) if log_history else None,
        "last_reward_acc": round(float(log_history[-1].get("rewards/accuracies", 0.0)), 4) if log_history else None,
        "wall_time_s": round(elapsed, 2),
        "peak_vram_mib": round(peak_vram_mib, 1),
        "finished_at_utc": datetime.now(timezone.utc).isoformat(),
    }

    del trainer, model
    gc.collect()
    torch.cuda.empty_cache()
    return summary


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--models",
        nargs="+",
        default=["M1_sft_15b", "M2_synth_dpo_15b", "M3_onpolicy_dpo_15b", "M4_sft_dpo_15b"],
    )
    parser.add_argument("--quant", choices=("none", "4bit"), default="none")
    parser.add_argument("--epochs", type=int, default=2)
    parser.add_argument("--stage2-epochs", type=int, default=1)
    parser.add_argument("--max-steps", type=int, default=-1)
    parser.add_argument("--batch-size", type=int, default=1)
    parser.add_argument("--grad-accum", type=int, default=8)
    args = parser.parse_args()

    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    log_path = RESULTS_DIR / "training_runs.json"
    runs: dict[str, Any] = json.loads(log_path.read_text(encoding="utf-8")) if log_path.exists() else {}

    specs: dict[str, dict[str, Any]] = {
        "M1_sft_15b": {"kind": "sft", "ds": DATA_DIR / "ds_sft_200.jsonl", "epochs": args.epochs, "lr": 2e-4},
        "M2_synth_dpo_15b": {"kind": "dpo", "ds": DATA_DIR / "ds_synth_dpo_200.jsonl", "epochs": args.epochs, "lr": 5e-5, "init": None},
        "M3_onpolicy_dpo_15b": {"kind": "dpo", "ds": DATA_DIR / "ds_hybrid_dpo_200.jsonl", "epochs": args.epochs, "lr": 5e-5, "init": None},
        "M4_sft_dpo_15b": {"kind": "dpo", "ds": DATA_DIR / "ds_hybrid_dpo_200.jsonl", "epochs": args.stage2_epochs, "lr": 2e-5, "init": MODELS_DIR / "M1_sft_15b"},
    }

    for name in args.models:
        if name not in specs:
            raise ValueError(f"Unknown model key '{name}'. Choose from {list(specs)}")
        sp = specs[name]
        print(f"\n========== Training {name} ({sp['kind'].upper()}, quant={args.quant}, epochs={sp['epochs']}, lr={sp['lr']}) ==========", flush=True)
        if sp["kind"] == "sft":
            info = train_sft_model(
                name,
                sp["ds"],
                quant=args.quant,
                epochs=sp["epochs"],
                lr=sp["lr"],
                batch_size=args.batch_size,
                grad_accum=args.grad_accum,
                max_steps=args.max_steps,
            )
        else:
            info = train_dpo_model(
                name,
                sp["ds"],
                init_adapter_dir=sp["init"],
                quant=args.quant,
                epochs=sp["epochs"],
                lr=sp["lr"],
                batch_size=args.batch_size,
                grad_accum=args.grad_accum,
                max_steps=args.max_steps,
            )
        print(f"[{name}] DONE:", json.dumps(info, indent=2), flush=True)
        if args.max_steps < 0:
            runs[name] = info
            log_path.write_text(json.dumps(runs, indent=2), encoding="utf-8")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
