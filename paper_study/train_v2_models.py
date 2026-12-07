"""Unified Multi-Family, Multi-Seed Trainer for v2.0 Study (SFT + Iterative pi_SFT-On-Policy Exec-RPO-DPO).

Supports:
  - Multiple distinct model families (`Qwen/Qwen2.5-Coder-1.5B-Instruct`, `deepseek-ai/deepseek-coder-1.3b-instruct`)
  - Multi-seed replication (`seeds = 42, 1337, 2026`)
  - Composite RPO-DPO loss in TRL 1.19 (`loss_type=["sigmoid", "sft"]`, `loss_weights=[1.0, sft_weight]`)
    preventing chosen-likelihood displacement while pushing down pi_SFT's own on-policy failures.
  - Native fp16 LoRA (r=8, alpha=16, 7 linear projections) + fp32 master LoRA weight cast for Turing sm_75 GPUs.
  - Full step-1 & final log-prob diagnostics (`first_logps_chosen`, `first_logps_rejected`, `last_reward_margin`,
    `last_reward_acc`, `peak_vram_mib`, `wall_time_s`) logged to `paper_study/results/training_runs_v2.json`.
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


def _load_model_and_tokenizer(base_model: str, init_adapter_dir: Path | None = None, *, qlora_4bit: bool = False):
    import torch
    from peft import PeftModel
    from transformers import AutoModelForCausalLM, AutoTokenizer

    has_cuda = bool(torch.cuda.is_available())
    major = torch.cuda.get_device_capability(0)[0] if has_cuda else 0
    use_bf16 = bool(has_cuda and major >= 8 and torch.cuda.is_bf16_supported())
    compute_dtype = torch.bfloat16 if use_bf16 else torch.float16

    tokenizer = AutoTokenizer.from_pretrained(base_model)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    if qlora_4bit:
        from peft import prepare_model_for_kbit_training
        from transformers import BitsAndBytesConfig

        qcfg = BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_quant_type="nf4",
            bnb_4bit_compute_dtype=compute_dtype,
            bnb_4bit_use_double_quant=True,
        )
        model = AutoModelForCausalLM.from_pretrained(
            base_model,
            quantization_config=qcfg,
            device_map={"": 0},
        )
        if init_adapter_dir is not None:
            print(f"[init_adapter:4bit] Merging Stage-1 adapter {init_adapter_dir.name} into {base_model} as pi_ref...", flush=True)
            model = PeftModel.from_pretrained(model, str(init_adapter_dir)).merge_and_unload()
        model = prepare_model_for_kbit_training(model, use_gradient_checkpointing=True)
    else:
        model = AutoModelForCausalLM.from_pretrained(
            base_model,
            dtype=compute_dtype,
            device_map={"": 0},
        )
        if init_adapter_dir is not None:
            print(f"[init_adapter] Merging Stage-1 adapter {init_adapter_dir.name} into {base_model} as pi_ref...", flush=True)
            model = PeftModel.from_pretrained(model, str(init_adapter_dir)).merge_and_unload()
    model.config.use_cache = False
    return model, tokenizer, has_cuda, use_bf16


def _supports_system_role(tokenizer: Any) -> bool:
    try:
        out = tokenizer.apply_chat_template(
            [{"role": "system", "content": "SYS_PROBE"}, {"role": "user", "content": "USR_PROBE"}],
            tokenize=False,
            add_generation_prompt=True,
        )
        return "SYS_PROBE" in out and "USR_PROBE" in out
    except Exception:
        return False


def _make_prompt_msgs(user_prompt: str, supports_sys: bool, system_prompt: str = TEACHER_SYSTEM_PROMPT_EN) -> list[dict[str, str]]:
    if supports_sys:
        return [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_prompt},
        ]
    return [{"role": "user", "content": f"{system_prompt}\n\n{user_prompt}"}]


def train_sft(
    *,
    run_name: str,
    base_model: str,
    dataset_path: Path,
    epochs: int = 2,
    lr: float = 2e-4,
    max_length: int = 1024,
    batch_size: int = 1,
    grad_accum: int = 8,
    seed: int = 42,
    qlora_4bit: bool = False,
) -> dict[str, Any]:
    import torch
    from datasets import Dataset
    from peft import LoraConfig
    from trl import SFTConfig, SFTTrainer

    rows = _load_jsonl(dataset_path)
    out_dir = MODELS_DIR / run_name
    out_dir.mkdir(parents=True, exist_ok=True)

    model, tokenizer, has_cuda, use_bf16 = _load_model_and_tokenizer(base_model, qlora_4bit=qlora_4bit)
    supports_sys = _supports_system_role(tokenizer)

    formatted = [
        {
            "prompt": _make_prompt_msgs(r["prompt"], supports_sys, r.get("system_prompt") or TEACHER_SYSTEM_PROMPT_EN),
            "completion": [{"role": "assistant", "content": r["completion"]}],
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
        "per_device_train_batch_size": batch_size,
        "gradient_accumulation_steps": grad_accum,
        "max_length": max_length,
        "optim": "adamw_torch",
        "bf16": use_bf16,
        "fp16": has_cuda and not use_bf16,
        "logging_steps": 5,
        "save_strategy": "steps",
        "save_steps": 15,
        "save_total_limit": 2,
        "seed": seed,
        "data_seed": seed,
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

    trainer = SFTTrainer(
        model=model,
        args=SFTConfig(**sft_kwargs),
        train_dataset=train_ds,
        processing_class=tokenizer,
        peft_config=peft_config,
    )
    if not use_bf16:
        _cast_trainable_to_fp32(trainer.model)

    torch.cuda.reset_peak_memory_stats()
    t0 = time.perf_counter()
    ckpts = sorted(out_dir.glob("checkpoint-*"), key=lambda p: int(p.name.split("-")[-1]) if p.name.split("-")[-1].isdigit() else -1)
    resume_ckpt = str(ckpts[-1]) if ckpts else None
    if resume_ckpt:
        print(f"[resume] Resuming SFT from disk checkpoint: {resume_ckpt}", flush=True)
    result = trainer.train(resume_from_checkpoint=resume_ckpt)
    elapsed = time.perf_counter() - t0
    peak_vram_mib = torch.cuda.max_memory_allocated() / (1024 * 1024)

    trainer.save_model(str(out_dir))
    tokenizer.save_pretrained(str(out_dir))
    import shutil as _shutil
    for _ck in out_dir.glob("checkpoint-*"):
        _shutil.rmtree(_ck, ignore_errors=True)
    (out_dir / "tds_stage_meta.json").write_text(
        json.dumps({"base_model": base_model, "init_adapter": None, "method": "SFT", "seed": seed, "qlora_4bit": qlora_4bit}, indent=2),
        encoding="utf-8",
    )

    log_history = [h for h in trainer.state.log_history if "loss" in h]
    summary = {
        "run_name": run_name,
        "base_model": base_model,
        "method": "SFT",
        "seed": seed,
        "dataset": dataset_path.name,
        "n_rows": len(rows),
        "epochs": epochs,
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


def train_rpo_dpo(
    *,
    run_name: str,
    base_model: str,
    dataset_path: Path,
    init_adapter_dir: Path,
    epochs: int = 2,
    lr: float = 3e-5,
    beta: float = 0.1,
    sft_weight: float = 0.2,
    loss_mode: str = "sigmoid",
    qlora_4bit: bool = False,
    max_length: int = 1024,
    batch_size: int = 1,
    grad_accum: int = 8,
    seed: int = 42,
) -> dict[str, Any]:
    import torch
    from datasets import Dataset
    from peft import LoraConfig
    from trl import DPOConfig, DPOTrainer

    rows = _load_jsonl(dataset_path)
    out_dir = MODELS_DIR / run_name
    out_dir.mkdir(parents=True, exist_ok=True)

    model, tokenizer, has_cuda, use_bf16 = _load_model_and_tokenizer(base_model, init_adapter_dir=init_adapter_dir, qlora_4bit=qlora_4bit)
    supports_sys = _supports_system_role(tokenizer)

    formatted = [
        {
            "prompt": _make_prompt_msgs(r["prompt"], supports_sys, r.get("system_prompt") or TEACHER_SYSTEM_PROMPT_EN),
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

    loss_types = [loss_mode, "sft"] if sft_weight > 0 else [loss_mode]
    loss_weights = [1.0, float(sft_weight)] if sft_weight > 0 else [1.0]

    dpo_params = inspect.signature(DPOConfig.__init__).parameters
    dpo_kwargs: dict[str, Any] = {
        "output_dir": str(out_dir),
        "beta": beta,
        "loss_type": loss_types,
        "loss_weights": loss_weights,
        "learning_rate": lr,
        "num_train_epochs": epochs,
        "per_device_train_batch_size": batch_size,
        "gradient_accumulation_steps": grad_accum,
        "max_length": max_length,
        "optim": "adamw_torch",
        "bf16": use_bf16,
        "fp16": has_cuda and not use_bf16,
        "logging_steps": 5,
        "save_strategy": "steps",
        "save_steps": 15,
        "save_total_limit": 2,
        "seed": seed,
        "data_seed": seed,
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

    trainer = DPOTrainer(
        model=model,
        ref_model=None,
        args=DPOConfig(**dpo_kwargs),
        train_dataset=train_ds,
        processing_class=tokenizer,
        peft_config=peft_config,
    )
    if not use_bf16:
        _cast_trainable_to_fp32(trainer.model)

    torch.cuda.reset_peak_memory_stats()
    t0 = time.perf_counter()
    ckpts = sorted(out_dir.glob("checkpoint-*"), key=lambda p: int(p.name.split("-")[-1]) if p.name.split("-")[-1].isdigit() else -1)
    resume_ckpt = str(ckpts[-1]) if ckpts else None
    if resume_ckpt:
        print(f"[resume] Resuming SFT from disk checkpoint: {resume_ckpt}", flush=True)
    result = trainer.train(resume_from_checkpoint=resume_ckpt)
    elapsed = time.perf_counter() - t0
    peak_vram_mib = torch.cuda.max_memory_allocated() / (1024 * 1024)

    trainer.save_model(str(out_dir))
    tokenizer.save_pretrained(str(out_dir))
    import shutil as _shutil
    for _ck in out_dir.glob("checkpoint-*"):
        _shutil.rmtree(_ck, ignore_errors=True)
    method_label = "TokenNorm-KL-Exec-RPO-DPO" if loss_mode == "sigmoid_norm" else "Iterative-piSFT-Exec-RPO-DPO"
    (out_dir / "tds_stage_meta.json").write_text(
        json.dumps(
            {
                "base_model": base_model,
                "init_adapter": init_adapter_dir.name,
                "method": method_label,
                "seed": seed,
                "loss_type": loss_types,
                "loss_weights": loss_weights,
                "qlora_4bit": qlora_4bit,
            },
            indent=2,
        ),
        encoding="utf-8",
    )

    log_history = [h for h in trainer.state.log_history if "loss" in h]
    first = log_history[0] if log_history else {}
    last = log_history[-1] if log_history else {}
    summary = {
        "run_name": run_name,
        "base_model": base_model,
        "method": method_label,
        "init_adapter": init_adapter_dir.name,
        "seed": seed,
        "dataset": dataset_path.name,
        "n_rows": len(rows),
        "epochs": epochs,
        "lr": lr,
        "beta": beta,
        "loss_type": loss_types,
        "loss_weights": loss_weights,
        "qlora_4bit": qlora_4bit,
        "global_step": int(result.global_step),
        "train_loss": round(float(result.training_loss), 4),
        "first_loss": round(float(first.get("loss", 0.0)), 4),
        "last_loss": round(float(last.get("loss", 0.0)), 4),
        "first_logps_chosen": round(float(first.get("logps/chosen", 0.0)), 2),
        "first_logps_rejected": round(float(first.get("logps/rejected", 0.0)), 2),
        "last_logps_chosen": round(float(last.get("logps/chosen", 0.0)), 2),
        "last_logps_rejected": round(float(last.get("logps/rejected", 0.0)), 2),
        "first_reward_margin": round(float(first.get("rewards/margins", 0.0)), 4),
        "last_reward_margin": round(float(last.get("rewards/margins", 0.0)), 4),
        "last_reward_acc": round(float(last.get("rewards/accuracies", 0.0)), 4),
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
    parser.add_argument("--kind", choices=("sft", "rpo_dpo"), required=True)
    parser.add_argument("--run-name", required=True)
    parser.add_argument("--base-model", default="Qwen/Qwen2.5-Coder-1.5B-Instruct")
    parser.add_argument("--dataset", required=True)
    parser.add_argument("--init-adapter", default="")
    parser.add_argument("--epochs", type=int, default=2)
    parser.add_argument("--lr", type=float, default=3e-5)
    parser.add_argument("--beta", type=float, default=0.1)
    parser.add_argument("--sft-weight", type=float, default=0.2)
    parser.add_argument("--loss-mode", choices=("sigmoid", "sigmoid_norm"), default="sigmoid")
    parser.add_argument("--qlora-4bit", action="store_true")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    log_path = RESULTS_DIR / "training_runs_v2.json"
    runs: dict[str, Any] = json.loads(log_path.read_text(encoding="utf-8")) if log_path.exists() else {}

    ds_path = DATA_DIR / args.dataset
    if args.kind == "sft":
        info = train_sft(
            run_name=args.run_name,
            base_model=args.base_model,
            dataset_path=ds_path,
            epochs=args.epochs,
            lr=args.lr,
            seed=args.seed,
            qlora_4bit=args.qlora_4bit,
        )
    else:
        if not args.init_adapter:
            raise ValueError("--init-adapter is required for rpo_dpo")
        info = train_rpo_dpo(
            run_name=args.run_name,
            base_model=args.base_model,
            dataset_path=ds_path,
            init_adapter_dir=MODELS_DIR / args.init_adapter,
            epochs=args.epochs,
            lr=args.lr,
            beta=args.beta,
            sft_weight=args.sft_weight,
            loss_mode=args.loss_mode,
            qlora_4bit=args.qlora_4bit,
            seed=args.seed,
        )

    print(f"[{args.run_name}] DONE:", json.dumps(info, indent=2), flush=True)
    runs[args.run_name] = info
    log_path.write_text(json.dumps(runs, indent=2), encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
