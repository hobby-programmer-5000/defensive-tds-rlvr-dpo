"""Vendor-agnostic QLoRA + DPO trainer for Defensive TDS secure code review models.

Hardware presets:
  - 8gb  : Qwen/Qwen2.5-Coder-1.5B-Instruct (4-bit NF4 QLoRA, fp16/bf16 auto, fits local RTX 2070 8GB)
  - 24gb : Qwen/Qwen2.5-Coder-7B-Instruct   (4-bit NF4 QLoRA, full 7B fine-tuning for rented 24GB GPU)

Supports `--dry-run` to validate JSONL schema, quality-tier filtering, and sequence length stats
with zero GPU or ML package dependencies.
"""

from __future__ import annotations

import argparse
import json
import sys
from collections import Counter
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
DEFAULT_DATASET = ROOT / "reports" / "rlaif" / "dpo_dataset.jsonl"
DEFAULT_OUTPUT_DIR = ROOT / "models" / "defensive-tds-dpo-lora"


@dataclass(frozen=True)
class HardwarePreset:
    name: str
    base_model: str
    max_length: int
    max_prompt_length: int
    per_device_train_batch_size: int
    gradient_accumulation_steps: int
    lora_r: int
    lora_alpha: int
    lora_dropout: float
    num_train_epochs: int
    learning_rate: float
    beta: float
    optim: str
    notes: str


PRESETS: dict[str, HardwarePreset] = {
    "8gb": HardwarePreset(
        name="8gb",
        base_model="Qwen/Qwen2.5-Coder-1.5B-Instruct",
        max_length=1024,
        max_prompt_length=512,
        per_device_train_batch_size=1,
        gradient_accumulation_steps=8,
        lora_r=8,
        lora_alpha=16,
        lora_dropout=0.05,
        num_train_epochs=3,
        learning_rate=5e-5,
        beta=0.1,
        optim="paged_adamw_8bit",
        notes="Fits 8GB VRAM (e.g., RTX 2070 Max-Q) with 4-bit NF4 QLoRA + gradient checkpointing.",
    ),
    "24gb": HardwarePreset(
        name="24gb",
        base_model="Qwen/Qwen2.5-Coder-7B-Instruct",
        max_length=2048,
        max_prompt_length=1024,
        per_device_train_batch_size=2,
        gradient_accumulation_steps=4,
        lora_r=16,
        lora_alpha=32,
        lora_dropout=0.05,
        num_train_epochs=3,
        learning_rate=5e-5,
        beta=0.1,
        optim="paged_adamw_8bit",
        notes="Designed for 24GB VRAM rented GPU (RTX 3090/4090/L4/A10G) with 4-bit NF4 QLoRA.",
    ),
}


def load_and_validate_dataset(
    dataset_path: Path,
    *,
    gold_only: bool = False,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Load TRL-compatible DPO JSONL, validate schema, and compute diagnostics."""
    if not dataset_path.exists():
        raise FileNotFoundError(f"DPO dataset not found: {dataset_path}")

    raw_rows: list[dict[str, Any]] = []
    tier_counts: Counter[str] = Counter()
    stack_counts: Counter[str] = Counter()
    errors: list[str] = []

    for line_no, raw_line in enumerate(dataset_path.read_text(encoding="utf-8").splitlines(), start=1):
        line = raw_line.strip()
        if not line:
            continue
        try:
            obj = json.loads(line)
        except json.JSONDecodeError as exc:
            errors.append(f"Line {line_no}: invalid JSON ({exc})")
            continue

        for key in ("prompt", "chosen", "rejected"):
            val = obj.get(key)
            if not isinstance(val, str) or not val.strip():
                errors.append(f"Line {line_no}: missing or empty string field '{key}'")

        if (
            isinstance(obj.get("chosen"), str)
            and isinstance(obj.get("rejected"), str)
            and obj["chosen"].strip() == obj["rejected"].strip()
        ):
            errors.append(f"Line {line_no}: 'chosen' and 'rejected' are identical")

        meta = obj.get("metadata") or {}
        tier = str(meta.get("quality_tier", "unknown"))
        stack = str(meta.get("stack", "unknown"))
        tier_counts[tier] += 1
        stack_counts[stack] += 1
        raw_rows.append(obj)

    if errors:
        raise ValueError("Dataset schema validation failed:\n  - " + "\n  - ".join(errors[:10]))

    selected = (
        [r for r in raw_rows if str((r.get("metadata") or {}).get("quality_tier", "")) == "gold"]
        if gold_only
        else raw_rows
    )
    if not selected:
        raise ValueError(
            f"No usable DPO rows found in {dataset_path} (total={len(raw_rows)}, gold_only={gold_only})."
        )

    prompt_lens = [len(r["prompt"]) for r in selected]
    chosen_lens = [len(r["chosen"]) for r in selected]
    rejected_lens = [len(r["rejected"]) for r in selected]
    margins = [
        float(meta["rlvr_chosen_score"]) - float(meta["rlvr_rejected_score"])
        for r in selected
        if isinstance((meta := r.get("metadata") or {}).get("rlvr_chosen_score"), (int, float))
        and isinstance(meta.get("rlvr_rejected_score"), (int, float))
    ]

    # Rough mixed Korean + code token estimate (~2.5 chars/token conservative upper estimate)
    est_max_prompt_tok = int(round(max(prompt_lens) / 2.5))
    est_max_total_tok = int(round(max(p + max(c, r) for p, c, r in zip(prompt_lens, chosen_lens, rejected_lens)) / 2.5))

    stats = {
        "dataset_path": str(dataset_path),
        "total_rows": len(raw_rows),
        "rows_selected": len(selected),
        "gold_only": gold_only,
        "quality_tiers": dict(tier_counts),
        "stacks": dict(stack_counts),
        "avg_prompt_chars": round(sum(prompt_lens) / len(selected), 1),
        "avg_chosen_chars": round(sum(chosen_lens) / len(selected), 1),
        "avg_rejected_chars": round(sum(rejected_lens) / len(selected), 1),
        "est_max_prompt_tokens": est_max_prompt_tok,
        "est_max_total_tokens": est_max_total_tok,
        "avg_rlvr_margin": round(sum(margins) / len(margins), 4) if margins else None,
    }
    return selected, stats


def build_effective_config(
    preset_name: str,
    *,
    model_override: str | None = None,
    epochs_override: int | None = None,
    beta_override: float | None = None,
) -> dict[str, Any]:
    if preset_name not in PRESETS:
        raise ValueError(f"Unknown preset '{preset_name}'. Choose from: {sorted(PRESETS)}")
    cfg = asdict(PRESETS[preset_name])
    if model_override:
        cfg["base_model"] = model_override
    if epochs_override is not None:
        cfg["num_train_epochs"] = epochs_override
    if beta_override is not None:
        cfg["beta"] = beta_override
    return cfg


def run_dry_run(
    dataset_path: Path,
    *,
    preset_name: str = "8gb",
    output_dir: Path = DEFAULT_OUTPUT_DIR,
    model_override: str | None = None,
    gold_only: bool = False,
    epochs_override: int | None = None,
    beta_override: float | None = None,
) -> dict[str, Any]:
    """Validate dataset & preset compatibility without requiring GPU ML packages."""
    _, stats = load_and_validate_dataset(dataset_path, gold_only=gold_only)
    cfg = build_effective_config(
        preset_name,
        model_override=model_override,
        epochs_override=epochs_override,
        beta_override=beta_override,
    )
    warnings: list[str] = []
    if stats["est_max_prompt_tokens"] > cfg["max_prompt_length"]:
        warnings.append(
            f"Estimated max prompt tokens (~{stats['est_max_prompt_tokens']}) exceeds "
            f"preset max_prompt_length ({cfg['max_prompt_length']}); prompts may be truncated."
        )
    if stats["est_max_total_tokens"] > cfg["max_length"]:
        warnings.append(
            f"Estimated max sequence tokens (~{stats['est_max_total_tokens']}) exceeds "
            f"preset max_length ({cfg['max_length']}); consider --preset 24gb for full reviews."
        )
    if stats["rows_selected"] < 50:
        warnings.append(
            f"Pilot dataset has {stats['rows_selected']} pairs (good for pipeline smoke test; "
            "scale to 200-500+ pairs before production DPO weight deployment)."
        )

    return {
        "mode": "dry_run",
        "validated": True,
        "output_dir": str(output_dir),
        "preset_config": cfg,
        "dataset_stats": stats,
        "warnings": warnings,
    }


def run_dpo_training(
    dataset_path: Path,
    *,
    preset_name: str = "8gb",
    output_dir: Path = DEFAULT_OUTPUT_DIR,
    model_override: str | None = None,
    gold_only: bool = False,
    epochs_override: int | None = None,
    beta_override: float | None = None,
) -> dict[str, Any]:
    """Execute QLoRA + DPO fine-tuning via transformers/peft/trl (requires CUDA GPU)."""
    rows, stats = load_and_validate_dataset(dataset_path, gold_only=gold_only)
    cfg = build_effective_config(
        preset_name,
        model_override=model_override,
        epochs_override=epochs_override,
        beta_override=beta_override,
    )

    try:
        import inspect
        import torch
        from datasets import Dataset
        from peft import LoraConfig
        from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig
        from trl import DPOConfig, DPOTrainer
    except ImportError as exc:
        raise RuntimeError(
            f"Missing ML training dependency ({exc}). Install GPU training stack first:\n"
            "  uv pip install torch transformers peft trl datasets bitsandbytes accelerate"
        ) from exc

    # Native bf16 requires Ampere+ (compute capability >= 8.0); Turing (7.5, e.g. RTX 2070) uses fp16.
    has_cuda = bool(torch.cuda.is_available())
    major = torch.cuda.get_device_capability(0)[0] if has_cuda else 0
    use_bf16 = bool(has_cuda and major >= 8 and torch.cuda.is_bf16_supported())
    compute_dtype = torch.bfloat16 if use_bf16 else torch.float16

    bnb_config = BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_quant_type="nf4",
        bnb_4bit_use_double_quant=True,
        bnb_4bit_compute_dtype=compute_dtype,
    )

    tokenizer = AutoTokenizer.from_pretrained(cfg["base_model"])
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    model = AutoModelForCausalLM.from_pretrained(
        cfg["base_model"],
        quantization_config=bnb_config,
        dtype=compute_dtype,
        device_map="auto",
    )
    model.config.use_cache = False

    peft_config = LoraConfig(
        r=cfg["lora_r"],
        lora_alpha=cfg["lora_alpha"],
        lora_dropout=cfg["lora_dropout"],
        bias="none",
        task_type="CAUSAL_LM",
        target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"],
    )

    if getattr(tokenizer, "chat_template", None):
        from rlaif.hybrid_judge import TEACHER_REVIEW_SYSTEM_PROMPT

        formatted_rows = [
            {
                "prompt": [
                    {"role": "system", "content": TEACHER_REVIEW_SYSTEM_PROMPT},
                    {"role": "user", "content": r["prompt"]},
                ],
                "chosen": [{"role": "assistant", "content": r["chosen"]}],
                "rejected": [{"role": "assistant", "content": r["rejected"]}],
            }
            for r in rows
        ]
    else:
        formatted_rows = [
            {"prompt": r["prompt"], "chosen": r["chosen"], "rejected": r["rejected"]}
            for r in rows
        ]
    train_dataset = Dataset.from_list(formatted_rows)

    output_dir.mkdir(parents=True, exist_ok=True)
    dpo_params = inspect.signature(DPOConfig.__init__).parameters
    dpo_kwargs: dict[str, Any] = {
        "output_dir": str(output_dir),
        "beta": cfg["beta"],
        "learning_rate": cfg["learning_rate"],
        "num_train_epochs": cfg["num_train_epochs"],
        "per_device_train_batch_size": cfg["per_device_train_batch_size"],
        "gradient_accumulation_steps": cfg["gradient_accumulation_steps"],
        "max_length": cfg["max_length"],
        "optim": cfg["optim"],
        "bf16": use_bf16,
        "fp16": has_cuda and not use_bf16,
        "logging_steps": 1,
        "save_strategy": "epoch",
        "report_to": "none",
    }
    if "activation_checkpointing" in dpo_params:
        dpo_kwargs["activation_checkpointing"] = True
        dpo_kwargs["activation_checkpointing_kwargs"] = {"use_reentrant": False}
    else:
        dpo_kwargs["gradient_checkpointing"] = True
        dpo_kwargs["gradient_checkpointing_kwargs"] = {"use_reentrant": False}
    if "max_prompt_length" in dpo_params:
        dpo_kwargs["max_prompt_length"] = cfg["max_prompt_length"]

    dpo_args = DPOConfig(**dpo_kwargs)

    trainer = DPOTrainer(
        model=model,
        ref_model=None,
        args=dpo_args,
        train_dataset=train_dataset,
        processing_class=tokenizer,
        peft_config=peft_config,
    )
    # TRL 1.19+ casts QLoRA trainable params to bf16 unconditionally; restore fp32 master weights
    # on Turing/pre-Ampere fp16 GPUs so PyTorch GradScaler unscaling succeeds cleanly.
    if not use_bf16:
        for param in trainer.model.parameters():
            if param.requires_grad and param.dtype != torch.float32:
                param.data = param.data.to(torch.float32)

    train_output = trainer.train()
    trainer.save_model(str(output_dir))
    tokenizer.save_pretrained(str(output_dir))

    manifest = {
        "mode": "trained",
        "completed_at_utc": datetime.now(timezone.utc).isoformat(),
        "output_dir": str(output_dir),
        "precision": "bf16" if use_bf16 else "fp16",
        "preset_config": cfg,
        "dataset_stats": stats,
        "train_loss": float(train_output.training_loss),
        "global_step": int(train_output.global_step),
    }
    (output_dir / "training_manifest.json").write_text(
        json.dumps(manifest, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    return manifest


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="QLoRA + DPO trainer for Defensive TDS RLAIF datasets.")
    parser.add_argument("--dataset", type=Path, default=DEFAULT_DATASET, help="Path to DPO JSONL dataset.")
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR, help="Adapter output directory.")
    parser.add_argument("--preset", choices=("8gb", "24gb"), default="8gb", help="Hardware VRAM preset.")
    parser.add_argument("--model", type=str, default=None, help="Optional HF base model ID override.")
    parser.add_argument("--gold-only", action="store_true", help="Train only on RLVR+RLAIF agreement ('gold') rows.")
    parser.add_argument("--epochs", type=int, default=None, help="Optional epoch count override.")
    parser.add_argument("--beta", type=float, default=None, help="Optional DPO beta override.")
    parser.add_argument("--dry-run", action="store_true", help="Validate JSONL & preset without GPU training.")
    args = parser.parse_args(argv)

    if args.dry_run:
        report = run_dry_run(
            args.dataset,
            preset_name=args.preset,
            output_dir=args.output_dir,
            model_override=args.model,
            gold_only=args.gold_only,
            epochs_override=args.epochs,
            beta_override=args.beta,
        )
        print(json.dumps(report, indent=2, ensure_ascii=False))
        return 0

    try:
        manifest = run_dpo_training(
            args.dataset,
            preset_name=args.preset,
            output_dir=args.output_dir,
            model_override=args.model,
            gold_only=args.gold_only,
            epochs_override=args.epochs,
            beta_override=args.beta,
        )
    except RuntimeError as exc:
        print(f"[ERROR] {exc}", file=sys.stderr)
        return 2

    print(json.dumps(manifest, indent=2, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
