"""CPU-only unit tests for v3.0 Dual-LoRA Patch-Only SFT & Live-Execution RPO dataset builder."""

from __future__ import annotations

import json
from pathlib import Path

from paper_study.build_v3_patch_only import (
    assert_zero_leakage,
    build_patch_only_sft_dataset,
    extract_patch_preference_pairs,
)
from paper_study.executable_patch_bench import EXEC_PATCH_SYSTEM_PROMPT, get_exec_tasks
from paper_study.patch_train_bench import get_train_patch_tasks


def test_patch_train_and_exec16_zero_leakage() -> None:
    stats = assert_zero_leakage(get_train_patch_tasks(), get_exec_tasks())
    assert stats["n_train_tasks"] == 32
    assert stats["n_heldout_tasks"] == 16
    assert stats["n_train_symbols"] >= 32
    assert stats["n_heldout_symbols"] >= 16


def test_build_patch_only_sft_dataset_schema(tmp_path: Path) -> None:
    out_p = tmp_path / "ds_sft_patch_only_test.jsonl"
    result_p = build_patch_only_sft_dataset(patch_repeat=2, seed=42, out_path=out_p)
    assert result_p == out_p

    rows = [json.loads(line) for line in out_p.read_text(encoding="utf-8").splitlines() if line.strip()]
    assert len(rows) == 64
    assert all(r["task_type"] == "standalone_patch" for r in rows)
    assert all(r["system_prompt"] == EXEC_PATCH_SYSTEM_PROMPT for r in rows)
    assert all(r["completion"].startswith("```") and r["completion"].endswith("```") for r in rows)

    meta = json.loads((tmp_path / "ds_sft_patch_only_test_meta.json").read_text(encoding="utf-8"))
    assert meta["patch_token_share_pct"] == 100.0
    assert meta["disjoint_from_exec16"] is True
    assert meta["extra_api_cost_usd"] == 0.0


def test_extract_patch_preference_pairs_prioritizes_compile_failures() -> None:
    tasks = get_train_patch_tasks()[:3]
    t_mixed, t_zero, t_allpass = tasks

    done_pat = {
        t_mixed.task_id: {
            "prompt": t_mixed.build_prompt(),
            "reference_completion": f"```{t_mixed.lang}\n{t_mixed.reference_patch.strip()}\n```",
            "candidates": [
                {"text": "pass_long_code_block_12345", "output_tokens": 90, "compile_pass": True, "exec_pass": True},
                {"text": "pass_short", "output_tokens": 40, "compile_pass": True, "exec_pass": True},
                {"text": "fail_logic", "output_tokens": 50, "compile_pass": True, "exec_pass": False},
                {"text": "fail_compile_import", "output_tokens": 70, "compile_pass": False, "exec_pass": False},
                {"text": "fail_compile_import", "output_tokens": 70, "compile_pass": False, "exec_pass": False},
            ],
        },
        t_zero.task_id: {
            "prompt": t_zero.build_prompt(),
            "reference_completion": f"```{t_zero.lang}\n{t_zero.reference_patch.strip()}\n```",
            "candidates": [
                {"text": "bad_logic", "output_tokens": 50, "compile_pass": True, "exec_pass": False},
                {"text": "bad_import", "output_tokens": 80, "compile_pass": False, "exec_pass": False},
            ],
        },
        t_allpass.task_id: {
            "prompt": t_allpass.build_prompt(),
            "reference_completion": f"```{t_allpass.lang}\n{t_allpass.reference_patch.strip()}\n```",
            "candidates": [
                {"text": "ok1", "output_tokens": 40, "compile_pass": True, "exec_pass": True},
            ],
        },
    }

    pairs, stats = extract_patch_preference_pairs(tasks, done_pat, max_pairs_per_task=2, seed=42)
    assert stats["pure_selfplay_patch_pairs"] == 2
    assert stats["sft_ref_vs_onpolicy_patch_pairs"] == 1
    assert stats["tasks_any_pass"] == 2
    assert stats["tasks_all_pass"] == 1

    mixed_pairs = [p for p in pairs if p["scenario_id"].startswith(t_mixed.task_id)]
    assert len(mixed_pairs) == 2
    # Compile failure must be prioritized as first rejected pair (p0), and deduplicated
    p0 = next(p for p in mixed_pairs if p["scenario_id"].endswith("_p0"))
    p1 = next(p for p in mixed_pairs if p["scenario_id"].endswith("_p1"))
    assert p0["chosen"] == "pass_short"
    assert p0["rejected"] == "fail_compile_import"
    assert p0["rejected_compile_pass"] is False
    assert p1["rejected"] == "fail_logic"

    zero_pairs = [p for p in pairs if p["scenario_id"].startswith(t_zero.task_id)]
    assert len(zero_pairs) == 1
    assert zero_pairs[0]["source"] == "sft_ref_vs_onpolicy_fail_patch"
    assert zero_pairs[0]["rejected"] == "bad_import"
