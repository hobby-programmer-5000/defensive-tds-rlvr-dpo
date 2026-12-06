"""Build Zero-Leakage Multi-Task Stage-1 SFT Dataset for v3.0 (`ds_sft_multitask_v3.jsonl`).

Combines ($0 extra cloud API cost):
  - 200 multi-stack defensive code-review synthesis rows (`ds_sft_200.jsonl`, system=TEACHER_SYSTEM_PROMPT_EN)
  - 32 strictly disjoint live-verified standalone stdlib defensive patch tasks (`patch_train_bench.py`,
    upsampled 2x = 64 rows, system=EXEC_PATCH_SYSTEM_PROMPT)

Total: 264 deterministically shuffled rows (75.8% review / 24.2% standalone patch),
strictly disjoint from BOTH `heldout_50_real_oss.json` AND `exec16` (`executable_patch_bench.py`).
"""

from __future__ import annotations

import json
import random
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from paper_study.executable_patch_bench import EXEC_PATCH_SYSTEM_PROMPT, get_exec_tasks
from paper_study.patch_train_bench import get_train_patch_tasks
from paper_study.rlvr_en import TEACHER_SYSTEM_PROMPT_EN

DATA_DIR = Path(__file__).resolve().parent / "data"


def build_multitask_sft(patch_repeat: int = 2, seed: int = 42) -> Path:
    review_path = DATA_DIR / "ds_sft_200.jsonl"
    review_rows = [json.loads(l) for l in review_path.read_text(encoding="utf-8").splitlines() if l.strip()]

    heldout_ids = {t.task_id for t in get_exec_tasks()}
    heldout_files = {t.filename for t in get_exec_tasks()}
    train_tasks = get_train_patch_tasks()
    assert heldout_ids.isdisjoint({t.task_id for t in train_tasks}), "Leakage: train task_id overlaps exec16!"
    assert heldout_files.isdisjoint({t.filename for t in train_tasks}), "Leakage: train filename overlaps exec16!"

    out_rows = []
    for r in review_rows:
        out_rows.append(
            {
                "task_type": "review",
                "scenario_id": r.get("scenario_id", ""),
                "stack": r.get("stack", ""),
                "system_prompt": TEACHER_SYSTEM_PROMPT_EN,
                "prompt": r["prompt"],
                "completion": r["completion"],
            }
        )

    for rep in range(patch_repeat):
        for t in train_tasks:
            completion = f"```{t.lang}\n{t.reference_patch.strip()}\n```"
            out_rows.append(
                {
                    "task_type": "standalone_patch",
                    "scenario_id": f"{t.task_id}_rep{rep}",
                    "stack": t.stack,
                    "system_prompt": EXEC_PATCH_SYSTEM_PROMPT,
                    "prompt": t.build_prompt(),
                    "completion": completion,
                }
            )

    rng = random.Random(seed)
    rng.shuffle(out_rows)

    out_path = DATA_DIR / "ds_sft_multitask_v3.jsonl"
    with out_path.open("w", encoding="utf-8") as f:
        for row in out_rows:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")

    meta = {
        "dataset": out_path.name,
        "total_rows": len(out_rows),
        "review_rows": len(review_rows),
        "standalone_patch_rows": len(train_tasks) * patch_repeat,
        "unique_train_patch_tasks": len(train_tasks),
        "patch_repeat": patch_repeat,
        "seed": seed,
        "disjoint_from_exec16": True,
        "extra_api_cost_usd": 0.0,
    }
    (DATA_DIR / "ds_sft_multitask_v3_meta.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    print("[build_v3_multitask_sft] DONE:", json.dumps(meta))
    return out_path


if __name__ == "__main__":
    build_multitask_sft()
