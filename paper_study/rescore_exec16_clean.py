"""Zero-Cost ($0) Hardened Re-Scorer for All Saved exec16_*.jsonl Outputs (v3.0 Harness).

Re-executes every model's already-generated patch code under the hardened v3.0 harness
(UTF-8 subprocess decoding, 90s Go/Rust timeouts, pre-warmed build caches) so zero Windows
cold-start timeouts distort any tier comparison.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from paper_study.eval_v2_all import _run_exec_task_safe, _summarize_exec16
from paper_study.executable_patch_bench import extract_code_from_output, get_exec_tasks, prewarm_toolchains

RESULTS_V2_DIR = Path(__file__).resolve().parent / "results_v2"
RESULTS_V3_DIR = Path(__file__).resolve().parent / "results_v3"


def rescore_all(in_dir: Path = RESULTS_V2_DIR, out_dir: Path = RESULTS_V3_DIR) -> dict[str, Any]:
    out_dir.mkdir(parents=True, exist_ok=True)
    prewarm_toolchains()
    tasks = {t.task_id: t for t in get_exec_tasks()}
    summary: dict[str, Any] = {}

    for jf in sorted(in_dir.glob("exec16_*.jsonl")):
        tag = jf.stem.removeprefix("exec16_")
        old_rows = [json.loads(l) for l in jf.read_text(encoding="utf-8").splitlines() if l.strip()]
        if not old_rows:
            continue
        new_rows: list[dict[str, Any]] = []
        changed = []
        for r in old_rows:
            tid = r["task_id"]
            task = tasks[tid]
            code = extract_code_from_output(r["response"])
            res = _run_exec_task_safe(task, code)
            nr = dict(r)
            if nr.get("exec_pass") != res["exec_pass"] or nr.get("compile_pass") != res["compile_pass"]:
                changed.append((tid, f"{nr.get('exec_pass')}->{res['exec_pass']}"))
            nr["compile_pass"] = res["compile_pass"]
            nr["exec_pass"] = res["exec_pass"]
            nr["error"] = res["error"]
            new_rows.append(nr)

        (out_dir / jf.name).write_text("\n".join(json.dumps(x, ensure_ascii=False) for x in new_rows) + "\n", encoding="utf-8")
        old_meta_p = in_dir / f"exec16_{tag}_meta.json"
        extra: dict[str, Any] = {}
        if old_meta_p.exists():
            om = json.loads(old_meta_p.read_text(encoding="utf-8"))
            for k in ("profile", "model", "base_model", "adapter", "stage_cost_usd", "wall_time_s"):
                if k in om:
                    extra[k] = om[k]
        extra["rescored_v3_harness"] = True
        extra["changed_tasks"] = changed
        meta = _summarize_exec16(tag, new_rows, extra)
        (out_dir / f"exec16_{tag}_meta.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
        summary[tag] = {
            "compile_passed": meta["compile_passed"],
            "exec_passed": meta["exec_passed"],
            "compile_pass_at_1": meta["compile_pass_at_1"],
            "exec_pass_at_1": meta["exec_pass_at_1"],
            "changed": changed,
        }
        flag = f"  CHANGED={changed}" if changed else ""
        print(f"  {tag:34s} | compile={meta['compile_passed']:2d}/16 ({meta['compile_pass_at_1']*100:5.1f}%) | exec={meta['exec_passed']:2d}/16 ({meta['exec_pass_at_1']*100:5.1f}%){flag}", flush=True)

    (out_dir / "exec16_rescored_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    return summary


if __name__ == "__main__":
    rescore_all()
