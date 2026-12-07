"""80-Task Live Runnable Multi-Stack Security Patch `Execution Pass@1` Suite (`exec80`, 8 Stacks x 10 Tasks).

v4.0.0 Statistical-Power Expansion:
  - Expands `exec16` (8 stacks x 2 tasks) by 5x to **80 live runnable tasks** (8 stacks x 10 tasks),
    narrowing binomial 95% CI half-width from ±24 pp (N=16) down to ±10.9 pp (N=80):
      * Python (`pytest`)       x 30 tasks (FastAPI x10, Django x10, Flask x10)
      * Node.js (`node --test`) x 20 tasks (Express/NestJS x10, Next.js x10)
      * Java (`javac`+`java`)   x 10 tasks (Spring Boot x10)
      * Go (`go test`)          x 10 tasks (Go Web x10)
      * Rust (`rustc --test`)   x 10 tasks (Rust Web x10)
  - Programmatic Zero-Leakage Guarantee:
      * 0 shared task_ids, 0 shared filenames, 0 shared top-level symbols with `patch_train_bench.py` (32 tasks).
  - Self-test Invariant:
      * Starter vulnerable code MUST FAIL security tests (`0/80` pass).
      * Reference defensive patch MUST PASS both security and functional tests (`80/80` pass).
"""

from __future__ import annotations

import re
import sys
from collections import Counter
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from paper_study.exec80_tasks_compiled import get_exec80_compiled_tasks
from paper_study.exec80_tasks_js import get_exec80_js_tasks
from paper_study.exec80_tasks_py import get_exec80_python_tasks
from paper_study.executable_patch_bench import (
    ExecTask,
    get_exec_tasks,
    prewarm_toolchains,
    run_single_exec_task,
)
from paper_study.patch_train_bench import get_train_patch_tasks

_SYM_RE = re.compile(r"\b(?:def|function|class|func|fn)\s+([A-Za-z_][A-Za-z0-9_]*)")


def _extract_symbols(code: str) -> set[str]:
    return set(_SYM_RE.findall(code))


def get_exec80_tasks() -> list[ExecTask]:
    """Return all 80 runnable tasks (16 original `exec16` + 64 new disjoint v4.0 tasks)."""
    tasks = list(get_exec_tasks()) + get_exec80_python_tasks() + get_exec80_js_tasks() + get_exec80_compiled_tasks()
    return tasks


def verify_exec80_disjointness() -> dict[str, Any]:
    """Programmatically verify 0% overlap between `exec80` (80 tasks) and `patch_train_bench` (32 tasks)."""
    ex80 = get_exec80_tasks()
    train32 = get_train_patch_tasks()

    ex_ids = [t.task_id for t in ex80]
    assert len(ex80) == 80, f"Expected 80 tasks, got {len(ex80)}"
    assert len(set(ex_ids)) == 80, "Duplicate task_id inside exec80"

    stack_counts = Counter(t.stack for t in ex80)
    expected_stacks = {"fastapi", "django", "flask", "express_nestjs", "nextjs", "spring_boot", "go_web", "rust_web"}
    assert set(stack_counts.keys()) == expected_stacks, f"Unexpected stacks: {dict(stack_counts)}"
    for st, cnt in stack_counts.items():
        assert cnt == 10, f"Expected 10 tasks for stack {st}, got {cnt}"

    id_overlap = set(ex_ids) & {t.task_id for t in train32}
    file_overlap = {t.filename for t in ex80} & {t.filename for t in train32}
    ex_syms = set().union(*(_extract_symbols(t.vulnerable_code) for t in ex80))
    tr_syms = set().union(*(_extract_symbols(t.vulnerable_code) for t in train32))
    sym_overlap = ex_syms & tr_syms

    assert not id_overlap, f"Task ID overlap with patch_train_bench: {id_overlap}"
    assert not file_overlap, f"Filename overlap with patch_train_bench: {file_overlap}"
    assert not sym_overlap, f"Symbol overlap with patch_train_bench: {sym_overlap}"

    return {
        "n_exec80": len(ex80),
        "n_train32": len(train32),
        "stack_counts": dict(stack_counts),
        "id_overlap": 0,
        "filename_overlap": 0,
        "symbol_overlap": 0,
    }


def verify_exec80_invariants(verbose: bool = True) -> dict[str, Any]:
    """Assert 0% overlap with train32, 0/80 vulnerable pass, and 80/80 reference pass."""
    disjoint = verify_exec80_disjointness()
    prewarm_toolchains()
    tasks = get_exec80_tasks()
    vuln_pass = 0
    ref_pass = 0
    details = []
    for idx, t in enumerate(tasks, 1):
        rv = run_single_exec_task(t, t.vulnerable_code)
        rr = run_single_exec_task(t, t.reference_patch)
        if rv["exec_pass"]:
            vuln_pass += 1
        if rr["exec_pass"]:
            ref_pass += 1
        details.append(
            {
                "task_id": t.task_id,
                "stack": t.stack,
                "lang": t.lang,
                "vuln_pass": rv["exec_pass"],
                "ref_pass": rr["exec_pass"],
                "ref_err": rr["error"],
            }
        )
        if verbose:
            status = "OK" if (not rv["exec_pass"] and rr["exec_pass"]) else "FAIL"
            print(
                f"  [{idx:02d}/80] {t.task_id:34s} | {status:4s} | vuln={str(rv['exec_pass']):5s} | ref={str(rr['exec_pass']):5s} {rr['error'][:80]}",
                flush=True,
            )
    assert vuln_pass == 0, f"Expected 0/80 vulnerable pass, got {vuln_pass}"
    assert ref_pass == 80, f"Expected 80/80 reference pass, got {ref_pass}"
    return {
        **disjoint,
        "vuln_pass": vuln_pass,
        "ref_pass": ref_pass,
        "details": details,
    }


if __name__ == "__main__":
    res = verify_exec80_invariants(verbose=True)
    print(
        f"\n[exec80_bench] INVARIANT PASS: vuln={res['vuln_pass']}/80, ref={res['ref_pass']}/80, "
        f"overlap(id/file/sym)={res['id_overlap']}/{res['filename_overlap']}/{res['symbol_overlap']}!"
    )
