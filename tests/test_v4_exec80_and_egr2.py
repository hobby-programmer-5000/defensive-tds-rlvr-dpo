"""Unit tests for v4.0.0 `exec80` disjointness, representative execution invariants, and EGR-2 helpers."""

from __future__ import annotations

from paper_study.eval_v4_exec80 import (
    _summarize_exec80,
    build_egr2_repair_prompt,
    scrub_temp_paths,
)
from paper_study.exec80_bench import get_exec80_tasks, verify_exec80_disjointness
from paper_study.executable_patch_bench import run_single_exec_task


def test_exec80_counts_and_zero_overlap_with_train32() -> None:
    info = verify_exec80_disjointness()
    assert info["n_exec80"] == 80
    assert info["n_train32"] == 32
    assert info["id_overlap"] == 0
    assert info["filename_overlap"] == 0
    assert info["symbol_overlap"] == 0
    assert all(cnt == 10 for cnt in info["stack_counts"].values())


def test_exec80_representative_live_invariants() -> None:
    by_id = {t.task_id: t for t in get_exec80_tasks()}
    for tid in ("exec_17_fastapi_hmac_timing", "exec_31_django_xml_entity", "exec_41_express_proto_pollution"):
        task = by_id[tid]
        rv = run_single_exec_task(task, task.vulnerable_code)
        rr = run_single_exec_task(task, task.reference_patch)
        assert rv["exec_pass"] is False, f"{tid} vulnerable code should fail"
        assert rr["exec_pass"] is True, f"{tid} reference patch failed: {rr['error']}"


def test_egr2_prompt_scrubs_temp_paths_and_summary_metrics() -> None:
    task = get_exec80_tasks()[0]
    raw_err = r'File "C:\Users\secretuser\AppData\Local\Temp\tds_exec_exec_01_abcd\repo.py", line 4: SyntaxError'
    cleaned = scrub_temp_paths(raw_err)
    assert "secretuser" not in cleaned
    assert "<WORKDIR>/repo.py" in cleaned

    prompt = build_egr2_repair_prompt(task, task.vulnerable_code, compile_pass=False, raw_error=raw_err)
    assert "COMPILE / SYNTAX ERROR" in prompt
    assert "secretuser" not in prompt

    rows = [
        {"stack": "fastapi", "compile_pass": True, "exec_pass": True, "turn1_compile_pass": True, "turn1_exec_pass": True, "turn2_triggered": False, "repaired_by_egr2": False},
        {"stack": "fastapi", "compile_pass": True, "exec_pass": True, "turn1_compile_pass": False, "turn1_exec_pass": False, "turn2_triggered": True, "repaired_by_egr2": True},
        {"stack": "django", "compile_pass": True, "exec_pass": True, "turn1_compile_pass": True, "turn1_exec_pass": False, "turn2_triggered": True, "repaired_by_egr2": True},
        {"stack": "django", "compile_pass": True, "exec_pass": False, "turn1_compile_pass": True, "turn1_exec_pass": False, "turn2_triggered": True, "repaired_by_egr2": False},
    ]
    summary = _summarize_exec80("M0_egr2", rows, {}, egr2=True)
    assert summary["turn1_exec_passed"] == 1
    assert summary["exec_passed"] == 3
    assert summary["repaired_by_egr2"] == 2
    assert summary["repaired_from_compile_err"] == 1
    assert summary["repaired_from_test_err"] == 1
    assert summary["egr2_gain_pp"] == 50.0
