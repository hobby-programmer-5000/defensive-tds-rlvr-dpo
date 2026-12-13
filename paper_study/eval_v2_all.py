"""Unified v2.0 Evaluator for ALL Local Models (Qwen 1.5B, DeepSeek 1.3B, Ollama 7B) & Google Hosted Gemini APIs.

Evaluates every model on TWO complementary, zero-leakage benchmarks:
  1. `oss50` (`paper_study/data/heldout_50_real_oss.json`):
       - 50/50 100% real public GitHub repositories across 8 web stacks with unique commit SHAs.
       - Scores EVERY review with BOTH:
           (a) Deterministic RLVR (`score_rlvr_en`)
           (b) Real 5-language native compiler/parser verification (`verify_review_code_blocks`:
               Python ast/compile, Node v24 stripTypeScriptTypes, javac, gofmt -e, rustc --edition 2021)
  2. `exec16` (`paper_study/executable_patch_bench.py`):
       - 16 runnable multi-stack security-patch tasks (8 stacks x 2) executed LIVE via
         `pytest`, `node --test`, `javac`+`java`, `go test`, and `rustc --test`.
       - Records `compile_pass_at_1` and `exec_pass_at_1` (pre-verified invariant: vuln=0/16, ref=16/16).

Outputs saved cleanly to `paper_study/results_v2/` with incremental JSONL resume support.
"""

from __future__ import annotations

import argparse
import gc
import json
import subprocess
import sys
import tempfile
import threading
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from decimal import Decimal
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from paper_study.exec_verifier import verify_review_code_blocks
from paper_study.executable_patch_bench import (
    EXEC_PATCH_SYSTEM_PROMPT,
    ExecTask,
    extract_code_from_output,
    get_exec_tasks,
    run_single_exec_task,
    scrubbed_child_env,
)
from paper_study.rlvr_en import TEACHER_SYSTEM_PROMPT_EN, score_rlvr_en

DATA_DIR = Path(__file__).resolve().parent / "data"
MODELS_DIR = Path(__file__).resolve().parent / "models"
RESULTS_V2_DIR = Path(__file__).resolve().parent / "results_v2"
VENV_PY = ROOT / ".venv" / "Scripts" / "python.exe"


def _run_exec_task_safe(task: ExecTask, candidate_code: str) -> dict[str, Any]:
    """Run live native compiler + security/functional test suite, always using .venv Python for pytest."""
    if task.lang != "python" or not VENV_PY.exists():
        return run_single_exec_task(task, candidate_code)
    env = scrubbed_child_env()
    with tempfile.TemporaryDirectory(prefix=f"tds_exec_{task.task_id}_", ignore_cleanup_errors=True) as td:
        d = Path(td)
        (d / task.filename).write_text(candidate_code, encoding="utf-8")
        (d / task.test_filename).write_text(task.test_code, encoding="utf-8")
        try:
            c = subprocess.run([str(VENV_PY), "-m", "py_compile", str(d / task.filename)], env=env, capture_output=True, text=True, encoding="utf-8", errors="replace", timeout=30)
            if c.returncode != 0:
                return {"task_id": task.task_id, "stack": task.stack, "compile_pass": False, "exec_pass": False, "error": c.stderr.strip()[:200]}
            r = subprocess.run([str(VENV_PY), "-m", "pytest", "-q", str(d / task.test_filename)], cwd=str(d), env=env, capture_output=True, text=True, encoding="utf-8", errors="replace", timeout=45)
            return {
                "task_id": task.task_id,
                "stack": task.stack,
                "compile_pass": True,
                "exec_pass": r.returncode == 0,
                "error": "" if r.returncode == 0 else (r.stdout + r.stderr).strip()[-240:],
            }
        except subprocess.TimeoutExpired as exc:
            return {"task_id": task.task_id, "stack": task.stack, "compile_pass": True, "exec_pass": False, "error": f"TimeoutExpired: {exc}"[:200]}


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


def _format_chat(tokenizer: Any, system_prompt: str, user_prompt: str, supports_sys: bool) -> str:
    if supports_sys:
        msgs = [{"role": "system", "content": system_prompt}, {"role": "user", "content": user_prompt}]
    else:
        msgs = [{"role": "user", "content": f"{system_prompt}\n\n{user_prompt}"}]
    return tokenizer.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)


def _load_local_model(base_model: str, adapter_dir: Path | None, *, qlora_4bit: bool = False):
    import torch
    from peft import PeftModel
    from transformers import AutoModelForCausalLM, AutoTokenizer

    effective_base = base_model
    init_adapter_name: str | None = None
    if adapter_dir is not None:
        meta_p = adapter_dir / "tds_stage_meta.json"
        if meta_p.exists():
            sm = json.loads(meta_p.read_text(encoding="utf-8"))
            if sm.get("base_model"):
                effective_base = str(sm["base_model"])
            init_adapter_name = sm.get("init_adapter")
            if sm.get("qlora_4bit"):
                qlora_4bit = True

    print(f"[eval_v2] Loading base={effective_base} adapter={adapter_dir.name if adapter_dir else 'BASE'} init={init_adapter_name} 4bit={qlora_4bit}", flush=True)
    tokenizer = AutoTokenizer.from_pretrained(effective_base)
    tokenizer.padding_side = "left"
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    if qlora_4bit:
        from transformers import BitsAndBytesConfig

        qcfg = BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_quant_type="nf4",
            bnb_4bit_compute_dtype=torch.float16,
            bnb_4bit_use_double_quant=True,
        )
        model = AutoModelForCausalLM.from_pretrained(effective_base, quantization_config=qcfg, device_map={"": 0})
        if init_adapter_name:
            init_dir = MODELS_DIR / init_adapter_name
            print(f"[eval_v2:4bit] Merging Stage-1 adapter {init_dir.name}...", flush=True)
            model = PeftModel.from_pretrained(model, str(init_dir)).merge_and_unload()
        if adapter_dir is not None:
            print(f"[eval_v2:4bit] Attaching final adapter {adapter_dir.name}...", flush=True)
            model = PeftModel.from_pretrained(model, str(adapter_dir))
    else:
        model = AutoModelForCausalLM.from_pretrained(
            effective_base,
            dtype=torch.float16,
            device_map="cuda:0",
        )
        if init_adapter_name:
            init_dir = MODELS_DIR / init_adapter_name
            print(f"[eval_v2] Merging Stage-1 adapter {init_dir.name}...", flush=True)
            model = PeftModel.from_pretrained(model, str(init_dir)).merge_and_unload()
        if adapter_dir is not None:
            print(f"[eval_v2] Merging final adapter {adapter_dir.name}...", flush=True)
            model = PeftModel.from_pretrained(model, str(adapter_dir)).merge_and_unload()
    model.eval()
    return model, tokenizer, effective_base


def _local_generate_batch(
    model: Any,
    tokenizer: Any,
    prompts: list[str],
    system_prompt: str,
    *,
    batch_size: int = 8,
    max_new_tokens: int = 640,
) -> tuple[list[tuple[str, int, int, float]], float]:
    import torch

    supports_sys = _supports_system_role(tokenizer)
    torch.cuda.reset_peak_memory_stats()
    outputs: list[tuple[str, int, int, float]] = []

    for start in range(0, len(prompts), batch_size):
        batch = prompts[start : start + batch_size]
        texts = [_format_chat(tokenizer, system_prompt, p, supports_sys) for p in batch]
        enc = tokenizer(
            texts,
            return_tensors="pt",
            padding=True,
            truncation=True,
            max_length=1280,
        ).to(model.device)
        input_len = int(enc["input_ids"].shape[1])

        t0 = time.perf_counter()
        with torch.inference_mode():
            out_ids = model.generate(
                **enc,
                max_new_tokens=max_new_tokens,
                do_sample=False,
                pad_token_id=tokenizer.pad_token_id,
                eos_token_id=tokenizer.eos_token_id,
            )
        dt = (time.perf_counter() - t0) / len(batch)

        for i in range(len(batch)):
            gen_slice = out_ids[i, input_len:]
            tok_list = gen_slice.tolist()
            if tokenizer.eos_token_id in tok_list:
                n_out = tok_list.index(tokenizer.eos_token_id) + 1
            else:
                n_out = int((gen_slice != tokenizer.pad_token_id).sum().item())
            p_tok = int(enc["attention_mask"][i].sum().item())
            resp = tokenizer.decode(gen_slice[:n_out], skip_special_tokens=True).strip()
            outputs.append((resp, p_tok, n_out, round(dt, 3)))

    peak_mb = torch.cuda.max_memory_allocated() / (1024 * 1024)
    return outputs, round(peak_mb, 1)


def _summarize_oss50(tag: str, rows: list[dict[str, Any]], extra: dict[str, Any]) -> dict[str, Any]:
    n = max(1, len(rows))
    valid_compile_rows = [r for r in rows if r["exec_audit"]["checked_blocks"] > 0]
    total_checked = sum(r["exec_audit"]["checked_blocks"] for r in rows)
    total_valid = sum(r["exec_audit"]["valid_blocks"] for r in rows)
    return {
        "model_tag": tag,
        "n_scenarios": len(rows),
        "mean_rlvr": round(sum(r["rlvr"]["total_score"] for r in rows) / n, 4),
        "mean_high_recall": round(sum(r["rlvr"]["high_fact_recall"] for r in rows) / n, 4),
        "mean_fact_recall": round(sum(r["rlvr"]["fact_recall"] for r in rows) / n, 4),
        "mean_loc_grounding": round(sum(r["rlvr"]["location_grounding"] for r in rows) / n, 4),
        "stack_consistency_rate": round(sum(1 for r in rows if r["rlvr"]["stack_consistent"]) / n, 4),
        "cross_stack_rate": round(sum(1 for r in rows if r["rlvr"]["cross_stack_hallucination"]) / n, 4),
        "truncation_rate": round(sum(1 for r in rows if r["rlvr"]["truncated"]) / n, 4),
        "perfect_rlvr_count": sum(1 for r in rows if r["rlvr"]["total_score"] >= 0.9999),
        "mean_code_validity_rate": round(sum(r["exec_audit"]["code_validity_rate"] for r in rows) / n, 4),
        "block_level_compile_rate": round(total_valid / max(1, total_checked), 4),
        "total_code_blocks_checked": total_checked,
        "total_code_blocks_valid": total_valid,
        "reviews_with_code_blocks": len(valid_compile_rows),
        "all_blocks_valid_reviews": sum(1 for r in rows if r["exec_audit"]["checked_blocks"] > 0 and r["exec_audit"]["code_validity_rate"] >= 1.0),
        "mean_output_tokens": round(sum(r.get("output_tokens", 0) for r in rows) / n, 1),
        "mean_elapsed_s": round(sum(r.get("elapsed_s", 0.0) for r in rows) / n, 3),
        **extra,
    }


def _summarize_exec16(tag: str, rows: list[dict[str, Any]], extra: dict[str, Any]) -> dict[str, Any]:
    n = max(1, len(rows))
    c_pass = sum(1 for r in rows if r["compile_pass"])
    e_pass = sum(1 for r in rows if r["exec_pass"])
    by_stack: dict[str, dict[str, int]] = {}
    for r in rows:
        st = r["stack"]
        by_stack.setdefault(st, {"n": 0, "compile": 0, "exec": 0})
        by_stack[st]["n"] += 1
        by_stack[st]["compile"] += int(bool(r["compile_pass"]))
        by_stack[st]["exec"] += int(bool(r["exec_pass"]))
    return {
        "model_tag": tag,
        "n_tasks": len(rows),
        "compile_passed": c_pass,
        "exec_passed": e_pass,
        "compile_pass_at_1": round(c_pass / n, 4),
        "exec_pass_at_1": round(e_pass / n, 4),
        "by_stack": by_stack,
        **extra,
    }


def eval_local_target(
    tag: str,
    base_model: str,
    adapter_name: str,
    suites: list[str],
    *,
    batch_size: int = 8,
    max_new_tokens: int = 640,
    suffix: str = "",
    qlora_4bit: bool = False,
) -> None:
    import torch

    RESULTS_V2_DIR.mkdir(parents=True, exist_ok=True)
    run_tag = f"{tag}{suffix}"
    need_oss50 = ("oss50" in suites) and not (RESULTS_V2_DIR / f"oss50_{run_tag}_meta.json").exists()
    need_exec16 = ("exec16" in suites) and not (RESULTS_V2_DIR / f"exec16_{run_tag}_meta.json").exists()
    if not need_oss50 and not need_exec16:
        print(f"[cache-hit] Both requested suites already cached on disk for {run_tag}; skipping.", flush=True)
        return

    adapter_dir = (MODELS_DIR / adapter_name) if adapter_name else None
    model, tokenizer, eff_base = _load_local_model(base_model, adapter_dir, qlora_4bit=qlora_4bit)

    if need_oss50:
        heldout = json.loads((DATA_DIR / "heldout_50_real_oss.json").read_text(encoding="utf-8"))
        out_p = RESULTS_V2_DIR / f"oss50_{run_tag}.jsonl"
        done_map: dict[str, dict[str, Any]] = {}
        if out_p.exists():
            for line in out_p.read_text(encoding="utf-8").splitlines():
                if line.strip():
                    obj = json.loads(line)
                    done_map[obj["scenario_id"]] = obj
        todo = [s for s in heldout if s["scenario_id"] not in done_map]
        t0 = time.perf_counter()
        peak_mb = 0.0
        with out_p.open("a", encoding="utf-8") as fout:
            for start in range(0, len(todo), batch_size):
                chunk = todo[start : start + batch_size]
                gens, c_peak = _local_generate_batch(
                    model,
                    tokenizer,
                    [s["prompt"] for s in chunk],
                    TEACHER_SYSTEM_PROMPT_EN,
                    batch_size=len(chunk),
                    max_new_tokens=max_new_tokens,
                )
                peak_mb = max(peak_mb, c_peak)
                for s, (resp, p_tok, o_tok, dt) in zip(chunk, gens, strict=True):
                    rlvr = score_rlvr_en(resp, s)
                    ex = verify_review_code_blocks(resp, s["stack"])
                    row = {
                        "scenario_id": s["scenario_id"],
                        "stack": s["stack"],
                        "repo": s["repo"],
                        "commit_sha": s["commit_sha"],
                        "is_real_oss": True,
                        "model_tag": run_tag,
                        "response": resp,
                        "prompt_tokens": p_tok,
                        "output_tokens": o_tok,
                        "elapsed_s": dt,
                        "rlvr": rlvr.to_dict(),
                        "exec_audit": ex.to_dict(),
                    }
                    fout.write(json.dumps(row, ensure_ascii=False) + "\n")
                    fout.flush()
                    done_map[s["scenario_id"]] = row
                print(f"  [oss50:{run_tag}] cached {len(done_map)}/{len(heldout)} ({time.perf_counter() - t0:.1f}s)", flush=True)
        rows = [done_map[s["scenario_id"]] for s in heldout if s["scenario_id"] in done_map]
        meta = _summarize_oss50(
            run_tag,
            rows,
            {
                "base_model": eff_base,
                "adapter": adapter_name or "BASE",
                "max_new_tokens": max_new_tokens,
                "wall_time_s": round(time.perf_counter() - t0, 2),
                "peak_vram_mib": peak_mb,
            },
        )
        (RESULTS_V2_DIR / f"oss50_{run_tag}_meta.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
        print(f"[oss50:{run_tag}]", json.dumps(meta), flush=True)

    if need_exec16:
        tasks = get_exec_tasks()
        t0 = time.perf_counter()
        gens, peak_mb = _local_generate_batch(
            model,
            tokenizer,
            [t.build_prompt() for t in tasks],
            EXEC_PATCH_SYSTEM_PROMPT,
            batch_size=min(batch_size, 8),
            max_new_tokens=640,
        )
        rows = []
        for task, (resp, p_tok, o_tok, dt) in zip(tasks, gens, strict=True):
            code = extract_code_from_output(resp)
            res = _run_exec_task_safe(task, code)
            rows.append(
                {
                    "task_id": task.task_id,
                    "stack": task.stack,
                    "lang": task.lang,
                    "rule_id": task.rule_id,
                    "model_tag": run_tag,
                    "compile_pass": res["compile_pass"],
                    "exec_pass": res["exec_pass"],
                    "error": res["error"],
                    "output_tokens": o_tok,
                    "elapsed_s": dt,
                    "response": resp,
                }
            )
        out_p = RESULTS_V2_DIR / f"exec16_{run_tag}.jsonl"
        with out_p.open("w", encoding="utf-8") as f:
            for r in rows:
                f.write(json.dumps(r, ensure_ascii=False) + "\n")
        meta = _summarize_exec16(
            run_tag,
            rows,
            {"base_model": eff_base, "adapter": adapter_name or "BASE", "wall_time_s": round(time.perf_counter() - t0, 2), "peak_vram_mib": peak_mb},
        )
        (RESULTS_V2_DIR / f"exec16_{run_tag}_meta.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
        print(f"[exec16:{run_tag}]", json.dumps(meta), flush=True)

    del model
    gc.collect()
    torch.cuda.empty_cache()


def eval_ollama_target(
    tag: str,
    model_name: str,
    suites: list[str],
    *,
    max_new_tokens: int = 640,
    base_url: str = "http://127.0.0.1:11434/v1",
) -> None:
    import httpx

    RESULTS_V2_DIR.mkdir(parents=True, exist_ok=True)

    def _call(sys_p: str, usr_p: str, max_t: int) -> tuple[str, int, int, float]:
        t0 = time.perf_counter()
        with httpx.Client(timeout=180.0) as client:
            resp = client.post(
                f"{base_url.rstrip('/')}/chat/completions",
                headers={"Authorization": "Bearer ollama"},
                json={
                    "model": model_name,
                    "messages": [{"role": "system", "content": sys_p}, {"role": "user", "content": usr_p}],
                    "temperature": 0.0,
                    "max_tokens": max_t,
                },
            )
            resp.raise_for_status()
            data = resp.json()
        dt = time.perf_counter() - t0
        txt = str(data["choices"][0]["message"]["content"]).strip()
        u = data.get("usage") or {}
        return txt, int(u.get("prompt_tokens") or 0), int(u.get("completion_tokens") or 0), round(dt, 3)

    if "oss50" in suites:
        heldout = json.loads((DATA_DIR / "heldout_50_real_oss.json").read_text(encoding="utf-8"))
        out_p = RESULTS_V2_DIR / f"oss50_{tag}.jsonl"
        done: dict[str, dict[str, Any]] = {}
        if out_p.exists():
            for l in out_p.read_text(encoding="utf-8").splitlines():
                if l.strip():
                    o = json.loads(l)
                    done[o["scenario_id"]] = o
        t0 = time.perf_counter()
        with out_p.open("a", encoding="utf-8") as fout:
            for idx, s in enumerate(heldout, 1):
                if s["scenario_id"] in done:
                    continue
                resp, p_tok, o_tok, dt = _call(TEACHER_SYSTEM_PROMPT_EN, s["prompt"], max_new_tokens)
                rlvr = score_rlvr_en(resp, s)
                ex = verify_review_code_blocks(resp, s["stack"])
                row = {
                    "scenario_id": s["scenario_id"],
                    "stack": s["stack"],
                    "repo": s["repo"],
                    "commit_sha": s["commit_sha"],
                    "is_real_oss": True,
                    "model_tag": tag,
                    "response": resp,
                    "prompt_tokens": p_tok,
                    "output_tokens": o_tok,
                    "elapsed_s": dt,
                    "rlvr": rlvr.to_dict(),
                    "exec_audit": ex.to_dict(),
                }
                fout.write(json.dumps(row, ensure_ascii=False) + "\n")
                fout.flush()
                done[s["scenario_id"]] = row
                if idx % 10 == 0 or idx == len(heldout):
                    print(f"[oss50:{tag}] {len(done)}/{len(heldout)} last_rlvr={rlvr.total_score:.4f} compile={ex.code_validity_rate:.2f}", flush=True)
        rows = [done[s["scenario_id"]] for s in heldout]
        meta = _summarize_oss50(tag, rows, {"model": model_name, "max_new_tokens": max_new_tokens, "wall_time_s": round(time.perf_counter() - t0, 2)})
        (RESULTS_V2_DIR / f"oss50_{tag}_meta.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
        print(f"[oss50:{tag}] DONE:", json.dumps(meta), flush=True)

    if "exec16" in suites:
        tasks = get_exec_tasks()
        out_p = RESULTS_V2_DIR / f"exec16_{tag}.jsonl"
        rows = []
        t0 = time.perf_counter()
        for task in tasks:
            resp, p_tok, o_tok, dt = _call(EXEC_PATCH_SYSTEM_PROMPT, task.build_prompt(), 640)
            res = _run_exec_task_safe(task, extract_code_from_output(resp))
            rows.append(
                {
                    "task_id": task.task_id,
                    "stack": task.stack,
                    "lang": task.lang,
                    "rule_id": task.rule_id,
                    "model_tag": tag,
                    "compile_pass": res["compile_pass"],
                    "exec_pass": res["exec_pass"],
                    "error": res["error"],
                    "output_tokens": o_tok,
                    "elapsed_s": dt,
                    "response": resp,
                }
            )
        with out_p.open("w", encoding="utf-8") as f:
            for r in rows:
                f.write(json.dumps(r, ensure_ascii=False) + "\n")
        meta = _summarize_exec16(tag, rows, {"model": model_name, "wall_time_s": round(time.perf_counter() - t0, 2)})
        (RESULTS_V2_DIR / f"exec16_{tag}_meta.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
        print(f"[exec16:{tag}] DONE:", json.dumps(meta), flush=True)

    try:
        httpx.post("http://127.0.0.1:11434/api/generate", json={"model": model_name, "keep_alive": 0}, timeout=15.0)
    except Exception:
        pass


def eval_gemini_target(
    tag: str,
    profile_key: str,
    suites: list[str],
    *,
    budget_usd: str = "5.00",
    workers: int = 3,
) -> None:
    from paper_study.build_study_datasets import LEDGER_PATH, BudgetLedger, _invoke_with_retry
    from reviewer.providers import load_model_registry

    RESULTS_V2_DIR.mkdir(parents=True, exist_ok=True)
    _, profiles = load_model_registry()
    profile = profiles[profile_key]
    ledger = BudgetLedger(LEDGER_PATH, Decimal(budget_usd))
    is_free = (profile.billing == "free")

    if "oss50" in suites:
        heldout = json.loads((DATA_DIR / "heldout_50_real_oss.json").read_text(encoding="utf-8"))
        out_p = RESULTS_V2_DIR / f"oss50_{tag}.jsonl"
        done: dict[str, dict[str, Any]] = {}
        if out_p.exists():
            for l in out_p.read_text(encoding="utf-8").splitlines():
                if l.strip():
                    o = json.loads(l)
                    done[o["scenario_id"]] = o
        todo = [s for s in heldout if s["scenario_id"] not in done]
        print(f"[oss50:{tag}] profile={profile_key} ({profile.model}) todo={len(todo)}/{len(heldout)} spent=${ledger.spent()}", flush=True)
        write_lock = threading.Lock()
        t0 = time.perf_counter()

        def _do_one(s: dict[str, Any]) -> None:
            if not is_free and not ledger.can_spend(Decimal("0.03")):
                raise RuntimeError(f"Budget cap ${budget_usd} reached (spent=${ledger.spent()})")
            res = _invoke_with_retry(profile, s["prompt"], TEACHER_SYSTEM_PROMPT_EN)
            ledger.record(f"v2_oss50_{tag}", res)
            rlvr = score_rlvr_en(res.text, s)
            ex = verify_review_code_blocks(res.text, s["stack"])
            row = {
                "scenario_id": s["scenario_id"],
                "stack": s["stack"],
                "repo": s["repo"],
                "commit_sha": s["commit_sha"],
                "is_real_oss": True,
                "model_tag": tag,
                "response": res.text,
                "prompt_tokens": res.input_tokens,
                "output_tokens": res.output_tokens,
                "thinking_tokens": res.thinking_tokens,
                "cost_usd": float(res.estimated_cost_usd or 0.0),
                "elapsed_s": round(res.elapsed_s, 3),
                "rlvr": rlvr.to_dict(),
                "exec_audit": ex.to_dict(),
            }
            with write_lock:
                with out_p.open("a", encoding="utf-8") as fout:
                    fout.write(json.dumps(row, ensure_ascii=False) + "\n")
                done[s["scenario_id"]] = row
                if len(done) % 10 == 0 or len(done) == len(heldout):
                    print(f"[oss50:{tag}] {len(done)}/{len(heldout)} | spent=${ledger.spent()}", flush=True)

        if todo:
            max_w = 1 if is_free else workers
            with ThreadPoolExecutor(max_workers=max_w) as ex_pool:
                futs = [ex_pool.submit(_do_one, s) for s in todo]
                for fut in as_completed(futs):
                    fut.result()

        rows = [done[s["scenario_id"]] for s in heldout if s["scenario_id"] in done]
        meta = _summarize_oss50(
            tag,
            rows,
            {
                "profile": profile_key,
                "model": profile.model,
                "billing": profile.billing,
                "wall_time_s": round(time.perf_counter() - t0, 2),
                "stage_cost_usd": round(sum(float(r.get("cost_usd", 0.0)) for r in rows), 6),
                "cumulative_api_usd": float(ledger.spent()),
            },
        )
        (RESULTS_V2_DIR / f"oss50_{tag}_meta.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
        print(f"[oss50:{tag}] DONE:", json.dumps(meta), flush=True)

    if "exec16" in suites:
        tasks = get_exec_tasks()
        out_p = RESULTS_V2_DIR / f"exec16_{tag}.jsonl"
        done_e: dict[str, dict[str, Any]] = {}
        if out_p.exists():
            for l in out_p.read_text(encoding="utf-8").splitlines():
                if l.strip():
                    o = json.loads(l)
                    done_e[o["task_id"]] = o
        todo_e = [t for t in tasks if t.task_id not in done_e]
        t0 = time.perf_counter()
        with out_p.open("a", encoding="utf-8") as fout:
            for task in todo_e:
                if not is_free and not ledger.can_spend(Decimal("0.03")):
                    raise RuntimeError(f"Budget cap ${budget_usd} reached")
                res = _invoke_with_retry(profile, task.build_prompt(), EXEC_PATCH_SYSTEM_PROMPT)
                ledger.record(f"v2_exec16_{tag}", res)
                er = _run_exec_task_safe(task, extract_code_from_output(res.text))
                row = {
                    "task_id": task.task_id,
                    "stack": task.stack,
                    "lang": task.lang,
                    "rule_id": task.rule_id,
                    "model_tag": tag,
                    "compile_pass": er["compile_pass"],
                    "exec_pass": er["exec_pass"],
                    "error": er["error"],
                    "output_tokens": res.output_tokens,
                    "cost_usd": float(res.estimated_cost_usd or 0.0),
                    "elapsed_s": round(res.elapsed_s, 3),
                    "response": res.text,
                }
                fout.write(json.dumps(row, ensure_ascii=False) + "\n")
                fout.flush()
                done_e[task.task_id] = row
        rows = [done_e[t.task_id] for t in tasks if t.task_id in done_e]
        meta = _summarize_exec16(
            tag,
            rows,
            {
                "profile": profile_key,
                "model": profile.model,
                "wall_time_s": round(time.perf_counter() - t0, 2),
                "stage_cost_usd": round(sum(float(r.get("cost_usd", 0.0)) for r in rows), 6),
                "cumulative_api_usd": float(ledger.spent()),
            },
        )
        (RESULTS_V2_DIR / f"exec16_{tag}_meta.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
        print(f"[exec16:{tag}] DONE:", json.dumps(meta), flush=True)


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--kind", choices=("local", "ollama", "gemini"), required=True)
    parser.add_argument("--tag", required=True)
    parser.add_argument("--base-model", default="Qwen/Qwen2.5-Coder-1.5B-Instruct")
    parser.add_argument("--adapter", default="")
    parser.add_argument("--ollama-model", default="qwen2.5:7b-instruct")
    parser.add_argument("--gemini-profile", default="gemini_38_flash")
    parser.add_argument("--suites", nargs="+", default=["oss50", "exec16"])
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--max-new-tokens", type=int, default=640)
    parser.add_argument("--suffix", default="")
    parser.add_argument("--budget-usd", default="5.00")
    parser.add_argument("--workers", type=int, default=3)
    parser.add_argument("--qlora-4bit", action="store_true")
    args = parser.parse_args()

    if args.kind == "local":
        eval_local_target(
            args.tag,
            args.base_model,
            args.adapter,
            args.suites,
            batch_size=args.batch_size,
            max_new_tokens=args.max_new_tokens,
            suffix=args.suffix,
            qlora_4bit=args.qlora_4bit,
        )
    elif args.kind == "ollama":
        eval_ollama_target(args.tag, args.ollama_model, args.suites, max_new_tokens=args.max_new_tokens)
    elif args.kind == "gemini":
        eval_gemini_target(args.tag, args.gemini_profile, args.suites, budget_usd=args.budget_usd, workers=args.workers)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
