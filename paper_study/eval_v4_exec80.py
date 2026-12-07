"""v4.0.0 Unified Evaluator for `exec80` (8 Stacks x 10 Tasks) + `EGR-2` (Execution-Guided 2-Turn Compiler Self-Repair).

Supports:
  - Local HF/PEFT models (fp16 for 1.3B-1.5B, 4-bit NF4 QLoRA for 3B models on 8 GB GPU)
  - Local Ollama models (`qwen2.5:7b-instruct`)
  - Hosted Google Gemini API tiers (`gemma4_26b_free`, `gemini_38_flash`, `gemini_hydrogen`, `gemini_neon`)
  - Optional `--egr2` mode: on Turn-1 failures, feeds the exact scrubbed native compiler/test diagnostic
    back to the SAME loaded model (0 MB extra VRAM, $0 API) for a bounded 2nd repair turn, logging
    Turn-1 Pass@1, Turn-2 EGR-2 Pass@1, paired McNemar recovery counts, and compile-vs-test repair breakdown.
  - Strictly resumable incremental JSONL storage under `paper_study/results_v4/`.
"""

from __future__ import annotations

import argparse
import gc
import json
import re
import sys
import time
from decimal import Decimal
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from paper_study.eval_v2_all import (
    _format_chat,
    _run_exec_task_safe,
    _supports_system_role,
)
from paper_study.exec80_bench import get_exec80_tasks
from paper_study.executable_patch_bench import (
    EXEC_PATCH_SYSTEM_PROMPT,
    ExecTask,
    extract_code_from_output,
    prewarm_toolchains,
)

MODELS_DIR = Path(__file__).resolve().parent / "models"
RESULTS_V4_DIR = Path(__file__).resolve().parent / "results_v4"

_TEMP_PATH_RE = re.compile(r"[A-Za-z]:\\[^\s'\"]*?tds_exec_[^\s'\"]*?[\\/]", re.IGNORECASE)

EGR2_SYSTEM_PROMPT = """You are a senior defensive application security engineer fixing a failed security patch.
Your previous patched file failed either compilation/parsing or the automated security/functional test suite.
Read the exact compiler/test diagnostic carefully and output a corrected, complete drop-in patched version of the file inside a single fenced code block.
Strict Rules:
1. Preserve all exact function names, class names, signatures, and exports.
2. Fix BOTH the reported compiler/test failure AND the original security vulnerability using stdlib-only defensive code.
3. Strictly defensive: never include exploit payloads.
4. Output ONLY the complete corrected file inside a single fenced code block.
"""


def scrub_temp_paths(text: str) -> str:
    """Remove absolute host temporary directory paths from compiler/test diagnostics."""
    return _TEMP_PATH_RE.sub("<WORKDIR>/", text or "").strip()


def build_egr2_repair_prompt(task: ExecTask, turn1_code: str, compile_pass: bool, raw_error: str) -> str:
    stage = "TEST / SECURITY ASSERTION FAILURE" if compile_pass else "COMPILE / SYNTAX ERROR"
    diag = scrub_temp_paths(raw_error)[-450:] or "Assertion or compiler error (no stderr)."
    return (
        f"Stack: `{task.stack}` | Rule: `{task.rule_id}` | File: `{task.filename}`\n"
        f"Original Security Requirement: {task.finding_message}\n\n"
        f"Your previous attempt for `{task.filename}`:\n```{task.lang}\n{turn1_code.strip()}\n```\n\n"
        f"Native Toolchain Diagnostic ({stage}):\n```text\n{diag}\n```\n\n"
        f"Return ONLY the complete fixed `{task.filename}` inside a single ```{task.lang} code block."
    )


def _load_local_model_v4(base_model: str, adapter_dir: Path | None, *, load_in_4bit: bool = False):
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
                load_in_4bit = True

    print(
        f"[eval_v4] Loading base={effective_base} adapter={adapter_dir.name if adapter_dir else 'BASE'} "
        f"init={init_adapter_name} 4bit={load_in_4bit}",
        flush=True,
    )
    tokenizer = AutoTokenizer.from_pretrained(effective_base)
    tokenizer.padding_side = "left"
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    if load_in_4bit:
        from transformers import BitsAndBytesConfig

        qcfg = BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_quant_type="nf4",
            bnb_4bit_compute_dtype=torch.float16,
            bnb_4bit_use_double_quant=True,
        )
        model = AutoModelForCausalLM.from_pretrained(
            effective_base,
            quantization_config=qcfg,
            device_map={"": 0},
        )
        # For 4-bit QLoRA adapters, attach via PeftModel without dequantizing base weights into fp16.
        if init_adapter_name:
            model = PeftModel.from_pretrained(model, str(MODELS_DIR / init_adapter_name))
            model = model.merge_and_unload()
        if adapter_dir is not None:
            model = PeftModel.from_pretrained(model, str(adapter_dir))
    else:
        model = AutoModelForCausalLM.from_pretrained(
            effective_base,
            dtype=torch.float16,
            device_map="cuda:0",
        )
        if init_adapter_name:
            model = PeftModel.from_pretrained(model, str(MODELS_DIR / init_adapter_name)).merge_and_unload()
        if adapter_dir is not None:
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
            max_length=1536,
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


def _summarize_exec80(tag: str, rows: list[dict[str, Any]], extra: dict[str, Any], *, egr2: bool = False) -> dict[str, Any]:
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

    summary: dict[str, Any] = {
        "model_tag": tag,
        "suite": "exec80_egr2" if egr2 else "exec80",
        "n_tasks": len(rows),
        "compile_passed": c_pass,
        "exec_passed": e_pass,
        "compile_pass_at_1": round(c_pass / n, 4),
        "exec_pass_at_1": round(e_pass / n, 4),
        "by_stack": by_stack,
        **extra,
    }
    if egr2:
        t1_pass = sum(1 for r in rows if r.get("turn1_exec_pass"))
        t2_trig = sum(1 for r in rows if r.get("turn2_triggered"))
        repaired = sum(1 for r in rows if r.get("repaired_by_egr2"))
        rep_compile = sum(1 for r in rows if r.get("repaired_by_egr2") and not r.get("turn1_compile_pass"))
        rep_test = sum(1 for r in rows if r.get("repaired_by_egr2") and r.get("turn1_compile_pass"))
        summary.update(
            {
                "turn1_exec_passed": t1_pass,
                "turn1_pass_at_1": round(t1_pass / n, 4),
                "turn2_triggered": t2_trig,
                "repaired_by_egr2": repaired,
                "repaired_from_compile_err": rep_compile,
                "repaired_from_test_err": rep_test,
                "egr2_gain_pp": round((e_pass - t1_pass) / n * 100.0, 2),
            }
        )
    return summary


def eval_local_exec80(
    tag: str,
    base_model: str,
    adapter_name: str,
    *,
    batch_size: int = 8,
    max_new_tokens: int = 640,
    egr2: bool = False,
    load_in_4bit: bool = False,
) -> None:
    import torch

    RESULTS_V4_DIR.mkdir(parents=True, exist_ok=True)
    prewarm_toolchains()
    tasks = get_exec80_tasks()
    task_map = {t.task_id: t for t in tasks}

    t1_jsonl = RESULTS_V4_DIR / f"exec80_{tag}.jsonl"
    t1_meta = RESULTS_V4_DIR / f"exec80_{tag}_meta.json"
    egr2_jsonl = RESULTS_V4_DIR / f"exec80_egr2_{tag}.jsonl"
    egr2_meta = RESULTS_V4_DIR / f"exec80_egr2_{tag}_meta.json"

    need_t1 = not t1_meta.exists()
    need_egr2 = egr2 and not egr2_meta.exists()
    if not need_t1 and not need_egr2:
        print(f"[cache-hit] exec80{'+egr2' if egr2 else ''} already cached for {tag}; skipping.", flush=True)
        return

    adapter_dir = (MODELS_DIR / adapter_name) if adapter_name else None
    model, tokenizer, eff_base = _load_local_model_v4(base_model, adapter_dir, load_in_4bit=load_in_4bit)

    # ---------- Turn 1 (standard exec80) ----------
    done_t1: dict[str, dict[str, Any]] = {}
    if t1_jsonl.exists():
        for line in t1_jsonl.read_text(encoding="utf-8").splitlines():
            if line.strip():
                obj = json.loads(line)
                done_t1[obj["task_id"]] = obj

    if need_t1:
        todo_t1 = [t for t in tasks if t.task_id not in done_t1]
        t0 = time.perf_counter()
        peak_mb = 0.0
        with t1_jsonl.open("a", encoding="utf-8") as fout:
            for start in range(0, len(todo_t1), batch_size):
                chunk = todo_t1[start : start + batch_size]
                gens, c_peak = _local_generate_batch(
                    model,
                    tokenizer,
                    [t.build_prompt() for t in chunk],
                    EXEC_PATCH_SYSTEM_PROMPT,
                    batch_size=len(chunk),
                    max_new_tokens=max_new_tokens,
                )
                peak_mb = max(peak_mb, c_peak)
                for task, (resp, p_tok, o_tok, dt) in zip(chunk, gens, strict=True):
                    code = extract_code_from_output(resp)
                    er = _run_exec_task_safe(task, code)
                    row = {
                        "task_id": task.task_id,
                        "stack": task.stack,
                        "lang": task.lang,
                        "rule_id": task.rule_id,
                        "model_tag": tag,
                        "compile_pass": er["compile_pass"],
                        "exec_pass": er["exec_pass"],
                        "error": scrub_temp_paths(er["error"]),
                        "prompt_tokens": p_tok,
                        "output_tokens": o_tok,
                        "elapsed_s": dt,
                        "response": resp,
                    }
                    fout.write(json.dumps(row, ensure_ascii=False) + "\n")
                    fout.flush()
                    done_t1[task.task_id] = row
                print(
                    f"  [exec80:{tag}] {len(done_t1)}/80 | pass={sum(1 for r in done_t1.values() if r['exec_pass'])}/{len(done_t1)} "
                    f"({time.perf_counter() - t0:.1f}s)",
                    flush=True,
                )
        rows_t1 = [done_t1[t.task_id] for t in tasks]
        meta_t1 = _summarize_exec80(
            tag,
            rows_t1,
            {
                "base_model": eff_base,
                "adapter": adapter_name or "BASE",
                "qlora_4bit": load_in_4bit,
                "wall_time_s": round(time.perf_counter() - t0, 2),
                "peak_vram_mib": peak_mb,
            },
            egr2=False,
        )
        t1_meta.write_text(json.dumps(meta_t1, indent=2), encoding="utf-8")
        print(f"[exec80:{tag}] DONE: {meta_t1['exec_passed']}/80 ({meta_t1['exec_pass_at_1']*100:.1f}%)", flush=True)

    # ---------- Turn 2 (EGR-2 conditional compiler/test self-repair) ----------
    if need_egr2:
        done_e2: dict[str, dict[str, Any]] = {}
        if egr2_jsonl.exists():
            for line in egr2_jsonl.read_text(encoding="utf-8").splitlines():
                if line.strip():
                    obj = json.loads(line)
                    done_e2[obj["task_id"]] = obj

        t0 = time.perf_counter()
        peak_mb = 0.0
        # First carry over Turn-1 passes without re-generating
        failed_todo: list[tuple[ExecTask, dict[str, Any]]] = []
        with egr2_jsonl.open("a", encoding="utf-8") as fout:
            for t in tasks:
                if t.task_id in done_e2:
                    continue
                r1 = done_t1[t.task_id]
                if r1["exec_pass"]:
                    row = {
                        "task_id": t.task_id,
                        "stack": t.stack,
                        "lang": t.lang,
                        "rule_id": t.rule_id,
                        "model_tag": f"{tag}_egr2",
                        "turn1_compile_pass": r1["compile_pass"],
                        "turn1_exec_pass": True,
                        "turn1_error": "",
                        "turn2_triggered": False,
                        "turn2_compile_pass": True,
                        "turn2_exec_pass": True,
                        "turn2_error": "",
                        "compile_pass": True,
                        "exec_pass": True,
                        "repaired_by_egr2": False,
                        "turn2_output_tokens": 0,
                        "turn2_elapsed_s": 0.0,
                        "turn2_response": "",
                    }
                    fout.write(json.dumps(row, ensure_ascii=False) + "\n")
                    fout.flush()
                    done_e2[t.task_id] = row
                else:
                    failed_todo.append((t, r1))

            for start in range(0, len(failed_todo), batch_size):
                chunk = failed_todo[start : start + batch_size]
                prompts = [
                    build_egr2_repair_prompt(t, extract_code_from_output(r1["response"]), r1["compile_pass"], r1["error"])
                    for t, r1 in chunk
                ]
                gens, c_peak = _local_generate_batch(
                    model,
                    tokenizer,
                    prompts,
                    EGR2_SYSTEM_PROMPT,
                    batch_size=len(chunk),
                    max_new_tokens=max_new_tokens,
                )
                peak_mb = max(peak_mb, c_peak)
                for (task, r1), (resp2, p_tok2, o_tok2, dt2) in zip(chunk, gens, strict=True):
                    code2 = extract_code_from_output(resp2)
                    er2 = _run_exec_task_safe(task, code2)
                    row = {
                        "task_id": task.task_id,
                        "stack": task.stack,
                        "lang": task.lang,
                        "rule_id": task.rule_id,
                        "model_tag": f"{tag}_egr2",
                        "turn1_compile_pass": r1["compile_pass"],
                        "turn1_exec_pass": False,
                        "turn1_error": r1["error"],
                        "turn2_triggered": True,
                        "turn2_compile_pass": er2["compile_pass"],
                        "turn2_exec_pass": er2["exec_pass"],
                        "turn2_error": scrub_temp_paths(er2["error"]),
                        "compile_pass": bool(r1["compile_pass"] or er2["compile_pass"]),
                        "exec_pass": bool(er2["exec_pass"]),
                        "repaired_by_egr2": bool(er2["exec_pass"]),
                        "turn2_prompt_tokens": p_tok2,
                        "turn2_output_tokens": o_tok2,
                        "turn2_elapsed_s": dt2,
                        "turn2_response": resp2,
                    }
                    fout.write(json.dumps(row, ensure_ascii=False) + "\n")
                    fout.flush()
                    done_e2[task.task_id] = row
                print(
                    f"  [exec80_egr2:{tag}] {len(done_e2)}/80 | repaired={sum(1 for r in done_e2.values() if r['repaired_by_egr2'])} "
                    f"({time.perf_counter() - t0:.1f}s)",
                    flush=True,
                )

        rows_e2 = [done_e2[t.task_id] for t in tasks]
        meta_e2 = _summarize_exec80(
            f"{tag}_egr2",
            rows_e2,
            {
                "base_model": eff_base,
                "adapter": adapter_name or "BASE",
                "qlora_4bit": load_in_4bit,
                "turn2_wall_time_s": round(time.perf_counter() - t0, 2),
                "peak_vram_mib": peak_mb,
            },
            egr2=True,
        )
        egr2_meta.write_text(json.dumps(meta_e2, indent=2), encoding="utf-8")
        print(
            f"[exec80_egr2:{tag}] DONE: Turn1={meta_e2['turn1_exec_passed']}/80 -> EGR2={meta_e2['exec_passed']}/80 "
            f"(+{meta_e2['repaired_by_egr2']} tasks, +{meta_e2['egr2_gain_pp']:.2f} pp)",
            flush=True,
        )

    del model
    gc.collect()
    torch.cuda.empty_cache()


def eval_ollama_exec80(
    tag: str,
    model_name: str,
    *,
    max_new_tokens: int = 640,
    egr2: bool = False,
    base_url: str = "http://127.0.0.1:11434/v1",
) -> None:
    import httpx

    RESULTS_V4_DIR.mkdir(parents=True, exist_ok=True)
    prewarm_toolchains()
    tasks = get_exec80_tasks()

    def _call(sys_p: str, usr_p: str) -> tuple[str, int, int, float]:
        t0 = time.perf_counter()
        with httpx.Client(timeout=180.0, trust_env=False) as client:
            resp = client.post(
                f"{base_url.rstrip('/')}/chat/completions",
                headers={"Authorization": "Bearer ollama"},
                json={
                    "model": model_name,
                    "messages": [{"role": "system", "content": sys_p}, {"role": "user", "content": usr_p}],
                    "temperature": 0.0,
                    "max_tokens": max_new_tokens,
                },
            )
            resp.raise_for_status()
            data = resp.json()
        dt = time.perf_counter() - t0
        txt = str(data["choices"][0]["message"]["content"]).strip()
        u = data.get("usage") or {}
        return txt, int(u.get("prompt_tokens") or 0), int(u.get("completion_tokens") or 0), round(dt, 3)

    t1_jsonl = RESULTS_V4_DIR / f"exec80_{tag}.jsonl"
    t1_meta = RESULTS_V4_DIR / f"exec80_{tag}_meta.json"
    done_t1: dict[str, dict[str, Any]] = {}
    if t1_jsonl.exists():
        for l in t1_jsonl.read_text(encoding="utf-8").splitlines():
            if l.strip():
                o = json.loads(l)
                done_t1[o["task_id"]] = o

    if not t1_meta.exists():
        t0 = time.perf_counter()
        with t1_jsonl.open("a", encoding="utf-8") as fout:
            for idx, task in enumerate(tasks, 1):
                if task.task_id in done_t1:
                    continue
                resp, p_tok, o_tok, dt = _call(EXEC_PATCH_SYSTEM_PROMPT, task.build_prompt())
                er = _run_exec_task_safe(task, extract_code_from_output(resp))
                row = {
                    "task_id": task.task_id,
                    "stack": task.stack,
                    "lang": task.lang,
                    "rule_id": task.rule_id,
                    "model_tag": tag,
                    "compile_pass": er["compile_pass"],
                    "exec_pass": er["exec_pass"],
                    "error": scrub_temp_paths(er["error"]),
                    "prompt_tokens": p_tok,
                    "output_tokens": o_tok,
                    "elapsed_s": dt,
                    "response": resp,
                }
                fout.write(json.dumps(row, ensure_ascii=False) + "\n")
                fout.flush()
                done_t1[task.task_id] = row
                if idx % 10 == 0 or idx == len(tasks):
                    print(f"  [exec80:{tag}] {len(done_t1)}/80 pass={sum(1 for r in done_t1.values() if r['exec_pass'])}", flush=True)
        meta = _summarize_exec80(tag, [done_t1[t.task_id] for t in tasks], {"model": model_name, "wall_time_s": round(time.perf_counter() - t0, 2)})
        t1_meta.write_text(json.dumps(meta, indent=2), encoding="utf-8")
        print(f"[exec80:{tag}] DONE: {meta['exec_passed']}/80", flush=True)

    if egr2:
        egr2_jsonl = RESULTS_V4_DIR / f"exec80_egr2_{tag}.jsonl"
        egr2_meta = RESULTS_V4_DIR / f"exec80_egr2_{tag}_meta.json"
        if not egr2_meta.exists():
            done_e2: dict[str, dict[str, Any]] = {}
            if egr2_jsonl.exists():
                for l in egr2_jsonl.read_text(encoding="utf-8").splitlines():
                    if l.strip():
                        o = json.loads(l)
                        done_e2[o["task_id"]] = o
            t0 = time.perf_counter()
            with egr2_jsonl.open("a", encoding="utf-8") as fout:
                for task in tasks:
                    if task.task_id in done_e2:
                        continue
                    r1 = done_t1[task.task_id]
                    if r1["exec_pass"]:
                        row = {
                            "task_id": task.task_id, "stack": task.stack, "lang": task.lang, "rule_id": task.rule_id,
                            "model_tag": f"{tag}_egr2", "turn1_compile_pass": r1["compile_pass"], "turn1_exec_pass": True,
                            "turn1_error": "", "turn2_triggered": False, "turn2_compile_pass": True, "turn2_exec_pass": True,
                            "turn2_error": "", "compile_pass": True, "exec_pass": True, "repaired_by_egr2": False,
                            "turn2_output_tokens": 0, "turn2_elapsed_s": 0.0, "turn2_response": "",
                        }
                    else:
                        prompt2 = build_egr2_repair_prompt(task, extract_code_from_output(r1["response"]), r1["compile_pass"], r1["error"])
                        resp2, p2, o2, dt2 = _call(EGR2_SYSTEM_PROMPT, prompt2)
                        er2 = _run_exec_task_safe(task, extract_code_from_output(resp2))
                        row = {
                            "task_id": task.task_id, "stack": task.stack, "lang": task.lang, "rule_id": task.rule_id,
                            "model_tag": f"{tag}_egr2", "turn1_compile_pass": r1["compile_pass"], "turn1_exec_pass": False,
                            "turn1_error": r1["error"], "turn2_triggered": True, "turn2_compile_pass": er2["compile_pass"],
                            "turn2_exec_pass": er2["exec_pass"], "turn2_error": scrub_temp_paths(er2["error"]),
                            "compile_pass": bool(r1["compile_pass"] or er2["compile_pass"]), "exec_pass": bool(er2["exec_pass"]),
                            "repaired_by_egr2": bool(er2["exec_pass"]), "turn2_prompt_tokens": p2, "turn2_output_tokens": o2,
                            "turn2_elapsed_s": dt2, "turn2_response": resp2,
                        }
                    fout.write(json.dumps(row, ensure_ascii=False) + "\n")
                    fout.flush()
                    done_e2[task.task_id] = row
            meta = _summarize_exec80(
                f"{tag}_egr2", [done_e2[t.task_id] for t in tasks],
                {"model": model_name, "turn2_wall_time_s": round(time.perf_counter() - t0, 2)}, egr2=True,
            )
            egr2_meta.write_text(json.dumps(meta, indent=2), encoding="utf-8")
            print(f"[exec80_egr2:{tag}] DONE: {meta['turn1_exec_passed']} -> {meta['exec_passed']}/80 (+{meta['repaired_by_egr2']})", flush=True)

    try:
        httpx.post("http://127.0.0.1:11434/api/generate", json={"model": model_name, "keep_alive": 0}, timeout=15.0, trust_env=False)
    except Exception:
        pass


def eval_gemini_exec80(
    tag: str,
    profile_key: str,
    *,
    budget_usd: str = "12.00",
) -> None:
    from paper_study.build_study_datasets import LEDGER_PATH, BudgetLedger, _invoke_with_retry
    from reviewer.providers import load_model_registry

    RESULTS_V4_DIR.mkdir(parents=True, exist_ok=True)
    prewarm_toolchains()
    _, profiles = load_model_registry()
    profile = profiles[profile_key]
    ledger = BudgetLedger(LEDGER_PATH, Decimal(budget_usd))
    is_free = profile.billing == "free"

    tasks = get_exec80_tasks()
    out_p = RESULTS_V4_DIR / f"exec80_{tag}.jsonl"
    meta_p = RESULTS_V4_DIR / f"exec80_{tag}_meta.json"
    if meta_p.exists():
        print(f"[cache-hit] exec80 already cached for {tag}; skipping.", flush=True)
        return

    done: dict[str, dict[str, Any]] = {}
    if out_p.exists():
        for l in out_p.read_text(encoding="utf-8").splitlines():
            if l.strip():
                o = json.loads(l)
                done[o["task_id"]] = o

    todo = [t for t in tasks if t.task_id not in done]
    print(f"[exec80:{tag}] profile={profile_key} ({profile.model}) todo={len(todo)}/80 spent=${ledger.spent()}", flush=True)
    t0 = time.perf_counter()
    with out_p.open("a", encoding="utf-8") as fout:
        for idx, task in enumerate(todo, 1):
            if not is_free and not ledger.can_spend(Decimal("0.06")):
                raise RuntimeError(f"Budget cap ${budget_usd} reached (spent=${ledger.spent()})")
            res = _invoke_with_retry(profile, task.build_prompt(), EXEC_PATCH_SYSTEM_PROMPT)
            ledger.record(f"v4_exec80_{tag}", res)
            er = _run_exec_task_safe(task, extract_code_from_output(res.text))
            row = {
                "task_id": task.task_id,
                "stack": task.stack,
                "lang": task.lang,
                "rule_id": task.rule_id,
                "model_tag": tag,
                "compile_pass": er["compile_pass"],
                "exec_pass": er["exec_pass"],
                "error": scrub_temp_paths(er["error"]),
                "output_tokens": res.output_tokens,
                "thinking_tokens": res.thinking_tokens,
                "cost_usd": float(res.estimated_cost_usd or 0.0),
                "elapsed_s": round(res.elapsed_s, 3),
                "response": res.text,
            }
            fout.write(json.dumps(row, ensure_ascii=False) + "\n")
            fout.flush()
            done[task.task_id] = row
            if len(done) % 10 == 0 or len(done) == len(tasks):
                print(
                    f"  [exec80:{tag}] {len(done)}/80 | pass={sum(1 for r in done.values() if r['exec_pass'])}/{len(done)} | spent=${ledger.spent()}",
                    flush=True,
                )

    rows = [done[t.task_id] for t in tasks if t.task_id in done]
    meta = _summarize_exec80(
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
    meta_p.write_text(json.dumps(meta, indent=2), encoding="utf-8")
    print(f"[exec80:{tag}] DONE: {meta['exec_passed']}/80 (${meta['stage_cost_usd']:.4f})", flush=True)


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--kind", choices=("local", "ollama", "gemini"), required=True)
    parser.add_argument("--tag", required=True)
    parser.add_argument("--base-model", default="Qwen/Qwen2.5-Coder-1.5B-Instruct")
    parser.add_argument("--adapter", default="")
    parser.add_argument("--ollama-model", default="qwen2.5:7b-instruct")
    parser.add_argument("--gemini-profile", default="gemini_38_flash")
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--max-new-tokens", type=int, default=640)
    parser.add_argument("--egr2", action="store_true")
    parser.add_argument("--qlora-4bit", action="store_true")
    parser.add_argument("--budget-usd", default="12.00")
    args = parser.parse_args()

    if args.kind == "local":
        eval_local_exec80(
            args.tag,
            args.base_model,
            args.adapter,
            batch_size=args.batch_size,
            max_new_tokens=args.max_new_tokens,
            egr2=args.egr2,
            load_in_4bit=args.qlora_4bit,
        )
    elif args.kind == "ollama":
        eval_ollama_exec80(
            args.tag,
            args.ollama_model,
            max_new_tokens=args.max_new_tokens,
            egr2=args.egr2,
        )
    elif args.kind == "gemini":
        eval_gemini_exec80(args.tag, args.gemini_profile, budget_usd=args.budget_usd)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
