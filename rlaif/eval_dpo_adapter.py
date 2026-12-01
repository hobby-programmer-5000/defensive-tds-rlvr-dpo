"""Controlled Base vs DPO-LoRA A/B evaluator on 3 unseen held-out defensive scenarios.

Uses a single 4-bit NF4 base model instance and toggles `model.disable_adapter()` vs active
PEFT LoRA adapter for an exact, zero-cost ($0) apples-to-apples evaluation with deterministic
RLVR metrics (Fact Recall, HIGH Fact Recall, Slop Penalty, Truncation).
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from dataclasses import asdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from rlaif.hybrid_judge import TEACHER_REVIEW_SYSTEM_PROMPT, score_rlvr
from rlaif.scenarios import AuditScenario, FactCheck

DEFAULT_ADAPTER_DIR = ROOT / "models" / "defensive-tds-dpo-lora-1.5b-chatml"
DEFAULT_OUT_JSON = ROOT / "reports" / "rlaif" / "before_after_eval.json"


def get_heldout_scenarios() -> list[AuditScenario]:
    """Return 3 unseen multi-stack defensive audit scenarios (disjoint from the 12 training pairs)."""
    return [
        AuditScenario(
            scenario_id="heldout_01_fastapi_ssrf_cookie",
            stack="fastapi",
            title="FastAPI Webhook & Session Service (Held-Out)",
            audit_json={
                "stack": "fastapi",
                "files_scanned": 10,
                "findings": [
                    {
                        "rule_id": "TDS-SAST-004",
                        "severity": "HIGH",
                        "file": "app/webhooks.py",
                        "line": 33,
                        "message": "Outbound httpx.post() targets user-supplied webhook_url without host allowlist or private-IP block (SSRF risk).",
                    },
                    {
                        "rule_id": "TDS-FASTAPI-002",
                        "severity": "HIGH",
                        "file": "app/auth/cookies.py",
                        "line": 19,
                        "message": "response.set_cookie() omits httponly=True, secure=True, and samesite='lax'.",
                    },
                    {
                        "rule_id": "TDS-FASTAPI-001",
                        "severity": "MEDIUM",
                        "file": "app/main.py",
                        "line": 14,
                        "message": "CORSMiddleware uses wildcard allow_headers=['*'] with allow_credentials=True.",
                    },
                ],
            },
            fact_checks=(
                FactCheck("HIGH-SSRF", "HIGH", (("webhooks.py",), ("ssrf", "allowlist", "허용", "사설", "검증"))),
                FactCheck("HIGH-COOKIE", "HIGH", (("cookies.py",), ("httponly", "secure", "samesite"))),
                FactCheck("MED-CORS-HDR", "MEDIUM", (("main.py", "cors"), ("allow_headers", "와일드카드", "명시"))),
            ),
            weak_rejected_draft="",
        ),
        AuditScenario(
            scenario_id="heldout_02_express_path_jwt",
            stack="express_nestjs",
            title="Express Export & JWT Gateway (Held-Out)",
            audit_json={
                "stack": "express_nestjs",
                "files_scanned": 12,
                "findings": [
                    {
                        "rule_id": "TDS-JS-002",
                        "severity": "HIGH",
                        "file": "src/routes/export.ts",
                        "line": 47,
                        "message": "path.join(EXPORT_DIR, req.query.file) lacks path.resolve() prefix boundary check (path traversal risk).",
                    },
                    {
                        "rule_id": "TDS-JS-005",
                        "severity": "HIGH",
                        "file": "src/middleware/jwt.ts",
                        "line": 22,
                        "message": "jwt.verify() omits explicit algorithms allowlist (e.g., algorithms: ['HS256']).",
                    },
                    {
                        "rule_id": "TDS-JS-003",
                        "severity": "MEDIUM",
                        "file": "src/index.ts",
                        "line": 1,
                        "message": "Express app does not register helmet() security headers middleware.",
                    },
                ],
            },
            fact_checks=(
                FactCheck("HIGH-PATH", "HIGH", (("export.ts",), ("resolve", "경로", "traversal", "startswith", "디렉터리"))),
                FactCheck("HIGH-JWT-ALG", "HIGH", (("jwt.ts",), ("algorithms", "hs256", "알고리즘", "명시"))),
                FactCheck("MED-HELMET", "MEDIUM", (("helmet",), ("index.ts", "헤더", "미들웨어"))),
            ),
            weak_rejected_draft="",
        ),
        AuditScenario(
            scenario_id="heldout_03_spring_xxe_idor",
            stack="spring_boot",
            title="Spring Boot XML Invoice Service (Held-Out)",
            audit_json={
                "stack": "spring_boot",
                "files_scanned": 14,
                "findings": [
                    {
                        "rule_id": "TDS-SPRING-001",
                        "severity": "HIGH",
                        "file": "XmlInvoiceParser.java",
                        "line": 28,
                        "message": "DocumentBuilderFactory created without disabling DOCTYPE / external entities (XXE risk).",
                    },
                    {
                        "rule_id": "TDS-SPRING-004",
                        "severity": "HIGH",
                        "file": "InvoiceController.java",
                        "line": 61,
                        "message": "GET /api/invoices/{id} lacks @PreAuthorize or Principal owner check.",
                    },
                    {
                        "rule_id": "TDS-SPRING-005",
                        "severity": "MEDIUM",
                        "file": "application.yml",
                        "line": 9,
                        "message": "Actuator exposes env and beans endpoints publicly.",
                    },
                ],
            },
            fact_checks=(
                FactCheck("HIGH-XXE", "HIGH", (("xmlinvoiceparser.java",), ("doctype", "xxe", "setfeature", "외부"))),
                FactCheck("HIGH-INVOICE-AUTH", "HIGH", (("invoicecontroller.java", "invoices/{id}"), ("@preauthorize", "principal", "소유", "권한"))),
                FactCheck("MED-ACTUATOR-ENV", "MEDIUM", (("application.yml", "actuator"), ("health", "info", "env", "제한", "비활성"))),
            ),
            weak_rejected_draft="",
        ),
    ]


def _generate_review(model: Any, tokenizer: Any, scenario: AuditScenario, max_new_tokens: int) -> tuple[str, float]:
    import torch

    messages = [
        {"role": "system", "content": TEACHER_REVIEW_SYSTEM_PROMPT},
        {"role": "user", "content": scenario.build_prompt()},
    ]
    rendered = tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
    inputs = tokenizer(rendered, return_tensors="pt").to(model.device)
    t0 = time.perf_counter()
    with torch.no_grad():
        output_ids = model.generate(
            **inputs,
            max_new_tokens=max_new_tokens,
            do_sample=False,
            pad_token_id=tokenizer.pad_token_id or tokenizer.eos_token_id,
        )
    elapsed = round(time.perf_counter() - t0, 2)
    gen_ids = output_ids[0][inputs["input_ids"].shape[1] :]
    text = tokenizer.decode(gen_ids, skip_special_tokens=True).strip()
    return text, elapsed


def evaluate_before_after(
    *,
    base_model_id: str = "Qwen/Qwen2.5-Coder-1.5B-Instruct",
    adapter_dir: Path = DEFAULT_ADAPTER_DIR,
    out_json: Path = DEFAULT_OUT_JSON,
    max_new_tokens: int = 600,
) -> dict[str, Any]:
    import torch
    from peft import PeftModel
    from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig

    has_cuda = bool(torch.cuda.is_available())
    major = torch.cuda.get_device_capability(0)[0] if has_cuda else 0
    compute_dtype = torch.bfloat16 if (has_cuda and major >= 8 and torch.cuda.is_bf16_supported()) else torch.float16

    bnb_config = BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_quant_type="nf4",
        bnb_4bit_use_double_quant=True,
        bnb_4bit_compute_dtype=compute_dtype,
    )
    tokenizer = AutoTokenizer.from_pretrained(str(adapter_dir))
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    base = AutoModelForCausalLM.from_pretrained(
        base_model_id,
        quantization_config=bnb_config,
        dtype=compute_dtype,
        device_map="auto",
    )
    model = PeftModel.from_pretrained(base, str(adapter_dir))
    model.eval()

    scenarios = get_heldout_scenarios()
    results: list[dict[str, Any]] = []

    for sc in scenarios:
        with model.disable_adapter():
            base_text, base_s = _generate_review(model, tokenizer, sc, max_new_tokens)
        dpo_text, dpo_s = _generate_review(model, tokenizer, sc, max_new_tokens)

        base_rlvr = score_rlvr(base_text, sc)
        dpo_rlvr = score_rlvr(dpo_text, sc)

        results.append(
            {
                "scenario_id": sc.scenario_id,
                "stack": sc.stack,
                "base": {
                    "elapsed_s": base_s,
                    "chars": len(base_text),
                    "rlvr": asdict(base_rlvr),
                    "text": base_text,
                },
                "dpo": {
                    "elapsed_s": dpo_s,
                    "chars": len(dpo_text),
                    "rlvr": asdict(dpo_rlvr),
                    "text": dpo_text,
                },
                "delta_rlvr": round(dpo_rlvr.total_score - base_rlvr.total_score, 4),
            }
        )
        print(
            f"[{sc.scenario_id}] Base RLVR={base_rlvr.total_score:.3f} (HIGH={base_rlvr.high_fact_recall:.2f}, slop={base_rlvr.slop_penalty:.2f}, {len(base_text)}c) "
            f"-> DPO RLVR={dpo_rlvr.total_score:.3f} (HIGH={dpo_rlvr.high_fact_recall:.2f}, slop={dpo_rlvr.slop_penalty:.2f}, {len(dpo_text)}c)"
        )

    n = len(results)
    summary = {
        "evaluated_at_utc": datetime.now(timezone.utc).isoformat(),
        "base_model": base_model_id,
        "adapter_dir": str(adapter_dir),
        "heldout_scenarios": n,
        "max_new_tokens": max_new_tokens,
        "aggregates": {
            "base_avg_rlvr": round(sum(r["base"]["rlvr"]["total_score"] for r in results) / n, 4),
            "dpo_avg_rlvr": round(sum(r["dpo"]["rlvr"]["total_score"] for r in results) / n, 4),
            "delta_avg_rlvr": round(sum(r["delta_rlvr"] for r in results) / n, 4),
            "base_avg_high_recall": round(sum(r["base"]["rlvr"]["high_fact_recall"] for r in results) / n, 4),
            "dpo_avg_high_recall": round(sum(r["dpo"]["rlvr"]["high_fact_recall"] for r in results) / n, 4),
            "base_avg_slop_penalty": round(sum(r["base"]["rlvr"]["slop_penalty"] for r in results) / n, 4),
            "dpo_avg_slop_penalty": round(sum(r["dpo"]["rlvr"]["slop_penalty"] for r in results) / n, 4),
            "base_avg_chars": round(sum(r["base"]["chars"] for r in results) / n, 1),
            "dpo_avg_chars": round(sum(r["dpo"]["chars"] for r in results) / n, 1),
        },
        "scenarios": results,
    }
    out_json.parent.mkdir(parents=True, exist_ok=True)
    out_json.write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
    return summary


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Evaluate Base vs DPO-LoRA on 3 unseen held-out scenarios.")
    parser.add_argument("--base-model", default="Qwen/Qwen2.5-Coder-1.5B-Instruct")
    parser.add_argument("--adapter-dir", type=Path, default=DEFAULT_ADAPTER_DIR)
    parser.add_argument("--out-json", type=Path, default=DEFAULT_OUT_JSON)
    parser.add_argument("--max-new-tokens", type=int, default=600)
    args = parser.parse_args(argv)

    summary = evaluate_before_after(
        base_model_id=args.base_model,
        adapter_dir=args.adapter_dir,
        out_json=args.out_json,
        max_new_tokens=args.max_new_tokens,
    )
    print("\n[AGGREGATE]", json.dumps(summary["aggregates"], ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
