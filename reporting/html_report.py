"""Self-contained interactive HTML report generator for Defensive TDS audits (v2).

Zero external CDN dependencies:
  - Cross-engine finding deduplication (merges overlapping AST-SAST + Bandit rules on same file:line)
  - Complete 4-tier route inventory (`admin_only`, `owner_scoped`, `authenticated`, `public`)
  - XSS-safe Markdown rendering for AI reviewer comparison tabs
  - One-click Export JSON, Copy Markdown Summary, and Print/Save PDF
"""

from __future__ import annotations

import argparse
import html
import json
import math
import re
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from scripts.benchmark_reviewers import build_ground_truth_criteria, score_review_text

SEVERITY_RANK = {"HIGH": 3, "MEDIUM": 2, "LOW": 1}

# Canonical category map for merging identical detections across AST-SAST and Bandit
RULE_CATEGORY_MAP = {
    "TDS-SAST-001": "dynamic_sql",
    "B608": "dynamic_sql",
    "TDS-SAST-002": "weak_hash",
    "B303": "weak_hash",
    "B324": "weak_hash",
    "TDS-SAST-003": "dynamic_exec",
    "B307": "dynamic_exec",
    "B602": "dynamic_exec",
    "TDS-SAST-004": "tls_verify_disabled",
    "B501": "tls_verify_disabled",
    "TDS-SAST-005": "jinja_autoescape",
    "B701": "jinja_autoescape",
    "TDS-SAST-006": "prod_assert",
    "B101": "prod_assert",
}


def _esc(val: Any) -> str:
    return html.escape(str(val), quote=True)


def _sanitize_target_path(raw_target: str) -> str:
    """Convert local machine absolute paths into portable workspace-relative POSIX paths."""
    if not raw_target:
        return "unknown"
    text = str(raw_target)
    # Detect Windows drive paths (e.g. C:\...) or Unix absolute paths (/...)
    is_abs = bool(re.match(r"^[A-Za-z]:[\\/]", text)) or text.startswith("/")
    if not is_abs:
        return text.replace("\\", "/")

    try:
        candidate = Path(text).resolve()
        rel = candidate.relative_to(ROOT.resolve())
        return rel.as_posix()
    except (ValueError, OSError):
        # Outside workspace: expose only last 2 path segments without username/root
        parts = [p for p in re.split(r"[\\/]+", text) if p and not re.match(r"^[A-Za-z]:$", p)]
        return "/".join(parts[-2:]) if parts else "external-target"


def deduplicate_findings(findings: list[dict[str, Any]]) -> tuple[list[dict[str, Any]], int]:
    """Merge overlapping findings from multiple engines at the same file:line and category."""
    merged_map: dict[tuple[str, str], dict[str, Any]] = {}
    merged_count = 0

    for item in findings:
        file_loc = str(item.get("file", "-"))
        rule_id = str(item.get("rule_id", "RULE"))
        source = str(item.get("source", "ENGINE"))
        sev = str(item.get("severity", "LOW")).upper()
        message = str(item.get("message", ""))

        category = RULE_CATEGORY_MAP.get(rule_id, rule_id)
        key = (file_loc, category)

        if key not in merged_map:
            merged_map[key] = {
                "sources": [source],
                "rule_ids": [rule_id],
                "severity": sev,
                "file": file_loc,
                "message": message,
            }
        else:
            merged_count += 1
            existing = merged_map[key]
            if source not in existing["sources"]:
                existing["sources"].append(source)
            if rule_id not in existing["rule_ids"]:
                existing["rule_ids"].append(rule_id)
            if SEVERITY_RANK.get(sev, 0) > SEVERITY_RANK.get(existing["severity"], 0):
                existing["severity"] = sev
            # Keep the more descriptive remediation message
            if len(message) > len(existing["message"]):
                existing["message"] = message

    result: list[dict[str, Any]] = []
    for entry in merged_map.values():
        result.append(
            {
                "source": " + ".join(entry["sources"]),
                "rule_id": " / ".join(entry["rule_ids"]),
                "severity": entry["severity"],
                "file": entry["file"],
                "message": entry["message"],
            }
        )
    return result, merged_count


def render_safe_markdown(md_text: str) -> str:
    """Escape HTML first (100% XSS-safe), then format headings, bold, code, lists, and tables."""
    # Strip outer ```markdown ... ``` wrapper if an LLM wrapped its entire response in a fence
    raw_lines = md_text.splitlines()
    if raw_lines and re.match(r"^```(?:markdown|md)?\s*$", raw_lines[0].strip(), re.IGNORECASE):
        raw_lines = raw_lines[1:]
        if raw_lines and raw_lines[-1].strip() == "```":
            raw_lines = raw_lines[:-1]

    out: list[str] = []
    in_ul = False
    in_code_fence = False

    def _inline(raw_line: str) -> str:
        # 1. Escape all raw HTML first
        safe = html.escape(raw_line, quote=True)
        # 2. Protect inline `code` spans before applying **bold** so `*` inside code never breaks tags
        code_tokens: list[str] = []

        def _stash_code(match: re.Match[str]) -> str:
            idx = len(code_tokens)
            code_tokens.append(f"<code>{match.group(1)}</code>")
            return f"\x00CODE{idx}\x00"

        safe = re.sub(r"`([^`]+)`", _stash_code, safe)
        safe = re.sub(r"\*\*([^*]+)\*\*", r"<strong>\1</strong>", safe)
        for idx, code_html in enumerate(code_tokens):
            safe = safe.replace(f"\x00CODE{idx}\x00", code_html)
        return safe

    def _close_ul() -> None:
        nonlocal in_ul
        if in_ul:
            out.append("</ul>")
            in_ul = False

    def _is_table_sep(line_str: str) -> bool:
        return bool(re.match(r"^\|?(?:\s*:?-+:?\s*\|)+\s*:?-+:?\s*\|?$", line_str.strip()))

    def _split_row(line_str: str) -> list[str]:
        s = line_str.strip().strip("|")
        return [cell.strip() for cell in s.split("|")]

    i = 0
    n = len(raw_lines)
    while i < n:
        line = raw_lines[i]
        stripped = line.strip()

        if stripped.startswith("```"):
            _close_ul()
            if not in_code_fence:
                in_code_fence = True
                out.append('<pre class="md-code">')
            else:
                in_code_fence = False
                out.append("</pre>")
            i += 1
            continue

        if in_code_fence:
            out.append(html.escape(line, quote=True))
            i += 1
            continue

        if not stripped:
            _close_ul()
            i += 1
            continue

        # Markdown pipe table detection
        if "|" in stripped and i + 1 < n and _is_table_sep(raw_lines[i + 1]):
            _close_ul()
            headers = _split_row(stripped)
            i += 2
            body_rows: list[list[str]] = []
            while i < n and "|" in raw_lines[i].strip() and raw_lines[i].strip():
                body_rows.append(_split_row(raw_lines[i]))
                i += 1
            th_html = "".join(f"<th>{_inline(h)}</th>" for h in headers)
            tr_html = "".join(
                "<tr>" + "".join(f"<td>{_inline(c)}</td>" for c in row) + "</tr>"
                for row in body_rows
            )
            out.append(
                f'<div class="table-wrap"><table class="md-table">'
                f"<thead><tr>{th_html}</tr></thead><tbody>{tr_html}</tbody></table></div>"
            )
            continue

        if stripped.startswith("#### "):
            _close_ul()
            out.append(f"<h4>{_inline(stripped[5:])}</h4>")
        elif stripped.startswith("### "):
            _close_ul()
            out.append(f"<h4>{_inline(stripped[4:])}</h4>")
        elif stripped.startswith("## "):
            _close_ul()
            out.append(f"<h3>{_inline(stripped[3:])}</h3>")
        elif stripped.startswith("# "):
            _close_ul()
            out.append(f"<h3>{_inline(stripped[2:])}</h3>")
        elif stripped.startswith(("- ", "* ")) or re.match(r"^\d+\.\s+", stripped):
            if not in_ul:
                out.append("<ul>")
                in_ul = True
            item_body = re.sub(r"^(?:[-*]|\d+\.)\s+", "", stripped)
            out.append(f"<li>{_inline(item_body)}</li>")
        else:
            _close_ul()
            out.append(f"<p>{_inline(stripped)}</p>")
        i += 1

    _close_ul()
    if in_code_fence:
        out.append("</pre>")
    return "\n".join(out)


def compute_posture_score(findings: list[dict[str, Any]]) -> tuple[int, str]:
    """Compute a transparent 0-100 defensive posture score and letter grade."""
    weights = {"HIGH": 18, "MEDIUM": 7, "LOW": 2}
    penalty = sum(weights.get(str(f.get("severity", "LOW")).upper(), 2) for f in findings)
    score = max(0, min(100, 100 - penalty))
    if score >= 90:
        grade = "A"
    elif score >= 80:
        grade = "B"
    elif score >= 65:
        grade = "C"
    elif score >= 50:
        grade = "D"
    else:
        grade = "F"
    return score, grade


def _normalize_audit_data(audit_json: dict[str, Any]) -> dict[str, Any]:
    """Normalize both `audit_external_repo` and `audit_multistack` JSON payloads into one schema."""
    if "detected_stack" in audit_json:
        routes = [
            {
                "tier": "authenticated" if r.get("has_auth_guard") else "public",
                "method": r.get("method", "GET"),
                "path": r.get("path", "/"),
                "handler": r.get("path", "-"),
                "file": f"{r.get('file', '-')}:{r.get('line', 1)}",
                "auth": r.get("auth_signal") or "-",
                "response_model": "-",
            }
            for r in audit_json.get("routes", [])
        ]
        tier_counts = {
            "admin_only": 0,
            "owner_scoped": 0,
            "authenticated": sum(1 for r in audit_json.get("routes", []) if r.get("has_auth_guard")),
            "public": sum(1 for r in audit_json.get("routes", []) if not r.get("has_auth_guard")),
        }
        raw_findings = [
            {
                "source": f.get("stack", "multistack").upper(),
                "rule_id": f.get("rule_id", "RULE"),
                "severity": str(f.get("severity", "LOW")).upper(),
                "file": f"{f.get('file', '-')}:{f.get('line', 1)}",
                "message": f.get("message", ""),
            }
            for f in audit_json.get("findings", [])
        ]
        for s in audit_json.get("secret_findings", []):
            raw_findings.append(
                {
                    "source": "SECRET-GUARD",
                    "rule_id": s.get("rule_id", "TDS-SECRET"),
                    "severity": str(s.get("severity", "HIGH")).upper(),
                    "file": f"{s.get('file', '-')}:{s.get('line', 1)}",
                    "message": s.get("message", ""),
                }
            )
        for d in audit_json.get("dependency_findings", []):
            raw_findings.append(
                {
                    "source": "DEPENDENCY-GUARD",
                    "rule_id": d.get("rule_id", "TDS-DEP"),
                    "severity": str(d.get("severity", "MEDIUM")).upper(),
                    "file": f"{d.get('file', '-')}:{d.get('line', 1)}",
                    "message": d.get("message", ""),
                }
            )
        for c in audit_json.get("custom_rule_findings", []):
            raw_findings.append(
                {
                    "source": "CUSTOM-YAML",
                    "rule_id": c.get("rule_id", "TDS-CUSTOM"),
                    "severity": str(c.get("severity", "MEDIUM")).upper(),
                    "file": f"{c.get('file', '-')}:{c.get('line', 1)}",
                    "message": c.get("message", ""),
                }
            )
        for h in audit_json.get("runtime_http_findings", []):
            raw_findings.append(
                {
                    "source": "RUNTIME-HTTP",
                    "rule_id": h.get("rule_id", "TDS-HTTP"),
                    "severity": str(h.get("severity", "HIGH")).upper(),
                    "file": str(h.get("file", "-")),
                    "message": h.get("message", ""),
                }
            )
        deduped, merged_count = deduplicate_findings(raw_findings)
        return {
            "target": _sanitize_target_path(str(audit_json.get("target_root", "unknown"))),
            "stack": audit_json.get("detected_stack", "unknown"),
            "files_scanned": audit_json.get("files_scanned", 0),
            "tier_counts": tier_counts,
            "routes": routes,
            "findings": deduped,
            "merged_count": merged_count,
            "security_headers": [],
        }

    fa = audit_json.get("fastapi_policy_audit", {})
    raw_findings: list[dict[str, Any]] = []
    for f in audit_json.get("sast_findings", []):
        raw_findings.append(
            {
                "source": "AST-SAST",
                "rule_id": f.get("rule_id", ""),
                "severity": str(f.get("severity", "LOW")).upper(),
                "file": f"{f.get('file', '-')}:{f.get('line', 1)}",
                "message": f.get("message", ""),
            }
        )
    for f in fa.get("policy_findings", []):
        raw_findings.append(
            {
                "source": "FASTAPI-POLICY",
                "rule_id": f.get("rule_id", ""),
                "severity": str(f.get("severity", "LOW")).upper(),
                "file": f"{f.get('file', '-')}:{f.get('line', 1)}",
                "message": f.get("message", ""),
            }
        )
    for b in audit_json.get("bandit_findings", []):
        raw_findings.append(
            {
                "source": "BANDIT",
                "rule_id": b.get("test_id", "B000"),
                "severity": str(b.get("severity", "LOW")).upper(),
                "file": f"{b.get('file', '-')}:{b.get('line', 1)}",
                "message": b.get("text", ""),
            }
        )
    for s in audit_json.get("secret_findings", []):
        raw_findings.append(
            {
                "source": "SECRET-GUARD",
                "rule_id": s.get("rule_id", "TDS-SECRET"),
                "severity": str(s.get("severity", "HIGH")).upper(),
                "file": f"{s.get('file', '-')}:{s.get('line', 1)}",
                "message": s.get("message", ""),
            }
        )
    for d in audit_json.get("dependency_findings", []):
        raw_findings.append(
            {
                "source": "DEPENDENCY-GUARD",
                "rule_id": d.get("rule_id", "TDS-DEP"),
                "severity": str(d.get("severity", "MEDIUM")).upper(),
                "file": f"{d.get('file', '-')}:{d.get('line', 1)}",
                "message": d.get("message", ""),
            }
        )

    deduped, merged_count = deduplicate_findings(raw_findings)

    routes: list[dict[str, Any]] = []
    for tier_key, tier_label in (
        ("admin_only_routes", "admin_only"),
        ("owner_scoped_routes", "owner_scoped"),
        ("authenticated_routes", "authenticated"),
        ("public_routes", "public"),
    ):
        for r in fa.get(tier_key, []):
            routes.append(
                {
                    "tier": r.get("access_tier", tier_label),
                    "method": r.get("method", "GET"),
                    "path": r.get("path", "/"),
                    "handler": r.get("handler", "-"),
                    "file": f"{r.get('file', '-')}:{r.get('line', 1)}",
                    "auth": ", ".join(r.get("auth_signals", [])) or "-",
                    "response_model": r.get("response_model") or "-",
                }
            )

    tier_counts = fa.get("tier_counts") or {
        "admin_only": len(fa.get("admin_only_routes", [])),
        "owner_scoped": len(fa.get("owner_scoped_routes", [])),
        "authenticated": len(fa.get("authenticated_routes", [])),
        "public": len(fa.get("public_routes", [])),
    }

    return {
        "target": _sanitize_target_path(str(audit_json.get("target", "unknown"))),
        "stack": "fastapi",
        "files_scanned": fa.get("files_scanned", 0),
        "tier_counts": tier_counts,
        "routes": routes,
        "findings": deduped,
        "merged_count": merged_count,
        "security_headers": fa.get("security_headers_detected", []),
    }


def build_markdown_summary(norm: dict[str, Any], score: int, grade: str) -> str:
    """Build a concise PR/Slack-ready Markdown summary for one-click clipboard copy."""
    sev = {"HIGH": 0, "MEDIUM": 0, "LOW": 0}
    for f in norm["findings"]:
        if f["severity"] in sev:
            sev[f["severity"]] += 1
    tc = norm["tier_counts"]
    lines = [
        f"## Defensive TDS Audit Summary — `{Path(norm['target']).name}` (`{norm['stack']}`)",
        f"- **Posture Score:** **{score}/100 ({grade})** (HIGH: {sev['HIGH']}, MEDIUM: {sev['MEDIUM']}, LOW: {sev['LOW']}, Deduped: {norm['merged_count']})",
        f"- **Routes Mapped:** {sum(tc.values())} (Admin-only: {tc.get('admin_only', 0)}, Owner-scoped: {tc.get('owner_scoped', 0)}, Authenticated: {tc.get('authenticated', 0)}, Public: {tc.get('public', 0)})",
        "",
        "### Top Findings",
    ]
    for f in sorted(norm["findings"], key=lambda x: -SEVERITY_RANK.get(x["severity"], 0))[:8]:
        lines.append(f"- **[{f['severity']}] `{f['rule_id']}`** (`{f['file']}`): {f['message']}")
    return "\n".join(lines)


def _svg_donut_chart(tier_counts: dict[str, int]) -> str:
    """Render an inline SVG donut chart for route access tiers."""
    segments = [
        ("admin_only", "Admin-only (403 RBAC)", "#ef4444"),
        ("owner_scoped", "Owner-scoped (403 IDOR)", "#f59e0b"),
        ("authenticated", "Authenticated (401)", "#3b82f6"),
        ("public", "Public", "#10b981"),
    ]
    total = sum(tier_counts.get(k, 0) for k, _, _ in segments)
    if total == 0:
        return '<div class="empty-note">No HTTP routes detected</div>'

    radius = 64
    circumference = 2 * math.pi * radius
    offset = 0.0
    circles: list[str] = []
    legend_rows: list[str] = []

    for key, label, color in segments:
        val = tier_counts.get(key, 0)
        if val <= 0:
            continue
        frac = val / total
        dash = frac * circumference
        circles.append(
            f'<circle cx="90" cy="90" r="{radius}" fill="transparent" '
            f'stroke="{color}" stroke-width="22" '
            f'stroke-dasharray="{dash:.2f} {circumference - dash:.2f}" '
            f'stroke-dashoffset="{-offset:.2f}" transform="rotate(-90 90 90)" />'
        )
        offset += dash
        legend_rows.append(
            f'<div class="legend-item">'
            f'<span class="legend-dot" style="background:{color}"></span>'
            f'<span class="legend-label">{_esc(label)}</span>'
            f'<strong class="legend-val">{val}</strong>'
            f"</div>"
        )

    return f"""
    <div class="donut-wrap">
      <svg viewBox="0 0 180 180" width="180" height="180" aria-label="Route Access Tiers">
        <circle class="donut-bg" cx="90" cy="90" r="{radius}" fill="transparent" stroke="#1e293b" stroke-width="22" />
        {"".join(circles)}
        <text class="donut-total" x="90" y="85" text-anchor="middle" font-size="26" font-weight="700">{total}</text>
        <text class="donut-sub" x="90" y="106" text-anchor="middle" font-size="11">ROUTES</text>
      </svg>
      <div class="legend-list">{"".join(legend_rows)}</div>
    </div>
    """


def collect_saved_benchmarks(audit_json: dict[str, Any], reports_dir: Path) -> list[dict[str, Any]]:
    """Dynamically load benchmark results (including provider, billing mode, tokens, and USD cost) from results.json."""
    results_file = reports_dir / "benchmarks" / "results.json"
    if not results_file.exists():
        return []

    raw = json.loads(results_file.read_text(encoding="utf-8"))
    criteria = build_ground_truth_criteria(audit_json)
    rows: list[dict[str, Any]] = []

    for entry in raw.get("entries", []):
        md_rel = entry.get("markdown_file", "")
        md_path = (ROOT / md_rel) if md_rel else None
        text = md_path.read_text(encoding="utf-8") if (md_path and md_path.exists()) else ""

        if criteria and text:
            scored = score_review_text(text, criteria)
            recall = scored["fact_recall_pct"]
            matched = f"{scored['matched_count']}/{scored['total_criteria']}"
            missed = ", ".join(scored["missed"]) if scored["missed"] else "None"
        else:
            recall = entry.get("fact_recall_pct", 0.0)
            matched = f"{entry.get('matched_count', 0)}/{entry.get('total_criteria', 0)}"
            missed_list = entry.get("missed") or []
            missed = ", ".join(missed_list) if missed_list else "None"

        in_t = entry.get("input_tokens")
        out_t = entry.get("output_tokens")
        th_t = entry.get("thinking_tokens")
        if in_t is not None or out_t is not None:
            tok_display = f"{in_t or 0:,} / {out_t or 0:,}" + (f" (+{th_t:,} think)" if th_t else "")
        else:
            tok_display = "-"

        rows.append(
            {
                "label": entry.get("label") or entry.get("model", "unknown"),
                "provider": entry.get("provider", "-"),
                "billing": entry.get("billing", "-"),
                "latency": entry.get("elapsed_display", "-"),
                "tokens": tok_display,
                "cost_display": entry.get("cost_display", "-"),
                "cost_note": entry.get("cost_note", ""),
                "recall": recall,
                "matched": matched,
                "missed": missed,
                "markdown": text,
            }
        )
    return rows


def collect_rlaif_artifacts(reports_dir: Path) -> dict[str, Any] | None:
    """Dynamically collect saved RLAIF/RLVR pilot, on-policy, and Base vs DPO eval JSONs."""
    rlaif_dir = reports_dir / "rlaif"
    if not rlaif_dir.exists():
        return None
    bundle: dict[str, Any] = {}
    for key, fname in (
        ("pilot", "pilot_summary.json"),
        ("onpolicy", "onpolicy_summary.json"),
        ("eval", "before_after_eval.json"),
    ):
        fpath = rlaif_dir / fname
        if fpath.exists():
            try:
                bundle[key] = json.loads(fpath.read_text(encoding="utf-8"))
            except (OSError, json.JSONDecodeError):
                continue
    return bundle or None


def _render_rlaif_section(rlaif_summary: dict[str, Any] | None) -> str:
    if not rlaif_summary:
        return ""

    stage_rows: list[str] = []
    cum_cost = 0.0
    for label, key in (("1차 Teacher + 합성 오답", "pilot"), ("2차 On-Policy (로컬 7B 학생)", "onpolicy")):
        item = rlaif_summary.get(key)
        if not isinstance(item, dict):
            continue
        cfg = item.get("config") or {}
        met = item.get("metrics") or {}
        usg = item.get("usage") or {}
        cost = float(usg.get("total_cost_usd") or 0.0)
        cum_cost += cost
        in_tok = int(usg.get("total_input_tokens") or 0)
        out_tok = int(usg.get("total_output_tokens") or 0)
        think_tok = int(usg.get("total_thinking_tokens") or 0)
        gold_n = int(met.get("gold_agreement_count") or 0)
        pairs_n = int(met.get("pairs_generated") or 0)
        agr = met.get("agreement_rate_pct")
        agr_disp = f"{gold_n}/{pairs_n} ({agr}%)" if agr is not None else f"{gold_n}/{pairs_n}"
        rlvr_disp = f"{met.get('avg_chosen_rlvr', 0):.4f} vs {met.get('avg_rejected_rlvr', 0):.4f}"
        models_disp = f"{cfg.get('teacher_model', '-')} / {cfg.get('judge_model', '-')}"
        stage_rows.append(
            f"<tr>"
            f"<td><strong>{_esc(label)}</strong></td>"
            f"<td><code>{_esc(models_disp)}</code></td>"
            f"<td><strong>{_esc(agr_disp)}</strong></td>"
            f"<td><code>{_esc(rlvr_disp)}</code></td>"
            f"<td><code>{in_tok:,} / {out_tok:,} (+{think_tok:,} think)</code></td>"
            f"<td><strong>${cost:.6f}</strong></td>"
            f"</tr>"
        )

    eval_html = ""
    ev = rlaif_summary.get("eval")
    if isinstance(ev, dict):
        agg = ev.get("aggregates") or {}
        base_avg = float(agg.get("base_avg_rlvr") or 0.0)
        dpo_avg = float(agg.get("dpo_avg_rlvr") or 0.0)
        delta_avg = float(agg.get("delta_avg_rlvr") or (dpo_avg - base_avg))
        sc_rows: list[str] = []
        for sc in ev.get("scenarios") or []:
            b_rlvr = (sc.get("base") or {}).get("rlvr") or {}
            d_rlvr = (sc.get("dpo") or {}).get("rlvr") or {}
            b_sc = float(b_rlvr.get("total_score") or 0.0)
            d_sc = float(d_rlvr.get("total_score") or 0.0)
            b_fr = float(b_rlvr.get("fact_recall") or 0.0) * 100
            d_fr = float(d_rlvr.get("fact_recall") or 0.0) * 100
            b_tr = "truncated" if b_rlvr.get("truncated") else "complete"
            d_tr = "truncated" if d_rlvr.get("truncated") else "complete"
            sc_rows.append(
                f"<tr>"
                f"<td><code>{_esc(sc.get('scenario_id', '-'))}</code></td>"
                f"<td><code>{_esc(sc.get('stack', '-'))}</code></td>"
                f"<td>{b_sc:.3f} ({b_fr:.0f}% · {_esc(b_tr)})</td>"
                f"<td><strong>{d_sc:.3f}</strong> ({d_fr:.0f}% · {_esc(d_tr)})</td>"
                f"<td><code>{d_sc - b_sc:+.3f}</code></td>"
                f"</tr>"
            )
        eval_html = f"""
          <h3 style="margin:18px 0 10px;font-size:15px;color:#38bdf8;">
            Unseen Held-Out A/B Evaluation: Base vs ChatML QLoRA DPO ({_esc(ev.get('base_model', '1.5B'))})
          </h3>
          <div class="bench-list" style="margin-bottom:14px">
            <div class="bench-row">
              <div class="bench-meta"><strong>Base Model Avg RLVR</strong><span>{base_avg:.4f}</span></div>
              <div class="bar-track"><div class="bar-fill" style="width:{min(100, base_avg * 100):.1f}%;background:var(--med)">{base_avg:.3f}</div></div>
            </div>
            <div class="bench-row">
              <div class="bench-meta"><strong>ChatML DPO Adapter Avg RLVR</strong><span>{dpo_avg:.4f} ({delta_avg:+.4f})</span></div>
              <div class="bar-track"><div class="bar-fill" style="width:{min(100, dpo_avg * 100):.1f}%;background:var(--ok)">{dpo_avg:.3f}</div></div>
            </div>
          </div>
          <div class="table-wrap">
            <table>
              <thead>
                <tr><th>Held-Out Scenario</th><th>Stack</th><th>Base RLVR (Recall · Status)</th><th>DPO RLVR (Recall · Status)</th><th>Delta</th></tr>
              </thead>
              <tbody>{"".join(sc_rows)}</tbody>
            </table>
          </div>
        """

    stage_table = ""
    if stage_rows:
        stage_table = f"""
          <div class="table-wrap">
            <table>
              <thead>
                <tr>
                  <th>RLAIF Stage</th>
                  <th>Teacher / Judge Models</th>
                  <th>Gold Agreement</th>
                  <th>Avg RLVR (Chosen vs Rejected)</th>
                  <th>Measured Tokens (In / Out / Think)</th>
                  <th>API Cost (USD)</th>
                </tr>
              </thead>
              <tbody>{"".join(stage_rows)}</tbody>
            </table>
          </div>
          <div class="policy-note" style="margin-top:12px">
            <strong>Cumulative RLAIF API Spend:</strong> <code>${cum_cost:.6f}</code> (hard cap enforced via <code>--budget-usd</code>).
          </div>
        """

    return f"""
    <section class="card">
      <h2>Defensive RLAIF + RLVR &amp; Local QLoRA DPO Alignment</h2>
      {stage_table}
      {eval_html}
    </section>
    """


def render_html_report(
    audit_json: dict[str, Any],
    *,
    benchmarks: list[dict[str, Any]] | None = None,
    rlaif_summary: dict[str, Any] | None = None,
    test_summary: dict[str, Any] | None = None,
    title: str = "Defensive TDS Security Audit Report",
    live_dashboard: bool = False,
) -> str:
    """Render a complete, self-contained HTML security report (or live dashboard shell)."""
    norm = _normalize_audit_data(audit_json)
    findings = norm["findings"]
    routes = norm["routes"]
    tier_counts = norm["tier_counts"]
    merged_count = norm["merged_count"]
    score, grade = compute_posture_score(findings)
    md_summary = build_markdown_summary(norm, score, grade)

    sev_counts = {"HIGH": 0, "MEDIUM": 0, "LOW": 0}
    for f in findings:
        sev = f["severity"]
        if sev in sev_counts:
            sev_counts[sev] += 1

    generated_at = datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M UTC")
    target_name = Path(norm["target"]).name or norm["target"]
    donut_svg = _svg_donut_chart(tier_counts)

    finding_rows_html = []
    for f in sorted(findings, key=lambda x: -SEVERITY_RANK.get(x["severity"], 0)):
        sev = f["severity"]
        finding_rows_html.append(
            f'<tr data-sev="{_esc(sev)}">'
            f'<td><span class="badge sev-{_esc(sev.lower())}">{_esc(sev)}</span></td>'
            f'<td><code>{_esc(f["source"])}</code></td>'
            f'<td><code>{_esc(f["rule_id"])}</code></td>'
            f'<td><code>{_esc(f["file"])}</code></td>'
            f'<td>{_esc(f["message"])}</td>'
            f"</tr>"
        )
    if not finding_rows_html:
        finding_rows_html.append('<tr><td colspan="5" class="empty-note">0 security findings detected.</td></tr>')

    route_rows_html = []
    for r in routes:
        tier = r["tier"]
        route_rows_html.append(
            f'<tr data-tier="{_esc(tier)}">'
            f'<td><span class="badge tier-{_esc(tier)}">{_esc(tier)}</span></td>'
            f'<td><strong>{_esc(r["method"])}</strong></td>'
            f'<td><code>{_esc(r["path"])}</code></td>'
            f'<td><code>{_esc(r["handler"])}</code></td>'
            f'<td><code>{_esc(r["auth"])}</code></td>'
            f'<td><code>{_esc(r["file"])}</code></td>'
            f"</tr>"
        )
    if not route_rows_html:
        route_rows_html.append('<tr><td colspan="6" class="empty-note">No route inventory entries.</td></tr>')

    bench_section = ""
    if benchmarks:
        bar_rows = []
        cost_table_rows = []
        tab_buttons = []
        tab_panels = []
        default_tab = max(range(len(benchmarks)), key=lambda i: (benchmarks[i]["recall"], -i))
        for idx, b in enumerate(benchmarks):
            color = "#10b981" if b["recall"] >= 100 else "#f59e0b"
            billing_tag = b.get("billing", "-")
            cost_disp = b.get("cost_display", "-")
            provider_tag = b.get("provider", "-")
            tokens_disp = b.get("tokens", "-")
            bar_rows.append(
                f'<div class="bench-row">'
                f'<div class="bench-meta"><strong>{_esc(b["label"])}</strong>'
                f'<span>{_esc(b["latency"])} · <code>{_esc(billing_tag)}</code> · '
                f'<strong>{_esc(cost_disp)}</strong> · {_esc(b["matched"])} · '
                f'Missed: <code>{_esc(b["missed"])}</code></span></div>'
                f'<div class="bar-track"><div class="bar-fill" style="width:{b["recall"]}%;background:{color}">'
                f'{b["recall"]}%</div></div></div>'
            )
            cost_table_rows.append(
                f"<tr>"
                f'<td><strong>{_esc(b["label"])}</strong></td>'
                f'<td><code>{_esc(provider_tag)}</code></td>'
                f'<td><span class="badge tier-authenticated">{_esc(billing_tag)}</span></td>'
                f'<td>{_esc(b["latency"])}</td>'
                f'<td><code>{_esc(tokens_disp)}</code></td>'
                f'<td><strong>{_esc(cost_disp)}</strong></td>'
                f'<td><strong>{b["recall"]}%</strong> ({_esc(b["matched"])})</td>'
                f"</tr>"
            )
            active_cls = " active" if idx == default_tab else ""
            tab_buttons.append(
                f'<button class="tab-btn{active_cls}" onclick="showTab({idx})">{_esc(b["label"])}</button>'
            )
            tab_panels.append(
                f'<div class="review-box{active_cls}" id="review-tab-{idx}">'
                f'{render_safe_markdown(b["markdown"])}</div>'
            )

        bench_section = f"""
        <section class="card">
          <h2>AI Defensive Reviewer Benchmark (Fact Recall, Latency &amp; Cost)</h2>
          <div class="bench-list">{"".join(bar_rows)}</div>
          <div class="table-wrap" style="margin-bottom:16px">
            <table>
              <thead>
                <tr>
                  <th>Model &amp; Hosting</th>
                  <th>Provider</th>
                  <th>Billing</th>
                  <th>Latency</th>
                  <th>Tokens (In / Out)</th>
                  <th>Est. Cost (USD)</th>
                  <th>Fact Recall</th>
                </tr>
              </thead>
              <tbody>{"".join(cost_table_rows)}</tbody>
            </table>
          </div>
          <div class="policy-note">
            <strong>Vendor-Agnostic Model Lifecycle &amp; Cost Governance (<code>tds_models.yaml</code>):</strong>
            <ul>
              <li><strong>벤더 중립 교체:</strong> OpenAI, Anthropic, Gemini, OpenRouter 또는 임대 GPU(vLLM/Ollama) 모두 코드 수정 없이 <code>tds_models.yaml</code> 프로파일로 교체하며, 토큰 과금(<code>token</code>)과 시간 임대(<code>hourly</code>) 비용을 통합 추적합니다.</li>
              <li><strong>로컬 모델 최신화:</strong> 동일한 파라미터/VRAM 체급이라도 세대가 올라가면 보안 추론·JSON 정확도가 향상되므로, 구버전 방치 시 실질적 성능 손해가 발생합니다. 주기적으로 <code>benchmark_reviewers.py</code>로 재평가하세요.</li>
              <li><strong>상용 모델 Deprecation 대비:</strong> 상용 API는 지원 종료(Deprecation/Sunset)로 호출이 중단될 수 있으므로, 모델 ID와 단가를 <code>tds_models.yaml</code>로 분리하고 교체 전 동일 기준으로 회귀 검증해야 합니다.</li>
            </ul>
          </div>
          <div class="tabs-bar">{"".join(tab_buttons)}</div>
          {"".join(tab_panels)}
        </section>
        """

    test_kpi_val = "Not Run"
    test_kpi_sub = "Click Run Pytest or pass --passed-tests"
    if test_summary:
        passed = test_summary.get("passed", 0)
        total = test_summary.get("total", passed)
        test_kpi_val = f"{passed}/{total}"
        test_kpi_sub = test_summary.get("note", "Defensive TDS Suite")

    dedup_note = f" · {merged_count} duplicate(s) merged" if merged_count > 0 else ""

    live_bar = ""
    if live_dashboard:
        live_bar = """
        <section class="card live-controls">
          <h2>Live Defensive TDS Control Panel</h2>
          <div class="controls-grid">
            <input id="repoPathInput" type="text" value="external_targets/full-stack-fastapi-template/backend/app" placeholder="Target repo relative path..." />
            <select id="stackSelect">
              <option value="auto" selected>Auto-detect (Polyglot)</option>
              <option value="polyglot">Polyglot (All Stacks + Infra/IaC)</option>
              <option value="fastapi">FastAPI</option>
              <option value="flask">Flask</option>
              <option value="django">Django / DRF</option>
              <option value="nextjs">Next.js</option>
              <option value="express_nestjs">Express / NestJS</option>
              <option value="spring_boot">Spring Boot (Java/Kotlin)</option>
              <option value="go_web">Go (Gin/Echo/Fiber/net/http)</option>
              <option value="aspnet_core">ASP.NET Core (C#)</option>
              <option value="rails">Ruby on Rails</option>
              <option value="laravel">PHP / Laravel</option>
              <option value="rust_web">Rust (Axum/Actix)</option>
              <option value="infra_iac">Infra / IaC (Docker/K8s/TF)</option>
            </select>
            <button class="btn primary" onclick="runLiveAudit()">Run Live Audit</button>
            <button class="btn secondary" onclick="runLocalTests()">Run Pytest Suite</button>
            <a class="btn outline" id="exportHtmlBtn" href="/api/export/html">Download HTML Report</a>
            <a class="btn outline" id="exportSarifBtn" href="/api/export/sarif">Download SARIF 2.1.0</a>
          </div>
          <div id="liveStatus" class="status-line">Ready. Enter a workspace-relative repository path and click Run Live Audit.</div>
        </section>
        """

    live_js = """
    async function runLiveAudit() {
      const statusEl = document.getElementById('liveStatus');
      const repo = document.getElementById('repoPathInput').value.trim();
      const stack = document.getElementById('stackSelect').value;
      statusEl.textContent = 'Running defensive AST & multi-stack audit on ' + repo + ' ...';
      try {
        const resp = await fetch('/api/audit', {
          method: 'POST',
          headers: { 'Content-Type': 'application/json' },
          body: JSON.stringify({ repo_path: repo, stack: stack })
        });
        const data = await resp.json();
        if (!resp.ok) {
          statusEl.textContent = 'Error: ' + (data.detail || resp.statusText);
          return;
        }
        statusEl.textContent = 'Audit completed! Reloading report view...';
        window.location.href = '/?repo=' + encodeURIComponent(repo) + '&stack=' + encodeURIComponent(stack);
      } catch (err) {
        statusEl.textContent = 'Request failed: ' + err;
      }
    }

    async function runLocalTests() {
      const statusEl = document.getElementById('liveStatus');
      statusEl.textContent = 'Running local Defensive TDS pytest suite ...';
      try {
        const resp = await fetch('/api/run-tests', { method: 'POST' });
        const data = await resp.json();
        statusEl.textContent = (data.passed ? '[PASS] ' : '[FAIL] ') + data.summary;
      } catch (err) {
        statusEl.textContent = 'Test execution failed: ' + err;
      }
    }
    """ if live_dashboard else ""

    export_json_safe = dict(audit_json)
    if "target" in export_json_safe:
        export_json_safe["target"] = _sanitize_target_path(str(export_json_safe["target"]))
    if "target_root" in export_json_safe:
        export_json_safe["target_root"] = _sanitize_target_path(str(export_json_safe["target_root"]))
    raw_json_str = json.dumps(export_json_safe, indent=2, ensure_ascii=False).replace("</", "<\\/")
    md_summary_str = json.dumps(md_summary, ensure_ascii=False).replace("</", "<\\/")

    return f"""<!DOCTYPE html>
<html lang="ko">
<head>
  <meta charset="UTF-8" />
  <meta name="viewport" content="width=device-width, initial-scale=1.0" />
  <title>{_esc(title)} — {_esc(target_name)}</title>
  <style>
    :root {{
      --bg: #0b1120; --surface: #111827; --surface-2: #1e293b;
      --border: #263248; --text: #f8fafc; --muted: #94a3b8;
      --accent: #38bdf8; --high: #ef4444; --med: #f59e0b; --low: #3b82f6; --ok: #10b981;
    }}
    * {{ box-sizing: border-box; }}
    body {{
      margin: 0; font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, sans-serif;
      background: var(--bg); color: var(--text); line-height: 1.55;
    }}
    .container {{ max-width: 1200px; margin: 0 auto; padding: 28px 20px 64px; }}
    header {{
      display: flex; flex-wrap: wrap; justify-content: space-between; align-items: flex-end;
      gap: 16px; border-bottom: 1px solid var(--border); padding-bottom: 18px; margin-bottom: 24px;
    }}
    header h1 {{ margin: 0 0 6px; font-size: 24px; letter-spacing: -0.02em; }}
    .subtitle {{ color: var(--muted); font-size: 13px; }}
    .actions {{ display: flex; gap: 8px; flex-wrap: wrap; }}
    .btn {{
      border: 1px solid var(--border); background: var(--surface-2); color: var(--text);
      padding: 8px 14px; border-radius: 8px; font-size: 13px; cursor: pointer; text-decoration: none;
      font-weight: 600; transition: opacity 0.15s;
    }}
    .btn:hover {{ opacity: 0.88; }}
    .btn.primary {{ background: #0284c7; border-color: #0ea5e9; }}
    .btn.secondary {{ background: #0f766e; border-color: #14b8a6; }}
    .btn.outline {{ background: transparent; }}
    .kpi-grid {{
      display: grid; grid-template-columns: repeat(auto-fit, minmax(210px, 1fr));
      gap: 14px; margin-bottom: 22px;
    }}
    .kpi {{
      background: var(--surface); border: 1px solid var(--border); border-radius: 12px; padding: 16px 18px;
    }}
    .kpi-label {{ color: var(--muted); font-size: 12px; text-transform: uppercase; letter-spacing: 0.05em; }}
    .kpi-value {{ font-size: 28px; font-weight: 800; margin: 6px 0 4px; }}
    .kpi-sub {{ color: var(--muted); font-size: 12px; }}
    .grade-A, .grade-B {{ color: var(--ok); }}
    .grade-C {{ color: var(--med); }}
    .grade-D, .grade-F {{ color: var(--high); }}
    .two-col {{ display: grid; grid-template-columns: 1fr 1fr; gap: 18px; margin-bottom: 20px; }}
    @media (max-width: 860px) {{ .two-col {{ grid-template-columns: 1fr; }} }}
    .card {{
      background: var(--surface); border: 1px solid var(--border); border-radius: 12px;
      padding: 20px; margin-bottom: 20px;
    }}
    .card h2 {{ margin: 0 0 14px; font-size: 16px; color: #e2e8f0; }}
    .donut-wrap {{ display: flex; align-items: center; gap: 24px; flex-wrap: wrap; }}
    .legend-list {{ flex: 1; min-width: 190px; display: flex; flex-direction: column; gap: 10px; }}
    .legend-item {{ display: flex; align-items: center; gap: 10px; font-size: 13px; }}
    .legend-dot {{ width: 11px; height: 11px; border-radius: 50%; flex-shrink: 0; }}
    .legend-label {{ color: var(--muted); flex: 1; }}
    .donut-total {{ fill: #f8fafc; }}
    .donut-sub {{ fill: #94a3b8; }}
    .sev-bars {{ display: flex; flex-direction: column; gap: 12px; }}
    .bar-track {{ background: var(--surface-2); border-radius: 999px; height: 22px; overflow: hidden; }}
    .bar-fill {{
      height: 100%; display: flex; align-items: center; justify-content: flex-end;
      padding-right: 10px; font-size: 11px; font-weight: 700; color: #0b1120; min-width: 34px;
    }}
    .bar-fill.zero {{ min-width: 0; width: 0 !important; padding: 0; background: transparent !important; color: transparent; }}
    .toolbar {{ display: flex; gap: 8px; flex-wrap: wrap; align-items: center; margin-bottom: 12px; }}
    .filter-btn {{
      background: var(--surface-2); border: 1px solid var(--border); color: var(--muted);
      padding: 5px 11px; border-radius: 999px; font-size: 12px; cursor: pointer;
    }}
    .filter-btn.active {{ background: #0284c7; border-color: #38bdf8; color: #fff; }}
    .search-input {{
      margin-left: auto; background: var(--bg); border: 1px solid var(--border); color: var(--text);
      padding: 6px 12px; border-radius: 8px; font-size: 13px; min-width: 220px;
    }}
    .table-wrap {{ overflow-x: auto; }}
    table {{ width: 100%; border-collapse: collapse; font-size: 13px; }}
    th, td {{ text-align: left; padding: 10px 12px; border-bottom: 1px solid var(--border); vertical-align: top; }}
    th {{ color: var(--muted); font-size: 11px; text-transform: uppercase; letter-spacing: 0.04em; }}
    code {{
      background: #1e293b; padding: 2px 6px; border-radius: 5px; font-size: 12px; color: #bae6fd;
    }}
    .badge {{
      display: inline-block; padding: 2px 8px; border-radius: 999px; font-size: 11px; font-weight: 700;
    }}
    .sev-high {{ background: rgba(239,68,68,.18); color: #fca5a5; border: 1px solid rgba(239,68,68,.4); }}
    .sev-medium {{ background: rgba(245,158,11,.18); color: #fcd34d; border: 1px solid rgba(245,158,11,.4); }}
    .sev-low {{ background: rgba(59,130,246,.18); color: #93c5fd; border: 1px solid rgba(59,130,246,.4); }}
    .tier-admin_only {{ background: rgba(239,68,68,.18); color: #fca5a5; }}
    .tier-owner_scoped {{ background: rgba(245,158,11,.18); color: #fcd34d; }}
    .tier-authenticated, .tier-protected {{ background: rgba(59,130,246,.18); color: #93c5fd; }}
    .tier-public {{ background: rgba(16,185,129,.18); color: #6ee7b7; }}
    .bench-list {{ display: flex; flex-direction: column; gap: 12px; margin-bottom: 16px; }}
    .policy-note {{
      background: rgba(56,189,248,.08); border: 1px solid rgba(56,189,248,.28);
      border-radius: 8px; padding: 12px 14px; margin-bottom: 14px; font-size: 12.5px; color: #cbd5e1;
    }}
    .policy-note ul {{ margin: 6px 0 0; padding-left: 18px; }}
    .policy-note li {{ margin-bottom: 4px; }}
    .bench-meta {{ display: flex; justify-content: space-between; font-size: 13px; margin-bottom: 5px; flex-wrap: wrap; gap: 8px; }}
    .bench-meta span {{ color: var(--muted); }}
    .tabs-bar {{ display: flex; gap: 8px; flex-wrap: wrap; margin-bottom: 10px; }}
    .tab-btn {{
      background: var(--surface-2); border: 1px solid var(--border); color: var(--muted);
      padding: 6px 12px; border-radius: 8px; font-size: 12px; cursor: pointer;
    }}
    .tab-btn.active {{ background: #1d4ed8; color: #fff; border-color: #60a5fa; }}
    .review-box {{
      display: none; background: var(--bg); border: 1px solid var(--border); border-radius: 8px;
      padding: 16px 18px; font-size: 13.5px; max-height: 400px; overflow-y: auto; color: #e2e8f0;
    }}
    .review-box.active {{ display: block; }}
    .review-box h3 {{ margin: 14px 0 8px; font-size: 15px; color: #38bdf8; border-bottom: 1px solid var(--border); padding-bottom: 4px; }}
    .review-box h3:first-child {{ margin-top: 0; }}
    .review-box h4 {{ margin: 12px 0 6px; font-size: 14px; color: #f8fafc; }}
    .review-box p {{ margin: 6px 0; }}
    .review-box ul {{ margin: 6px 0 10px; padding-left: 20px; }}
    .review-box li {{ margin-bottom: 5px; }}
    .review-box pre.md-code {{
      background: #111827; border: 1px solid var(--border); border-radius: 6px; padding: 10px;
      overflow-x: auto; font-size: 12px; color: #cbd5e1;
    }}
    .review-box table.md-table {{ margin: 10px 0; font-size: 12.5px; }}
    .controls-grid {{ display: flex; gap: 8px; flex-wrap: wrap; align-items: center; }}
    .controls-grid input, .controls-grid select {{
      background: var(--bg); border: 1px solid var(--border); color: var(--text);
      padding: 8px 12px; border-radius: 8px; font-size: 13px;
    }}
    .controls-grid input {{ flex: 1; min-width: 260px; }}
    .status-line {{ margin-top: 10px; font-size: 12.5px; color: var(--accent); }}
    .empty-note {{ color: var(--muted); text-align: center; padding: 18px; }}
    @media print {{
      body {{ background: #fff; color: #0f172a; }}
      .card, .kpi {{ background: #fff; border-color: #cbd5e1; break-inside: avoid; }}
      .card h2 {{ color: #0f172a; }}
      .donut-total {{ fill: #0f172a; }}
      .donut-sub {{ fill: #475569; }}
      .donut-bg {{ stroke: #e2e8f0; }}
      code {{ background: #f1f5f9; color: #0f172a; }}
      .review-box {{ max-height: none !important; overflow: visible !important; background: #fff; color: #0f172a; border-color: #cbd5e1; }}
      .review-box h3, .review-box h4 {{ color: #0f172a; }}
      .actions, .toolbar, .live-controls {{ display: none !important; }}
    }}
  </style>
</head>
<body>
  <div class="container">
    <header>
      <div>
        <h1>{_esc(title)}</h1>
        <div class="subtitle">
          Target: <code>{_esc(norm["target"])}</code> · Stack: <code>{_esc(norm["stack"])}</code> · Generated: {_esc(generated_at)}
        </div>
      </div>
      <div class="actions">
        <button class="btn" id="copyMdBtn" onclick="copyMarkdown()">Copy Markdown</button>
        <button class="btn" onclick="downloadJson()">Export JSON</button>
        <button class="btn primary" onclick="window.print()">Print / Save PDF</button>
      </div>
    </header>

    {live_bar}

    <section class="kpi-grid">
      <div class="kpi">
        <div class="kpi-label">Defensive Posture Score</div>
        <div class="kpi-value grade-{grade}">{score} / 100 ({grade})</div>
        <div class="kpi-sub">HIGH: {sev_counts["HIGH"]} · MEDIUM: {sev_counts["MEDIUM"]} · LOW: {sev_counts["LOW"]}{dedup_note}</div>
      </div>
      <div class="kpi">
        <div class="kpi-label">Files &amp; Routes Audited</div>
        <div class="kpi-value">{norm["files_scanned"]} / {sum(tier_counts.values())}</div>
        <div class="kpi-sub">Files scanned / HTTP routes mapped</div>
      </div>
      <div class="kpi">
        <div class="kpi-label">RBAC &amp; Ownership Guards</div>
        <div class="kpi-value">{tier_counts.get("admin_only", 0)} / {tier_counts.get("owner_scoped", 0)}</div>
        <div class="kpi-sub">Admin-only (403) / Owner-scoped (403)</div>
      </div>
      <div class="kpi">
        <div class="kpi-label">Defensive TDS Test Suite</div>
        <div class="kpi-value" style="color:var(--ok)">{_esc(test_kpi_val)}</div>
        <div class="kpi-sub">{_esc(test_kpi_sub)}</div>
      </div>
    </section>

    <div class="two-col">
      <section class="card">
        <h2>Route Access-Tier Distribution</h2>
        {donut_svg}
      </section>
      <section class="card">
        <h2>Findings by Severity (Deduplicated)</h2>
        <div class="sev-bars">
          <div>
            <div class="bench-meta"><strong>HIGH (CI Blocker)</strong><span>{sev_counts["HIGH"]}</span></div>
            <div class="bar-track"><div class="bar-fill{' zero' if sev_counts['HIGH'] == 0 else ''}" style="width:{min(100, sev_counts['HIGH'] * 25)}%;background:var(--high)">{sev_counts["HIGH"]}</div></div>
          </div>
          <div>
            <div class="bench-meta"><strong>MEDIUM (Defense-in-Depth)</strong><span>{sev_counts["MEDIUM"]}</span></div>
            <div class="bar-track"><div class="bar-fill{' zero' if sev_counts['MEDIUM'] == 0 else ''}" style="width:{min(100, sev_counts['MEDIUM'] * 20)}%;background:var(--med)">{sev_counts["MEDIUM"]}</div></div>
          </div>
          <div>
            <div class="bench-meta"><strong>LOW (Hardening)</strong><span>{sev_counts["LOW"]}</span></div>
            <div class="bar-track"><div class="bar-fill{' zero' if sev_counts['LOW'] == 0 else ''}" style="width:{min(100, sev_counts['LOW'] * 12)}%;background:var(--low)">{sev_counts["LOW"]}</div></div>
          </div>
        </div>
      </section>
    </div>

    <section class="card">
      <h2>Security Findings ({len(findings)})</h2>
      <div class="toolbar">
        <button class="filter-btn active" onclick="filterFindings('ALL', this)">All ({len(findings)})</button>
        <button class="filter-btn" onclick="filterFindings('HIGH', this)">HIGH ({sev_counts["HIGH"]})</button>
        <button class="filter-btn" onclick="filterFindings('MEDIUM', this)">MEDIUM ({sev_counts["MEDIUM"]})</button>
        <button class="filter-btn" onclick="filterFindings('LOW', this)">LOW ({sev_counts["LOW"]})</button>
        <input class="search-input" type="search" placeholder="Filter findings..." oninput="searchTable('findingsTable', this.value)" />
      </div>
      <div class="table-wrap">
        <table id="findingsTable">
          <thead><tr><th>Severity</th><th>Engine</th><th>Rule ID</th><th>Location</th><th>Remediation Guidance</th></tr></thead>
          <tbody>{"".join(finding_rows_html)}</tbody>
        </table>
      </div>
    </section>

    <section class="card">
      <h2>Route Access-Tier Inventory ({len(routes)})</h2>
      <div class="toolbar">
        <button class="filter-btn active" onclick="filterRoutes('ALL', this)">All ({len(routes)})</button>
        <button class="filter-btn" onclick="filterRoutes('admin_only', this)">Admin-only ({tier_counts.get("admin_only", 0)})</button>
        <button class="filter-btn" onclick="filterRoutes('owner_scoped', this)">Owner-scoped ({tier_counts.get("owner_scoped", 0)})</button>
        <button class="filter-btn" onclick="filterRoutes('authenticated', this)">Authenticated ({tier_counts.get("authenticated", 0)})</button>
        <button class="filter-btn" onclick="filterRoutes('public', this)">Public ({tier_counts.get("public", 0)})</button>
        <input class="search-input" type="search" placeholder="Filter routes..." oninput="searchTable('routesTable', this.value)" />
      </div>
      <div class="table-wrap">
        <table id="routesTable">
          <thead><tr><th>Tier</th><th>Method</th><th>Path</th><th>Handler</th><th>Auth Signals</th><th>Location</th></tr></thead>
          <tbody>{"".join(route_rows_html)}</tbody>
        </table>
      </div>
    </section>

    {bench_section}
    {_render_rlaif_section(rlaif_summary)}
  </div>

  <script id="auditRawJson" type="application/json">{raw_json_str}</script>
  <script id="auditMdSummary" type="application/json">{md_summary_str}</script>
  <script>
    const tableState = {{
      findingsTable: {{ attr: 'sev', filter: 'ALL', query: '' }},
      routesTable: {{ attr: 'tier', filter: 'ALL', query: '' }}
    }};
    function applyTableFilter(tableId) {{
      const st = tableState[tableId];
      document.querySelectorAll('#' + tableId + ' tbody tr').forEach(tr => {{
        const matchFilter = (st.filter === 'ALL' || tr.dataset[st.attr] === st.filter);
        const matchQuery = (!st.query || tr.textContent.toLowerCase().includes(st.query));
        tr.style.display = (matchFilter && matchQuery) ? '' : 'none';
      }});
    }}
    function filterFindings(sev, btn) {{
      btn.parentElement.querySelectorAll('.filter-btn').forEach(b => b.classList.remove('active'));
      btn.classList.add('active');
      tableState.findingsTable.filter = sev;
      applyTableFilter('findingsTable');
    }}
    function filterRoutes(tier, btn) {{
      btn.parentElement.querySelectorAll('.filter-btn').forEach(b => b.classList.remove('active'));
      btn.classList.add('active');
      tableState.routesTable.filter = tier;
      applyTableFilter('routesTable');
    }}
    function searchTable(tableId, query) {{
      tableState[tableId].query = query.toLowerCase();
      applyTableFilter(tableId);
    }}
    function showTab(idx) {{
      document.querySelectorAll('.tab-btn').forEach((b, i) => b.classList.toggle('active', i === idx));
      document.querySelectorAll('.review-box').forEach((p, i) => p.classList.toggle('active', i === idx));
    }}
    function downloadJson() {{
      const raw = document.getElementById('auditRawJson').textContent;
      const blob = new Blob([raw], {{ type: 'application/json' }});
      const url = URL.createObjectURL(blob);
      const a = document.createElement('a');
      a.href = url; a.download = 'defensive_tds_audit.json'; a.click();
      URL.revokeObjectURL(url);
    }}
    async function copyMarkdown() {{
      const md = JSON.parse(document.getElementById('auditMdSummary').textContent);
      const btn = document.getElementById('copyMdBtn');
      try {{
        await navigator.clipboard.writeText(md);
        btn.textContent = 'Copied!';
        setTimeout(() => {{ btn.textContent = 'Copy Markdown'; }}, 1800);
      }} catch (e) {{
        prompt('Copy Markdown summary:', md);
      }}
    }}
    {live_js}
  </script>
</body>
</html>
"""


def main() -> int:
    parser = argparse.ArgumentParser(description="Generate a standalone interactive HTML Defensive TDS report.")
    parser.add_argument("--audit-json", type=Path, required=True, help="Input audit JSON report")
    parser.add_argument("--out", type=Path, default=Path("reports/defensive_tds_report.html"))
    parser.add_argument("--include-benchmarks", action="store_true", help="Embed saved model benchmarks if available")
    parser.add_argument("--include-rlaif", action="store_true", help="Embed saved RLAIF/RLVR & DPO eval results if available")
    parser.add_argument("--passed-tests", type=int, default=None)
    parser.add_argument("--total-tests", type=int, default=None)
    args = parser.parse_args()

    audit_path = args.audit_json if args.audit_json.is_absolute() else (ROOT / args.audit_json)
    audit_data = json.loads(audit_path.read_text(encoding="utf-8"))
    benchmarks = collect_saved_benchmarks(audit_data, ROOT / "reports") if args.include_benchmarks else None
    rlaif_summary = collect_rlaif_artifacts(ROOT / "reports") if args.include_rlaif else None
    test_summary = (
        {
            "passed": args.passed_tests,
            "total": args.total_tests if args.total_tests is not None else args.passed_tests,
            "note": "Local + PostgreSQL 16 Template Suites",
        }
        if args.passed_tests is not None
        else None
    )
    html_out = render_html_report(
        audit_data,
        benchmarks=benchmarks,
        rlaif_summary=rlaif_summary,
        test_summary=test_summary,
    )
    out_path = args.out if args.out.is_absolute() else (ROOT / args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(html_out, encoding="utf-8")
    print(f"[html_report] Generated standalone report -> {out_path} ({len(html_out):,} bytes)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
