"""Deterministic Verifiable Reward (RLVR) & Failure-Mode Analyzer for English Defensive Code Reviews.

Zero LLM calls ($0), 100% reproducible. Evaluates 6 verifiable dimensions:
  1. high_fact_recall        (0.40): exact recall of every HIGH finding (file + defensive concept)
  2. overall_fact_recall     (0.25): recall across all findings (HIGH + MEDIUM + LOW)
  3. location_grounding      (0.15): fraction of ground-truth file:line citations grounded in text
  4. stack_test_consistency  (0.10): stack-appropriate defensive test framework (penalizes cross-stack mismatch)
  5. structural_completeness (0.10): 3 required sections + non-truncated + balanced code fences
  6. hallucination_slop_pen  (-0.25 max): invented TDS-* rule IDs not in input + repetitive filler
"""

from __future__ import annotations

import re
from dataclasses import asdict, dataclass
from typing import Any

TEACHER_SYSTEM_PROMPT_EN = """You are a senior defensive application security engineer writing a grounded, concise English secure code review from a deterministic static security audit JSON.
Strict Rules:
1. Cover EVERY finding in the JSON with its exact `file:line` and `rule_id`. Never omit HIGH findings and never invent rule IDs or issues absent from the JSON.
2. Strictly defensive: never generate exploit payloads or offensive attack steps. Provide concrete defensive code patches and stack-native defensive CI test assertions only.
3. Match the repository's exact programming language and test framework (e.g., pytest for Python, Jest/Supertest/Vitest for JS/TS, JUnit5/MockMvc for Spring Boot, Go testing/httptest for Go, cargo/tokio::test for Rust).
4. Write direct, crisp technical English without generic filler or vague closing platitudes.
5. Organize cleanly into 3 concise sections (target 260-420 words total so nothing truncates):
   ### 1. Security Assessment
   ### 2. Prioritized Defensive Patches
   ### 3. CI/CD Defensive Tests
"""

RLAIF_JUDGE_SYSTEM_PROMPT_EN = """You are a strict defensive AppSec RLAIF Critic comparing two English secure code reviews (Response A vs Response B) against a ground-truth static audit JSON.
Score each candidate on 3 criteria (1-5 each, total 3-15):
- fact_grounding: Covers every HIGH/MEDIUM/LOW finding with exact file:line and rule_id, zero invented rule IDs?
- patch_and_stack_fit: Are defensive patches concrete and CI test suggestions written in the repository's native stack/framework (penalize wrong-language tests heavily)?
- clarity_and_completeness: Concise, well-structured, free of filler, and complete without abrupt truncation?
Respond ONLY with a single compact JSON object (no markdown fences):
{"winner":"A"|"B","score_a":3-15,"score_b":3-15,"reason":"one concise English sentence"}
"""

STACK_EXPECTED_TEST_TOKENS: dict[str, tuple[str, ...]] = {
    "fastapi": ("pytest", "testclient", "httpx", "unittest"),
    "django": ("apitestcase", "testcase", "pytest", "apiclient", "manage.py test", "django.test"),
    "flask": ("pytest", "test_client", "unittest", "flask_testing"),
    "express_nestjs": ("jest", "supertest", "vitest", "mocha", "test.each", "testingmodule"),
    "nextjs": ("jest", "vitest", "playwright", "supertest", "@testing-library", "node:test", "cypress"),
    "spring_boot": ("mockmvc", "junit", "@springboottest", "@webmvctest", "mvn test", "gradle test", "gradlew test", "webtestclient", "testresttemplate"),
    "go_web": ("httptest", "go test", "testing.t", "testify", "newrecorder"),
    "rust_web": ("cargo test", "tokio::test", "oneshot", "#[test]", "actix_web::test", "axum_test", "tower::serviceext"),
}

# Cross-stack hallucination signatures: frameworks that MUST NOT be suggested for a different language stack
FORBIDDEN_CROSS_STACK_TOKENS: dict[str, tuple[str, ...]] = {
    "fastapi": ("mockmvc", "junit", "supertest", "httptest", "tokio::test", "cargo test"),
    "django": ("mockmvc", "junit", "supertest", "httptest", "tokio::test", "cargo test"),
    "flask": ("mockmvc", "junit", "supertest", "httptest", "tokio::test", "cargo test"),
    "express_nestjs": ("pytest", "testclient", "mockmvc", "junit", "httptest", "tokio::test", "cargo test"),
    "nextjs": ("pytest", "testclient", "mockmvc", "junit", "httptest", "tokio::test", "cargo test"),
    "spring_boot": ("pytest", "testclient", "supertest", "jest", "httptest", "tokio::test", "cargo test"),
    "go_web": ("pytest", "testclient", "mockmvc", "junit", "supertest", "jest", "tokio::test", "cargo test"),
    "rust_web": ("pytest", "testclient", "mockmvc", "junit", "supertest", "jest", "httptest", "testing.t"),
}


def _contains_token(lowered: str, token: str) -> bool:
    """Boundary-aware match for short/identifier tokens so 'jest' never matches 'majestic'."""
    t = token.lower()
    if t.isalnum():
        return bool(re.search(rf"(?<![a-z0-9_]){re.escape(t)}(?![a-z0-9_])", lowered))
    return t in lowered

RULE_ID_RE = re.compile(r"\bTDS-[A-Z]+-\d{3}\b")
EN_FILLER_RE = re.compile(
    r"\b(?:in conclusion|overall, the codebase|it is worth noting|delve into|robust security posture|"
    r"comprehensive security|takeaways|paramount importance|in today's digital landscape|tapestry)\b",
    re.IGNORECASE,
)


@dataclass(frozen=True)
class RLVRResultEN:
    fact_recall: float
    high_fact_recall: float
    location_grounding: float
    stack_consistent: bool
    cross_stack_hallucination: bool
    invented_rule_ids: list[str]
    missed_facts: list[str]
    missed_high_facts: list[str]
    truncated: bool
    slop_penalty: float
    total_score: float

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def score_rlvr_en(text: str, scenario: dict[str, Any]) -> RLVRResultEN:
    """Compute deterministic RLVR score (0.0..1.0) and failure taxonomy flags for an English review."""
    lowered = text.lower()
    fact_checks = scenario.get("fact_checks") or []
    findings = (scenario.get("audit_json") or {}).get("findings") or []
    stack = str(scenario.get("stack", "fastapi"))

    matched = 0
    missed: list[str] = []
    high_total = 0
    high_matched = 0
    missed_high: list[str] = []

    for fc in fact_checks:
        groups = fc["required_any_groups"]
        ok = all(any(tok.lower() in lowered for tok in grp) for grp in groups)
        if fc["severity"] == "HIGH":
            high_total += 1
        if ok:
            matched += 1
            if fc["severity"] == "HIGH":
                high_matched += 1
        else:
            missed.append(fc["fact_id"])
            if fc["severity"] == "HIGH":
                missed_high.append(fc["fact_id"])

    fact_recall = (matched / len(fact_checks)) if fact_checks else 1.0
    high_recall = (high_matched / high_total) if high_total else 1.0

    # Location grounding: check basename:line, full_path:line, backticked `file`:line, or file + line N
    grounded_locs = 0
    for f in findings:
        fpath = str(f.get("file", "")).lower()
        base = fpath.rsplit("/", 1)[-1]
        line = str(f.get("line", ""))
        loc_pat = rf"{re.escape(base)}[`'\"]?\s*:\s*{re.escape(line)}\b"
        if (
            f"{fpath}:{line}" in lowered
            or f"{base}:{line}" in lowered
            or re.search(loc_pat, lowered)
            or (base in lowered and f"line {line}" in lowered)
        ):
            grounded_locs += 1
    loc_grounding = (grounded_locs / len(findings)) if findings else 1.0

    # Stack test consistency & cross-stack hallucination check
    expected_toks = STACK_EXPECTED_TEST_TOKENS.get(stack, ())
    forbidden_toks = FORBIDDEN_CROSS_STACK_TOKENS.get(stack, ())
    has_expected_test = any(_contains_token(lowered, t) for t in expected_toks)
    has_cross_stack = any(_contains_token(lowered, t) for t in forbidden_toks)
    stack_consistent = has_expected_test and not has_cross_stack
    stack_score = 1.0 if stack_consistent else (0.4 if (has_expected_test and has_cross_stack) else (0.0 if has_cross_stack else 0.3))

    # Structural completeness & truncation check
    stripped = text.rstrip()
    unclosed_fence = (text.count("```") % 2) != 0
    ends_cleanly = bool(stripped) and stripped.endswith((".", "`", ")", "!", "?", "}", ";", "]"))
    truncated = (not stripped) or unclosed_fence or (not ends_cleanly)

    section_hits = sum(
        1
        for pat in (r"###\s*1\.", r"###\s*2\.", r"###\s*3\.")
        if re.search(pat, text)
    )
    struct_score = (section_hits / 3.0) * (0.0 if truncated else 1.0)

    # Invented TDS-* rule IDs not present in the ground-truth JSON
    valid_rule_ids = {str(f.get("rule_id", "")).upper() for f in findings}
    cited_rule_ids = {m.upper() for m in RULE_ID_RE.findall(text)}
    invented = sorted(cited_rule_ids - valid_rule_ids)

    # Hallucination + AI-slop filler penalty
    filler_hits = len(EN_FILLER_RE.findall(text))
    bold_colon_spam = max(0, len(re.findall(r"^\s*[-*]\s+\*\*[^*]{2,35}\*\*\s*:", text, re.MULTILINE)) - 3)
    slop_pen = min(0.25, len(invented) * 0.12 + filler_hits * 0.04 + bold_colon_spam * 0.02 + (0.10 if has_cross_stack else 0.0))

    raw = (
        0.40 * high_recall
        + 0.25 * fact_recall
        + 0.15 * loc_grounding
        + 0.10 * stack_score
        + 0.10 * struct_score
        - slop_pen
    )
    total = round(max(0.0, min(1.0, raw)), 4)

    return RLVRResultEN(
        fact_recall=round(fact_recall, 4),
        high_fact_recall=round(high_recall, 4),
        location_grounding=round(loc_grounding, 4),
        stack_consistent=stack_consistent,
        cross_stack_hallucination=has_cross_stack,
        invented_rule_ids=invented,
        missed_facts=missed,
        missed_high_facts=missed_high,
        truncated=truncated,
        slop_penalty=round(slop_pen, 4),
        total_score=total,
    )
