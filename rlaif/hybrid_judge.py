"""Hybrid RLVR (Deterministic Fact + Anti-Slop) + RLAIF (AI Critic) scorer.

Combines:
  1. RLVR ($0, deterministic, hallucination-proof):
     - Fact Recall across scenario's expected findings (heavy penalty for missing HIGH findings)
     - Anti-Slop cleanliness heuristic (detects bold+colon bullet spam & translationese)
     - Structural completeness (no abrupt mid-sentence truncation)
  2. RLAIF (AI Critic via any profile in `tds_models.yaml`):
     - Position-debiased pairwise comparison (alternating A/B order)
     - OWASP ASVS rubric scoring (fact_accuracy, patch_actionability, conciseness)
"""

from __future__ import annotations

import json
import re
from dataclasses import asdict, dataclass
from typing import Any

from reviewer.providers import ModelProfile, ModelResult, invoke_profile
from rlaif.scenarios import AuditScenario

RLAIF_JUDGE_SYSTEM_PROMPT = """You are a strict defensive AppSec RLAIF Judge comparing two Korean secure code review candidates (Response A vs Response B) against a ground-truth static audit JSON.
Rules:
1. Evaluate strictly on three 1-5 criteria:
   - fact_accuracy: Does the review cover every HIGH/MEDIUM finding with exact file:line references and zero hallucinated findings?
   - patch_actionability: Are defensive remediation steps concrete and directly applicable?
   - clarity: Is the Korean prose direct and free of repetitive fluff or abrupt truncation?
2. Never generate exploit payloads or offensive content.
3. Respond ONLY with a compact JSON object (no markdown fences):
{"winner":"A"|"B","score_a":1-15,"score_b":1-15,"reason":"one concise Korean sentence"}
"""

TEACHER_REVIEW_SYSTEM_PROMPT = """You are a senior defensive AppSec engineer writing a clean, accurate Korean secure code review from deterministic static audit JSON.
Rules:
1. Cover EVERY finding in the JSON with exact `file:line` and rule ID. Never miss HIGH findings and never invent unlisted issues.
2. Never output exploit payloads or attack scripts; provide concrete defensive patches and defensive pytest/CI test ideas only.
3. Write crisp, natural Korean prose: avoid decorative `- **Label**: ...` bullet spam, avoid translationese (`~를 통해`, `~에 대해`, `~에 의해`), and avoid empty closing clichés.
4. Structure cleanly in 3 short sections:
   ### 1. 종합 보안 평가
   ### 2. 우선순위별 방어 패치
   ### 3. CI/CD 방어 테스트 제안
"""


@dataclass(frozen=True)
class RLVRScore:
    fact_recall: float
    high_fact_recall: float
    missed_facts: list[str]
    missed_high_facts: list[str]
    slop_penalty: float
    truncated: bool
    total_score: float  # 0.0 .. 1.0


@dataclass(frozen=True)
class RLAIFVerdict:
    winner_label: str  # "candidate_1" | "candidate_2"
    raw_winner: str  # "A" | "B"
    swapped: bool
    score_1: int
    score_2: int
    reason: str
    judge_result: ModelResult


def score_rlvr(text: str, scenario: AuditScenario) -> RLVRScore:
    """Compute deterministic RLVR score (0.0..1.0) with zero LLM calls."""
    lowered = text.lower()
    matched = 0
    missed: list[str] = []
    high_total = 0
    high_matched = 0
    missed_high: list[str] = []

    for fc in scenario.fact_checks:
        ok = all(any(tok in lowered for tok in group) for group in fc.required_any_groups)
        if fc.severity == "HIGH":
            high_total += 1
        if ok:
            matched += 1
            if fc.severity == "HIGH":
                high_matched += 1
        else:
            missed.append(fc.fact_id)
            if fc.severity == "HIGH":
                missed_high.append(fc.fact_id)

    total_checks = len(scenario.fact_checks)
    fact_recall = (matched / total_checks) if total_checks else 1.0
    high_recall = (high_matched / high_total) if high_total else 1.0

    # Lightweight deterministic anti-slop penalty (bold-colon spam + translationese + cliches)
    bold_colon_hits = len(re.findall(r"^\s*[-*]\s+\*\*[^*]{2,35}\*\*\s*:", text, re.MULTILINE))
    tr_hits = len(re.findall(r"(?:을|를)\s*통해|에\s*대해|에\s*의해|결론적으로|주목할\s*만", text))
    slop_penalty = min(0.25, bold_colon_hits * 0.03 + tr_hits * 0.05)

    stripped = text.rstrip()
    truncated = bool(stripped) and not stripped.endswith((".", "다", "다.", "`", ")", "!", "?"))
    trunc_penalty = 0.15 if truncated else 0.0

    # Heavy weight on HIGH finding recall (missing a HIGH security bug is penalized strongly)
    raw = (0.55 * high_recall + 0.45 * fact_recall) - slop_penalty - trunc_penalty
    total = round(max(0.0, min(1.0, raw)), 4)

    return RLVRScore(
        fact_recall=round(fact_recall, 4),
        high_fact_recall=round(high_recall, 4),
        missed_facts=missed,
        missed_high_facts=missed_high,
        slop_penalty=round(slop_penalty, 4),
        truncated=truncated,
        total_score=total,
    )


def _parse_judge_json(raw_text: str) -> dict[str, Any]:
    cleaned = raw_text.strip()
    cleaned = re.sub(r"^```(?:json)?\s*", "", cleaned, flags=re.IGNORECASE)
    cleaned = re.sub(r"\s*```$", "", cleaned)
    m = re.search(r"\{.*\}", cleaned, re.DOTALL)
    if not m:
        return {"winner": "A", "score_a": 8, "score_b": 7, "reason": "JSON parse fallback"}
    try:
        return json.loads(m.group(0))
    except json.JSONDecodeError:
        return {"winner": "A", "score_a": 8, "score_b": 7, "reason": "JSON decode fallback"}


def evaluate_pair_rlaif(
    scenario: AuditScenario,
    candidate_1: str,
    candidate_2: str,
    judge_profile: ModelProfile,
    *,
    swap_positions: bool = False,
) -> RLAIFVerdict:
    """Ask a vendor-agnostic AI Critic to compare two defensive review candidates."""
    resp_a, resp_b = (candidate_2, candidate_1) if swap_positions else (candidate_1, candidate_2)
    audit_compact = json.dumps(scenario.audit_json, indent=2, ensure_ascii=False)
    user_prompt = (
        f"## Ground-Truth Audit JSON\n```json\n{audit_compact}\n```\n\n"
        f"## Response A\n{resp_a}\n\n"
        f"## Response B\n{resp_b}\n"
    )
    res = invoke_profile(judge_profile, RLAIF_JUDGE_SYSTEM_PROMPT, user_prompt)
    parsed = _parse_judge_json(res.text)
    raw_winner = str(parsed.get("winner", "A")).strip().upper()
    if raw_winner not in ("A", "B"):
        raw_winner = "A"

    score_a = int(parsed.get("score_a", 10))
    score_b = int(parsed.get("score_b", 5))
    reason = str(parsed.get("reason", ""))

    if swap_positions:
        winner_label = "candidate_2" if raw_winner == "A" else "candidate_1"
        s1, s2 = score_b, score_a
    else:
        winner_label = "candidate_1" if raw_winner == "A" else "candidate_2"
        s1, s2 = score_a, score_b

    return RLAIFVerdict(
        winner_label=winner_label,
        raw_winner=raw_winner,
        swapped=swap_positions,
        score_1=s1,
        score_2=s2,
        reason=reason,
        judge_result=res,
    )


def combine_verdicts(
    rlvr_1: RLVRScore,
    rlvr_2: RLVRScore,
    rlaif: RLAIFVerdict | None,
) -> dict[str, Any]:
    """Fuse deterministic RLVR (0.6 weight) and RLAIF AI Judge (0.4 weight) into final preference."""
    rlvr_winner = "candidate_1" if rlvr_1.total_score >= rlvr_2.total_score else "candidate_2"
    if rlaif is None:
        return {
            "final_winner": rlvr_winner,
            "agreement": True,
            "quality_tier": "rlvr_only",
            "combined_1": rlvr_1.total_score,
            "combined_2": rlvr_2.total_score,
            "rlvr_1": asdict(rlvr_1),
            "rlvr_2": asdict(rlvr_2),
            "rlaif": None,
        }

    norm_j1 = max(0.0, min(1.0, rlaif.score_1 / 15.0))
    norm_j2 = max(0.0, min(1.0, rlaif.score_2 / 15.0))
    c1 = round(0.6 * rlvr_1.total_score + 0.4 * norm_j1, 4)
    c2 = round(0.6 * rlvr_2.total_score + 0.4 * norm_j2, 4)
    final_winner = "candidate_1" if c1 >= c2 else "candidate_2"
    agreement = rlvr_winner == rlaif.winner_label

    return {
        "final_winner": final_winner,
        "agreement": agreement,
        "quality_tier": "gold" if agreement else "silver_disagreement",
        "combined_1": c1,
        "combined_2": c2,
        "rlvr_1": asdict(rlvr_1),
        "rlvr_2": asdict(rlvr_2),
        "rlaif": {
            "winner_label": rlaif.winner_label,
            "swapped": rlaif.swapped,
            "score_1": rlaif.score_1,
            "score_2": rlaif.score_2,
            "reason": rlaif.reason,
        },
    }
