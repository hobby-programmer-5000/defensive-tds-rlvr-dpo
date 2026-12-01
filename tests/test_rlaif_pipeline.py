"""Offline unit & mock tests for Defensive RLAIF + RLVR pipeline (0 paid API calls)."""

from __future__ import annotations

import json
from collections import Counter
from decimal import Decimal
from pathlib import Path

import pytest

from reviewer.providers import ModelProfile, ModelResult, load_model_registry
from rlaif import build_dataset, eval_dpo_adapter, hybrid_judge, train_dpo
from rlaif.scenarios import get_multistack_scenarios


def _make_mock_result(
    profile: ModelProfile,
    text: str,
    *,
    cost_usd: float = 0.01,
    in_tok: int = 400,
    out_tok: int = 300,
    think_tok: int = 120,
) -> ModelResult:
    return ModelResult(
        profile=profile.name,
        provider=profile.provider,
        model=profile.model,
        hosting_label=profile.hosting_label,
        text=text,
        elapsed_s=1.25,
        input_tokens=in_tok,
        output_tokens=out_tok,
        thinking_tokens=think_tok,
        billing=profile.billing,
        estimated_cost_usd=cost_usd,
        cost_note="mock",
    )


def test_multistack_scenarios_cover_all_four_stacks():
    scenarios = get_multistack_scenarios()
    assert len(scenarios) == 12
    counts = Counter(s.stack for s in scenarios)
    assert counts == {"fastapi": 3, "express_nestjs": 3, "django": 3, "spring_boot": 3}
    for s in scenarios:
        prompt = s.build_prompt()
        assert s.stack in prompt
        assert "```json" in prompt
        assert len(s.fact_checks) >= 2
        assert s.weak_rejected_draft.strip()


def test_score_rlvr_distinguishes_strong_weak_and_truncated():
    scenario = get_multistack_scenarios()[0]  # fastapi_01_jinja_cors
    strong_review = (
        "### 1. 종합 보안 평가\n"
        "`app/utils.py:29`의 Jinja2 `Template()`에 `autoescape=True`가 누락되어 HIGH 위험이 존재합니다.\n"
        "### 2. 우선순위별 방어 패치\n"
        "1. `app/utils.py:29`에서 Jinja2 `autoescape=True`를 활성화합니다.\n"
        "2. `app/main.py:27`의 CORS `allow_methods`와 `allow_headers` 와일드카드를 명시 목록으로 축소합니다.\n"
        "3. `app/core/config.py:25`의 `ACCESS_TOKEN_EXPIRE_MINUTES`(11520, 8일) 만료 시간을 30분으로 단축합니다.\n"
        "4. `app/api/routes/private.py:24`의 공개 라우트 `/private/users/` 노출 정책을 재확인합니다.\n"
        "### 3. CI/CD 방어 테스트 제안\n"
        "pytest로 템플릿 HTML 이스케이프와 CORS 정책을 검증합니다."
    )
    strong_score = hybrid_judge.score_rlvr(strong_review, scenario)
    weak_score = hybrid_judge.score_rlvr(scenario.weak_rejected_draft, scenario)
    truncated_score = hybrid_judge.score_rlvr(strong_review[:-4] + "검증하", scenario)

    assert strong_score.fact_recall == 1.0
    assert strong_score.high_fact_recall == 1.0
    assert strong_score.slop_penalty == 0.0
    assert strong_score.truncated is False
    assert strong_score.total_score == 1.0

    assert weak_score.high_fact_recall == 0.0
    assert "HIGH-JINJA" in weak_score.missed_high_facts
    assert weak_score.slop_penalty > 0.0
    assert weak_score.total_score < 0.5

    assert truncated_score.truncated is True
    assert truncated_score.total_score < strong_score.total_score


def test_evaluate_pair_rlaif_position_debiasing(monkeypatch: pytest.MonkeyPatch):
    scenario = get_multistack_scenarios()[0]
    judge_profile = ModelProfile(
        name="mock_judge",
        provider="gemini_interactions",
        model="gemini-3.5-flash-lite",
        hosting_label="Mock",
        billing="token",
    )

    # Case 1: unswapped, A is candidate_1 and wins with 14 vs 6
    def fake_unswapped(profile: ModelProfile, system_prompt: str, user_prompt: str) -> ModelResult:
        assert "## Response A\nCAND_ONE" in user_prompt
        assert "## Response B\nCAND_TWO" in user_prompt
        return _make_mock_result(
            profile,
            '{"winner": "A", "score_a": 14, "score_b": 6, "reason": "A가 HIGH 항목을 정확히 지적함"}',
            cost_usd=0.002,
        )

    monkeypatch.setattr(hybrid_judge, "invoke_profile", fake_unswapped)
    v1 = hybrid_judge.evaluate_pair_rlaif(scenario, "CAND_ONE", "CAND_TWO", judge_profile, swap_positions=False)
    assert v1.winner_label == "candidate_1"
    assert v1.score_1 == 14
    assert v1.score_2 == 6
    assert v1.swapped is False

    # Case 2: swapped, Response A is candidate_2, Response B is candidate_1 -> B wins -> candidate_1!
    def fake_swapped(profile: ModelProfile, system_prompt: str, user_prompt: str) -> ModelResult:
        assert "## Response A\nCAND_TWO" in user_prompt
        assert "## Response B\nCAND_ONE" in user_prompt
        return _make_mock_result(
            profile,
            '```json\n{"winner": "B", "score_a": 5, "score_b": 15, "reason": "B가 누락 없이 정확함"}\n```',
            cost_usd=0.002,
        )

    monkeypatch.setattr(hybrid_judge, "invoke_profile", fake_swapped)
    v2 = hybrid_judge.evaluate_pair_rlaif(scenario, "CAND_ONE", "CAND_TWO", judge_profile, swap_positions=True)
    assert v2.winner_label == "candidate_1"
    assert v2.raw_winner == "B"
    assert v2.score_1 == 15
    assert v2.score_2 == 5
    assert v2.swapped is True


def test_combine_verdicts_gold_silver_and_rlvr_only():
    rlvr_hi = hybrid_judge.RLVRScore(1.0, 1.0, [], [], 0.0, False, 1.0)
    rlvr_lo = hybrid_judge.RLVRScore(0.25, 0.0, ["H1"], ["H1"], 0.1, False, 0.1)
    dummy_profile = ModelProfile(name="j", provider="openai_compat", model="m", hosting_label="h")
    dummy_res = _make_mock_result(dummy_profile, "{}")

    agree_verdict = hybrid_judge.RLAIFVerdict("candidate_1", "A", False, 14, 5, "agree", dummy_res)
    gold = hybrid_judge.combine_verdicts(rlvr_hi, rlvr_lo, agree_verdict)
    assert gold["quality_tier"] == "gold"
    assert gold["agreement"] is True
    assert gold["final_winner"] == "candidate_1"

    disagree_verdict = hybrid_judge.RLAIFVerdict("candidate_2", "B", False, 6, 13, "disagree", dummy_res)
    silver = hybrid_judge.combine_verdicts(rlvr_hi, rlvr_lo, disagree_verdict)
    assert silver["quality_tier"] == "silver_disagreement"
    assert silver["agreement"] is False
    assert silver["final_winner"] == "candidate_1"  # 0.6*1.0 + 0.4*0.4 = 0.76 vs 0.6*0.1 + 0.4*0.866 = 0.406

    rlvr_only = hybrid_judge.combine_verdicts(rlvr_hi, rlvr_lo, None)
    assert rlvr_only["quality_tier"] == "rlvr_only"
    assert rlvr_only["rlaif"] is None


def test_build_rlaif_dataset_hard_budget_cap_stops_early(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    call_counter = {"teacher": 0, "judge": 0}

    def fake_teacher(profile: ModelProfile, system_prompt: str, user_prompt: str) -> ModelResult:
        call_counter["teacher"] += 1
        return _make_mock_result(
            profile,
            "utils.py autoescape main.py allow_methods config.py 11520 private 점검 완료.",
            cost_usd=0.35,
            in_tok=500,
            out_tok=400,
            think_tok=100,
        )

    def fake_judge(profile: ModelProfile, system_prompt: str, user_prompt: str) -> ModelResult:
        call_counter["judge"] += 1
        return _make_mock_result(
            profile,
            '{"winner": "A", "score_a": 14, "score_b": 6, "reason": "정확함"}',
            cost_usd=0.30,
            in_tok=800,
            out_tok=80,
            think_tok=50,
        )

    monkeypatch.setattr(build_dataset, "invoke_profile", fake_teacher)
    monkeypatch.setattr(hybrid_judge, "invoke_profile", fake_judge)

    out_jsonl = tmp_path / "dpo.jsonl"
    summary_out = tmp_path / "summary.json"
    summary = build_dataset.build_rlaif_dataset(
        teacher_profile_name="gemini_hydrogen",
        judge_profile_name="gemini_flash_lite",
        rejected_mode="synthetic_weak",
        limit=5,
        budget_usd=Decimal("0.60"),
        out_jsonl=out_jsonl,
        summary_out=summary_out,
    )

    # Pair 1 spends 0.35 (teacher) + 0.30 (judge) = 0.65 >= 0.60 -> stops BEFORE pair 2!
    assert call_counter == {"teacher": 1, "judge": 1}
    assert summary["usage"]["stopped_by_budget"] is True
    assert summary["metrics"]["pairs_generated"] == 1
    assert summary["usage"]["total_cost_usd"] == pytest.approx(0.65)
    assert out_jsonl.exists()
    assert summary_out.exists()

    lines = [json.loads(line) for line in out_jsonl.read_text(encoding="utf-8").splitlines() if line.strip()]
    assert len(lines) == 1
    assert set(lines[0].keys()) == {"prompt", "chosen", "rejected", "metadata"}
    assert lines[0]["metadata"]["quality_tier"] == "gold"


def test_build_rlaif_dataset_rlvr_only_mode(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    def fake_teacher(profile: ModelProfile, system_prompt: str, user_prompt: str) -> ModelResult:
        return _make_mock_result(
            profile,
            "utils.py autoescape main.py allow_methods config.py 11520 private 점검 완료.",
            cost_usd=0.0,
        )

    monkeypatch.setattr(build_dataset, "invoke_profile", fake_teacher)
    out_jsonl = tmp_path / "dpo_rlvr.jsonl"
    summary_out = tmp_path / "summary_rlvr.json"

    summary = build_dataset.build_rlaif_dataset(
        teacher_profile_name="gemma4_26b_free",
        rejected_mode="synthetic_weak",
        limit=2,
        budget_usd=Decimal("0.00"),
        out_jsonl=out_jsonl,
        summary_out=summary_out,
        skip_ai_judge=True,
    )
    assert summary["metrics"]["pairs_generated"] == 2
    assert summary["metrics"]["rlvr_only_count"] == 2
    assert summary["usage"]["judge"]["cost_usd"] == 0.0
    assert summary["usage"]["stopped_by_budget"] is False


def test_train_dpo_dry_run_validates_dataset_and_gold_filter(tmp_path: Path):
    ds = tmp_path / "pilot.jsonl"
    records = [
        {
            "prompt": "Audit prompt 1",
            "chosen": "Strong defensive review 1 with file:line citations.",
            "rejected": "Weak draft 1.",
            "metadata": {
                "quality_tier": "gold",
                "stack": "fastapi",
                "rlvr_chosen_score": 1.0,
                "rlvr_rejected_score": 0.2,
            },
        },
        {
            "prompt": "Audit prompt 2",
            "chosen": "Strong defensive review 2 with file:line citations.",
            "rejected": "Weak draft 2.",
            "metadata": {
                "quality_tier": "gold",
                "stack": "django",
                "rlvr_chosen_score": 0.95,
                "rlvr_rejected_score": 0.25,
            },
        },
        {
            "prompt": "Audit prompt 3",
            "chosen": "Strong defensive review 3.",
            "rejected": "Weak draft 3.",
            "metadata": {
                "quality_tier": "silver_disagreement",
                "stack": "spring_boot",
                "rlvr_chosen_score": 0.85,
                "rlvr_rejected_score": 0.30,
            },
        },
    ]
    ds.write_text("\n".join(json.dumps(r, ensure_ascii=False) for r in records) + "\n", encoding="utf-8")

    rep_8gb = train_dpo.run_dry_run(ds, preset_name="8gb", gold_only=False)
    assert rep_8gb["validated"] is True
    assert rep_8gb["dataset_stats"]["rows_selected"] == 3
    assert rep_8gb["preset_config"]["base_model"] == "Qwen/Qwen2.5-Coder-1.5B-Instruct"

    rep_24gb_gold = train_dpo.run_dry_run(ds, preset_name="24gb", gold_only=True)
    assert rep_24gb_gold["validated"] is True
    assert rep_24gb_gold["dataset_stats"]["rows_selected"] == 2
    assert rep_24gb_gold["preset_config"]["base_model"] == "Qwen/Qwen2.5-Coder-7B-Instruct"
    assert rep_24gb_gold["dataset_stats"]["avg_rlvr_margin"] == pytest.approx(0.75)

    exit_code = train_dpo.main(["--dataset", str(ds), "--preset", "8gb", "--dry-run"])
    assert exit_code == 0


def test_build_rlaif_dataset_reuses_cached_teacher_zero_cost(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    seed_jsonl = tmp_path / "seed_teacher.jsonl"
    first_scenario = get_multistack_scenarios()[0]
    seed_row = {
        "prompt": first_scenario.build_prompt(),
        "chosen": "utils.py autoescape main.py allow_methods config.py 11520 private 캐시된 교사 리뷰입니다.",
        "rejected": "weak",
        "metadata": {"scenario_id": first_scenario.scenario_id},
    }
    seed_jsonl.write_text(json.dumps(seed_row, ensure_ascii=False) + "\n", encoding="utf-8")

    def fail_if_teacher_called(*args, **kwargs):
        raise AssertionError("Teacher API should not be invoked when cached in --reuse-teacher-from")

    monkeypatch.setattr(build_dataset, "invoke_profile", fail_if_teacher_called)

    out_jsonl = tmp_path / "reused.jsonl"
    summary_out = tmp_path / "reused_summary.json"
    summary = build_dataset.build_rlaif_dataset(
        teacher_profile_name="gemini_hydrogen",
        rejected_mode="synthetic_weak",
        limit=1,
        budget_usd=Decimal("0.00"),
        out_jsonl=out_jsonl,
        summary_out=summary_out,
        skip_ai_judge=True,
        reuse_teacher_from=seed_jsonl,
    )
    assert summary["metrics"]["pairs_generated"] == 1
    assert summary["usage"]["teacher"]["cost_usd"] == 0.0
    assert summary["usage"]["total_cost_usd"] == 0.0


def test_heldout_scenarios_are_disjoint_from_training_set():
    train_ids = {s.scenario_id for s in get_multistack_scenarios()}
    heldout = eval_dpo_adapter.get_heldout_scenarios()
    assert len(heldout) == 3
    assert {s.stack for s in heldout} == {"fastapi", "express_nestjs", "spring_boot"}
    assert train_ids.isdisjoint({s.scenario_id for s in heldout})
    for sc in heldout:
        assert len(sc.fact_checks) == 3
        assert "```json" in sc.build_prompt()


def test_registry_loads_rlaif_thinking_levels_and_rates():
    _, profiles = load_model_registry()
    assert "gemini_hydrogen" in profiles
    assert "gemini_flash_lite" in profiles
    assert profiles["local_ollama_7b"].base_url == "http://127.0.0.1:11434/v1"
    assert profiles["gemini_hydrogen"].thinking_level == "low"
    assert profiles["gemini_hydrogen"].input_per_1m_usd == Decimal("1.50")
    assert profiles["gemini_hydrogen"].output_per_1m_usd == Decimal("7.50")
    assert profiles["gemini_flash_lite"].model == "gemini-3.5-flash-lite"
    assert profiles["gemini_flash_lite"].thinking_level == "low"
    assert profiles["gemini_flash_lite"].input_per_1m_usd == Decimal("0.30")
    assert profiles["gemini_flash_lite"].output_per_1m_usd == Decimal("2.50")
