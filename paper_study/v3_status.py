"""Inspect and Persist v3.0 On-Disk Cache & Resume State (`paper_study/V3_CACHE_STATE.md`)."""

from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path

BASE = Path(__file__).resolve().parent
DATA = BASE / "data"
MODELS = BASE / "models"
RES2 = BASE / "results_v2"
RES3 = BASE / "results_v3"


def _count_jsonl(path: Path) -> int:
    if not path.exists():
        return 0
    return sum(1 for l in path.read_text(encoding="utf-8").splitlines() if l.strip())


def main() -> int:
    lines: list[str] = [
        "# Defensive TDS v3.0 On-Disk Cache State",
        "",
        f"Updated (UTC): `{datetime.now(timezone.utc).isoformat()}`",
        "",
        "## 1. Harness Rescore & Cloud Frontier (`gemini-4-neon`)",
        f"- `results_v3/exec16_rescored_summary.json`: **{'DONE' if (RES3 / 'exec16_rescored_summary.json').exists() else 'PENDING'}**",
        f"- `results_v2/exec16_A3_gemini4_neon_meta.json`: **{'DONE' if (RES2 / 'exec16_A3_gemini4_neon_meta.json').exists() else 'PENDING'}**",
        f"- `results_v2/oss50_A3_gemini4_neon_meta.json`: **{'DONE' if (RES2 / 'oss50_A3_gemini4_neon_meta.json').exists() else 'PENDING'}** ({_count_jsonl(RES2 / 'oss50_A3_gemini4_neon.jsonl')}/50 rows)",
        "",
        "## 2. Multi-Task SFT & Dual-Execution Self-Play RPO (`M6` 3-Seed + `D6`)",
        f"- `data/ds_sft_multitask_v3.jsonl`: **{'DONE' if (DATA / 'ds_sft_multitask_v3.jsonl').exists() else 'PENDING'}** ({_count_jsonl(DATA / 'ds_sft_multitask_v3.jsonl')}/264 rows)",
        "",
        "| Run Tag | Adapter | Rollouts (Rev/Patch) | Dual DS | oss50 (640) | oss50 (1024) | exec16 |",
        "| :--- | :---: | :---: | :---: | :---: | :---: | :---: |",
    ]

    specs = [
        ("M6_multitask_sft_15b", "m6_qwen_s42", False),
        ("M6_multitask_rpo_15b", "m6_qwen_s42", True),
        ("M6_multitask_sft_15b_s1337", "m6_qwen_s1337", False),
        ("M6_multitask_rpo_15b_s1337", "m6_qwen_s1337", True),
        ("M6_multitask_sft_15b_s2026", "m6_qwen_s2026", False),
        ("M6_multitask_rpo_15b_s2026", "m6_qwen_s2026", True),
        ("D6_deepseek_multitask_sft", "d6_deepseek_s42", False),
        ("D6_deepseek_multitask_rpo", "d6_deepseek_s42", True),
    ]

    for tag, ds_tag, is_rpo in specs:
        mdir = MODELS / tag
        if (mdir / "adapter_model.safetensors").exists():
            ad_st = "DONE"
        elif mdir.exists() and list(mdir.glob("checkpoint-*")):
            ck = sorted(mdir.glob("checkpoint-*"))[-1].name
            ad_st = f"CKPT({ck})"
        elif mdir.exists():
            ad_st = "IN_PROG"
        else:
            ad_st = "-"

        if is_rpo:
            rev_n = _count_jsonl(DATA / f"rollouts_v3_rev_{ds_tag}.jsonl")
            pat_n = _count_jsonl(DATA / f"rollouts_v3_patch_{ds_tag}.jsonl")
            roll_st = f"{rev_n}/200 · {pat_n}/32"
            ds_st = f"DONE ({_count_jsonl(DATA / f'ds_v3_dual_{ds_tag}.jsonl')})" if (DATA / f"ds_v3_dual_{ds_tag}_meta.json").exists() else "-"
        else:
            roll_st = "—"
            ds_st = "—"

        def _eval_st(prefix: str, sfx: str = "") -> str:
            mp = RES2 / f"{prefix}_{tag}{sfx}_meta.json"
            jp = RES2 / f"{prefix}_{tag}{sfx}.jsonl"
            if mp.exists():
                m = json.loads(mp.read_text(encoding="utf-8"))
                if prefix == "oss50":
                    return f"DONE ({m['mean_rlvr']:.4f} / {m['mean_code_validity_rate']*100:.1f}%)"
                return f"DONE ({m['exec_passed']}/16)"
            n = _count_jsonl(jp)
            return f"PARTIAL({n})" if n > 0 else "-"

        lines.append(
            f"| `{tag}` | {ad_st} | {roll_st} | {ds_st} | {_eval_st('oss50')} | {_eval_st('oss50', '_1024')} | {_eval_st('exec16')} |"
        )

    lines.extend(
        [
            "",
            "## 3. Modular Dual-LoRA Specialized Patch Adapters (`P1/P2` + `DP1/DP2`)",
            f"- `data/ds_sft_patch_only_v3.jsonl`: **{'DONE' if (DATA / 'ds_sft_patch_only_v3.jsonl').exists() else 'PENDING'}** ({_count_jsonl(DATA / 'ds_sft_patch_only_v3.jsonl')}/64 rows)",
            "",
            "| Run Tag | Adapter | Patch Rollouts | Patch RPO DS | exec16 (Compile / Pass@1) |",
            "| :--- | :---: | :---: | :---: | :---: |",
        ]
    )

    patch_specs = [
        ("P1_patch_sft_15b", "p2_qwen_s42", False),
        ("P2_patch_exec_rpo_15b", "p2_qwen_s42", True),
        ("P1_patch_sft_15b_s1337", "p2_qwen_s1337", False),
        ("P2_patch_exec_rpo_15b_s1337", "p2_qwen_s1337", True),
        ("P1_patch_sft_15b_s2026", "p2_qwen_s2026", False),
        ("P2_patch_exec_rpo_15b_s2026", "p2_qwen_s2026", True),
        ("DP1_deepseek_patch_sft", "dp2_deepseek_s42", False),
        ("DP2_deepseek_patch_exec_rpo", "dp2_deepseek_s42", True),
    ]

    for tag, ds_tag, is_rpo in patch_specs:
        mdir = MODELS / tag
        if (mdir / "adapter_model.safetensors").exists():
            ad_st = "DONE"
        elif mdir.exists() and list(mdir.glob("checkpoint-*")):
            ck = sorted(mdir.glob("checkpoint-*"))[-1].name
            ad_st = f"CKPT({ck})"
        elif mdir.exists():
            ad_st = "IN_PROG"
        else:
            ad_st = "-"

        if is_rpo:
            pat_n = _count_jsonl(DATA / f"rollouts_v3_patchonly_{ds_tag}.jsonl")
            roll_st = f"{pat_n}/32"
            ds_st = f"DONE ({_count_jsonl(DATA / f'ds_v3_patch_rpo_{ds_tag}.jsonl')})" if (DATA / f"ds_v3_patch_rpo_{ds_tag}_meta.json").exists() else "-"
        else:
            roll_st = "—"
            ds_st = "—"

        mp = RES2 / f"exec16_{tag}_meta.json"
        if mp.exists():
            m = json.loads(mp.read_text(encoding="utf-8"))
            ex_st = f"DONE ({m['compile_passed']}/16 · **{m['exec_passed']}/16**)"
        else:
            ex_st = "-"

        lines.append(f"| `{tag}` | {ad_st} | {roll_st} | {ds_st} | {ex_st} |")

    report = "\n".join(lines) + "\n"
    out_md = BASE / "V3_CACHE_STATE.md"
    out_md.write_text(report, encoding="utf-8")
    print(report)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
