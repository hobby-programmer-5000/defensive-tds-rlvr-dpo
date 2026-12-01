# Defensive TDS: Closing the Edge–Frontier Gap in Defensive Code Review

**Hybrid RLVR and On-Policy Preference Alignment on a Single 8 GB Consumer GPU**

- **Authors:** `hobby-programmer-5000` (`hobbyprogrammer5000@gmail.com`, Independent Researcher) & `Antigravity` (AI Co-Author, Google DeepMind AI Assistant) — CRediT roles in [CONTRIBUTORS.md](CONTRIBUTORS.md)
- **Paper PDFs:** [manuscript_en.pdf](paper_study/paper/manuscript_en.pdf) · [executive_summary_ko.pdf](paper_study/paper/executive_summary_ko.pdf)
- **LaTeX & BibTeX:** [paper_study/paper/paper.tex](paper_study/paper/paper.tex) · [paper_study/paper/references.bib](paper_study/paper/references.bib)
- **Markdown Sources:** [paper_study/paper/paper.md](paper_study/paper/paper.md) · [paper_study/paper/summary_ko.md](paper_study/paper/summary_ko.md)
- **License:** MIT (Strictly Defensive Scope — Zero Exploit Payloads)

---

## Overview

Unaligned 1.5B local coding models run entirely on developer hardware with zero source-code egress, yet fail systematically on multi-stack security code review. Across 50 strictly disjoint held-out repositories covering eight backend stacks (`FastAPI`, `Django`, `Flask`, `Express/NestJS`, `Next.js`, `Spring Boot`, `Go Web`, `Rust Web`) and six real open-source projects, base `Qwen2.5-Coder-1.5B-Instruct` misses at least one `HIGH`-severity finding in 28.0% of audits, omits exact inline `file:line` citations in 94.0%, and truncates at a 640-token edge cap in 92.0% (composite RLVR score: `0.5697`; real open-source subset: `0.5019`).

This repository provides both the **Defensive TDS polyglot static security platform** and the complete **reproducibility package** showing that two-stage `SFT -> On-Policy DPO` alignment (`M4`) on a single 8 GB consumer GPU (NVIDIA RTX 2070 Max-Q, peak VRAM `5.29 GB`, total study API cost `$2.82`) closes 98.0% of the gap to cloud frontier reviewers at `$0` marginal inference cost.

![Defensive TDS Pipeline](paper_study/figures/fig1_pipeline_arch.png)

---

## Headline Empirical Results ($N = 50$ Disjoint Held-Out Repositories)

### 1. Primary 640-Token Edge Budget & Cross-Scale Comparison

| System | Composite RLVR [95% Boot CI] | HIGH Recall | Exact `file:line` | Stack-Native Tests | Real OSS (6 Repos) | Latency / Repo | Marginal Cost / 1k |
|---|---|---|---|---|---|---|---|
| `M0`: Base 1.5B | 0.5697 [0.5213, 0.6162] | 84.0% | 11.0% | 40.0% | 0.5019 | 7.50 s | \$0.00 |
| `B1`: Local 7B (`qwen2.5:7b`) | 0.7420 [0.7063, 0.7749] | 99.0% | 34.0% | 74.0% | 0.7579 | 31.48 s | \$0.00 |
| `M2`: Off-Policy Synth-DPO 1.5B | 0.7746 [0.7271, 0.8135] | 96.0% | 63.8% | 40.0% | 0.8046 | 6.24 s | \$0.00 |
| `M3`: On-Policy DPO 1.5B | 0.7895 [0.7596, 0.8177] | 98.0% | 69.3% | 42.0% | 0.8650 | 6.03 s | \$0.00 |
| `M1`: SFT 1.5B | 0.8733 [0.8575, 0.8883] | 100.0% | 100.0% | 64.0% | 0.9167 | 5.67 s | \$0.00 |
| **`M4`: SFT + On-Policy DPO (Ours)** | **0.8914 [0.8782, 0.9038]** | **100.0%** | **100.0%** | **80.0%** | **0.9167** | **5.29 s** | **\$0.00** |
| `U1`: Frontier (`gemini-4-hydrogen`) | 1.0000 [1.0000, 1.0000] | 100.0% | 100.0% | 100.0% | 1.0000 | 7.39 s | \$9.72 |

- **Statistical Significance:** `M4` beats `M0` by `+0.3217` (Wilcoxon $p = 1.71 \times 10^{-9}$, Cohen's $d = 1.793$, 47W/2T/1L), beats 4.7x larger local 7B `B1` by `+0.1494` ($p = 1.66 \times 10^{-8}$, $d = 1.244$, 6.0x faster), and beats pure SFT `M1` by `+0.0181` ($p = 0.00298$, +16.0 pp stack-native test compliance).
- **Independent Blind LLM-as-a-Judge (250 Position-Debiased Matchups):** `M4` wins **98.0%** vs. `M0` (49/50), **94.0%** vs. `M2` (47/50), **90.0%** vs. `M3` (45/50), and **81.6%** vs. local 7B `B1` (40/49). On closely matched `M4` vs. `M1`, the lightweight judge exhibited a **31.33 pp** Response-B position bias, confirming why deterministic RLVR is needed alongside neural judges (Zheng et al., 2023).

### 2. Token-Budget Sensitivity (`max_new_tokens` = 640 vs. 1,024)

| Model & Budget | Mean RLVR [95% CI] | HIGH Recall | Exact `file:line` | Truncated | Avg Tokens | Perfect 1.000 | Real OSS (6) |
|---|---|---|---|---|---|---|---|
| `M0` Base 1.5B (1,024) | 0.6296 [0.5787, 0.6793] | 84.0% | 11.0% | 52.0% | 926.3 | 2 / 50 | 0.6342 |
| **`M4` SFT+DPO 1.5B (1,024)** | **0.9800 [0.9620, 0.9940]** | **100.0%** | **100.0%** | **12.0%** | **834.6** | **43 / 50** | **1.0000 (6/6)** |

- Paired delta at 1,024 tokens: **`+0.3504`** (48W/2T/0L, $d = 1.837$, Wilcoxon $W = 0.0$, $p = 1.59 \times 10^{-9}$).
- One-time alignment API cost (`$1.98`–`$2.14` + 26.5 min on an 8 GB consumer GPU) reaches break-even against cloud frontier pricing (`$9.72 / 1,000 reviews`) after **220–270 repository audits**.

![Controlled Ablation Results](paper_study/figures/fig2_ablation_ci.png)

---

## Repository Structure

```text
├── .zenodo.json                   # Zenodo archival metadata (MIT, preprint)
├── pyproject.toml                 # Installable `defensive-tds-mvp` package (`tds` CLI)
├── tds_models.yaml                # Vendor-agnostic LLM registry (no API keys stored)
├── tds_rules.yaml                 # Custom defensive YAML static audit rules
├── cli/, security/, generator/,   # Polyglot 11-stack auditor, secret/dep guards,
│   sandbox/, reporting/, scripts/, # SARIF 2.1.0 exporter, runtime HTTP verifier,
│   reviewer/, rlaif/, app/, tests/ # benchmarking helpers, and 90 security tests
└── paper_study/
    ├── rlvr_en.py                 # Deterministic 6-metric RLVR verifier ($0)
    ├── benchmark_generator.py     # Leakage-free 200-train + 50-heldout generator
    ├── sample_onpolicy_15b.py     # Native-FP16 batched on-policy sampler
    ├── build_study_datasets.py    # Budget-guarded Teacher + debiased RLAIF builder
    ├── run_ablation_train.py      # 8 GB native-FP16 LoRA SFT/DPO trainer (Turing sm_75 fix)
    ├── eval_all_models.py         # Merged-LoRA + local Ollama 7B evaluator
    ├── eval_budget_sensitivity.py # 1,024-token budget sensitivity evaluator
    ├── blind_judge_eval.py        # Blind position-debiased LLM-as-a-Judge harness
    ├── analyze_and_plot.py        # Wilcoxon, bootstrap CI, Cohen's d, 300-DPI figures
    ├── data/                      # Benchmarks, dataset summaries, exact API cost ledger
    ├── results/                   # Raw per-scenario JSONLs & verified statistics JSONs
    ├── figures/                   # 300-DPI publication figures (fig1–fig4)
    └── paper/                     # PDF, LaTeX, BibTeX, Markdown twin, Korean summary
```

---

## Quick Reproduction

### 1. Run Deterministic Security Gate & 90 Invariant Tests (CPU Only, \$0)

```bash
pip install -e ".[dev]"
tds gate --skip-llm --with-secrets --with-deps
pytest -q
```

### 2. Recompute All Paper Statistics & Regenerate 300-DPI Figures (CPU Only, \$0)

```bash
pip install numpy scipy matplotlib
python paper_study/analyze_and_plot.py
```

### 3. Re-Run Full Training & Evaluation on an 8 GB CUDA GPU

```bash
# Requires PyTorch CUDA, transformers, peft, trl, datasets, accelerate
python paper_study/benchmark_generator.py
python paper_study/sample_onpolicy_15b.py --batch-size 8 --max-new-tokens 640
python paper_study/build_study_datasets.py --stage all --budget-usd 4.00
python paper_study/run_ablation_train.py --quant none --epochs 2 --stage2-epochs 1
python paper_study/eval_all_models.py --batch-size 8 --max-new-tokens 640
python paper_study/eval_budget_sensitivity.py
```

---

## Ethical Scope

This project is strictly defensive. Neither the static auditors nor the language-model training prompts generate exploit payloads, weaponized proofs-of-concept, or unauthorized scanning traffic. The six open-source audit slices come from public educational repositories inspected locally in read-only mode.

---

## Citation

```bibtex
@misc{hobbyprogrammer5000_2026_defensive_tds_rlvr_dpo,
  title  = {Closing the Edge--Frontier Gap in Defensive Code Review: Hybrid RLVR and On-Policy Preference Alignment on a Single 8 GB Consumer GPU},
  author = {hobby-programmer-5000 and Antigravity},
  year   = {2026},
  note   = {Human--AI Co-Authored Preprint and Reproducibility Artifact, MIT License},
  url    = {https://github.com/hobby-programmer-5000/defensive-tds-rlvr-dpo}
}
```

## References

- Zheng, L., Chiang, W.-L., Sheng, Y., Zhuang, S., Wu, Z., Zhuang, Y., Lin, Z., Li, Z., Li, D., Xing, E. P., Zhang, H., Gonzalez, J. E., & Stoica, I. (2023). Judging LLM-as-a-Judge with MT-Bench and Chatbot Arena. *Advances in Neural Information Processing Systems (NeurIPS)*, 36. https://doi.org/10.48550/arXiv.2306.05685
