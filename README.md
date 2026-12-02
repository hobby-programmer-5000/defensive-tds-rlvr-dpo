# Defensive TDS: Execution-Verified Self-Play Preference Alignment Across 50 Real Open-Source Repositories (v2.0)

[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.24739787.svg)](https://doi.org/10.5281/zenodo.24739787)
[![Concept DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.24717733.svg)](https://doi.org/10.5281/zenodo.24717733)

**Closing the Edge–Frontier Gap in Defensive Code Review on a Single 8 GB Consumer GPU**

- **Authors:** `hobby-programmer-5000` (`hobbyprogrammer5000@gmail.com`, Independent Researcher) & `Antigravity` (AI Co-Author, Google DeepMind AI Assistant) — full CRediT roles in [CONTRIBUTORS.md](CONTRIBUTORS.md)
- **Zenodo Preprint Archive (Permanent DOI):** https://doi.org/10.5281/zenodo.24739787 (Version `2.0.1`) · Concept DOI (all versions): https://doi.org/10.5281/zenodo.24717733
- **Paper PDFs (v2.0.0):** [manuscript_en.pdf](paper_study/paper/manuscript_en.pdf) · [executive_summary_ko.pdf](paper_study/paper/executive_summary_ko.pdf)
- **LaTeX & BibTeX:** [paper_study/paper/paper.tex](paper_study/paper/paper.tex) · [paper_study/paper/references.bib](paper_study/paper/references.bib) (14/14 verified DOIs)
- **Markdown Sources:** [paper_study/paper/paper.md](paper_study/paper/paper.md) · [paper_study/paper/summary_ko.md](paper_study/paper/summary_ko.md)
- **50 Real-OSS Manifest:** [heldout_50_real_oss_manifest.json](paper_study/data/heldout_50_real_oss_manifest.json) (50 unique public GitHub repos & 50 unique 40-char commit SHAs)
- **License:** MIT (Strictly Defensive Scope — Zero Exploit Payloads)

---

## Overview

Unaligned 1.3B–1.5B local coding models run on developer laptops with zero code egress, yet fail systematically on multi-stack static security audit synthesis. Across **50 strictly real public GitHub repositories** spanning eight backend stacks (`FastAPI`, `Django`, `Flask`, `Express/NestJS`, `Next.js`, `Spring Boot`, `Go Web`, `Rust Web`; 6,904 scanned source files, 150 real deterministic static findings, 193,916 cumulative stars, zero synthetic held-out leakage), unaligned `Qwen2.5-Coder-1.5B-Instruct` (`M0`) omits inline `file:line` citations in 100.0% of audits and compiles only 46.33% of fenced code blocks under native toolchains (composite RLVR `0.5835`). Base `DeepSeek-Coder-1.3B-Instruct` (`D0`) scores `0.5639` RLVR with `0.0%` exact `file:line` grounding and `8.67%` native compiler code validity.

This v2.0 release solves four core empirical challenges on a single 8 GB consumer GPU (NVIDIA RTX 2070 Max-Q, peak VRAM `<= 5.29 GB`, cumulative total cloud API spend `USD 4.336161` across v1.0+v2.0):

1. **Two-Level Real Execution Verification:** Level A compiles every fenced code block across all 50 real-OSS reviews via five native compilers/parsers (Python `ast.parse`/`compile`, Node v24 `stripTypeScriptTypes`, `javac`, `gofmt -e`, `rustc --edition 2021`). Level B executes 16 live runnable security-patch unit tests (`pytest`, `node --test`, `javac`+`java`, `go test`, `rustc --test`; invariant: vulnerable starter `0/16`, reference patch `16/16`).
2. **100% Real Public GitHub Held-Out Split:** All 50 held-out scenarios come from 50 unique public GitHub repositories with 50 unique commit SHAs and 0% synthetic held-out leakage.
3. **Pure $\pi_{\text{SFT}}$ Self-Play Execution-Verified RPO (`M5` / `D5`):** Replaces stale `M0` negatives (`M4`, step-1 gap `171.8` nats, insignificant `+3.40 pp` compile gain, $p = 0.468$) with 100% self-generated $\pi_{\text{SFT}}$ pairs filtered by real 5-language compilers and trained with DPO+NLL (`sigmoid + 0.1*sft`, 14–19 min, `$0` extra API cost).
4. **3-Seed Replication, 2nd Architecture Family & Multi-Tier Cloud Baselines:** Replicates across 3 seeds (`42, 1337, 2026`), transfers to `DeepSeek-Coder-1.3B-Instruct` (Llama MHA), and benchmarks against local 7B (`qwen2.5:7b-instruct`) plus three Google hosted cloud API tiers (`gemma-4-26b-a4b-it`, `gemini-3.8-flash`, `gemini-4-hydrogen`).

![50 Real Open-Source Benchmark](paper_study/figures_v2/fig1_oss50_ablation_v2.png)

---

## Headline Empirical Results (50/50 Real Public GitHub Repositories + 16-Task Execution Pass@1)

| System (Budget) | 50-OSS RLVR [95% CI] | `file:line` | Native Compiler Validity | Block Compile | 16-Task Exec Pass@1 (Compile) | Latency | Cost / 1k |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `M0`: Qwen 1.5B Base (640) | 0.5835 [0.532, 0.630] | 5.0% | 46.33% | 52.9% (64/121) | 37.5% (93.8%) | 7.31 s | \$0.00 |
| `M2`: Off-Policy DPO (640) | 0.7031 [0.656, 0.747] | 35.2% | 46.71% | 55.2% (74/134) | 37.5% (93.8%) | 6.32 s | \$0.00 |
| `B1`: Local 7B Ollama (640) | 0.7364 [0.680, 0.788] | 50.2% | 54.50% | 52.5% (95/181) | 50.0% (93.8%) | 33.02 s | \$0.00 |
| `M3`: 1-Stage DPO (640) | 0.7899 [0.758, 0.821] | 43.7% | 41.47% | 67.5% (54/80) | 37.5% (93.8%) | 7.04 s | \$0.00 |
| `M1`: Qwen 1.5B SFT (640) | 0.8711 [0.854, 0.887] | 98.3% | 54.50% | 58.7% (74/126) | 25.0% (75.0%) | 6.29 s | \$0.00 |
| `M4`: Stale-Neg DPO (640) | 0.8702 [0.850, 0.890] | 98.3% | 57.90% | 58.8% (77/131) | 31.2% (68.8%) | 6.25 s | \$0.00 |
| **`M5`: Self-Play Exec-RPO (640)** | **0.8730 [0.853, 0.892]** | **97.8%** | **65.87%** | **63.2% (86/136)** | 25.0% (75.0%) | **8.84 s** | **\$0.00** |
| **`M5`: Self-Play Exec-RPO (1,024)** | **0.9670 [0.946, 0.985]** | **97.8%** | **84.50%** | **82.5% (132/160)** | — | **10.18 s** | **\$0.00** |
| `D0`: DeepSeek 1.3B Base (1,024) | 0.5446 [0.485, 0.599] | 0.0% | 6.00% | 57.1% (4/7) | 43.8% (93.8%) | 15.93 s | \$0.00 |
| `D1`: DeepSeek 1.3B SFT (1,024) | 0.8669 [0.844, 0.889] | 96.8% | 49.33% | 53.4% (63/118) | 31.2% (81.2%) | 29.56 s | \$0.00 |
| **`D5`: DeepSeek Exec-RPO (1,024)** | **0.8641 [0.841, 0.884]** | **98.8%** | **65.31%** | **68.3% (97/142)** | 31.2% (81.2%) | **27.52 s** | **\$0.00** |
| `A1`: Gemma 4 26B (Free API) | 0.9801 [0.965, 0.993] | 96.3% | 91.43% | 93.0% (133/143) | 62.5% (100.0%) | 48.66 s | \$0.00 |
| `A2`: Gemini 3.8 Flash (API) | 0.9898 [0.976, 1.000] | 100.0% | 91.83% | 90.0% (99/110) | 81.2% (87.5%) | 10.25 s | \$4.10 |
| `U1`: Gemini 4 Hydrogen (API) | 0.9931 [0.981, 1.000] | 100.0% | 86.40% | 84.4% (119/141) | 81.2% (87.5%) | 9.27 s | \$10.26 |

- **Statistically Significant Native Compiler Gains Across Two Families:** `M5` beats `M1` by **`+11.37 pp`** at 640 tokens (Wilcoxon $p = 0.0296$) and `D5` beats `D1` by **`+15.98 pp`** at 1,024 tokens ($p = 0.0289$), whereas stale-negative `M4` is insignificant ($+3.40\text{ pp}$, $p = 0.468$).
- **600 v2.0 Blind Position-Debiased Judge Matchups (`gemini-3.5-flash-lite`):** `M5` (640-tok) wins **92.0%** vs. `M3`, **90.0%** vs. `M0`, **80.0%** vs. `M2`, **78.0%** vs. local 7B `B1` ($p = 9.02 \times 10^{-5}$, 3.7x faster), **70.0%** vs. `M1` SFT (`35W–15L`, $p = 0.0066$, winning both swap orders `76% / 64%`), and **64.0%** vs. `M4` (`32W–18L`).
- **3-Seed Replication (`42, 1337, 2026`):** `M5` beats `M1` on 3/3 seeds at both budgets (`640-tok` block compile `59.4 ± 2.1% -> 63.7 ± 0.5%`, 4.3x lower std; `1,024-tok` RLVR `0.9603 ± 0.0033 -> 0.9639 ± 0.0027`, `38.67/50` perfect reviews).
- **Honest Cross-Family Alignment Tax (`exec16`):** Review-only SFT drops standalone standard-library `Execution Pass@1` by `-12.5 pp` identically on both families (`Qwen: 37.5% -> 25.0%`; `DeepSeek: 43.8% -> 31.2%`) due to framework-import over-conditioning.
- **Break-Even Economics:** Reproducing `M5` costs `USD 1.98` (Stage-1 Teacher) + `USD 0.00` (Stage-2 Self-Play) + ~28 min on an 8 GB GPU, breaking even after ~193 audits vs. `gemini-4-hydrogen` (`$10.26/1k`) or ~483 audits vs. `gemini-3.8-flash` (`$4.10/1k`) with zero code egress.

![Execution Pass@1 and Cross-Family Compiler Gains](paper_study/figures_v2/fig2_exec_pass1_and_multiseed.png)

---

## Quick Reproduction

```bash
# 1. Deterministic Security Gate, 90 Unit Tests & 16-Task Exec Invariant (CPU Only, $0)
pip install -e ".[dev]"
tds gate --skip-llm --with-secrets --with-deps
pytest -q
python paper_study/executable_patch_bench.py

# 2. Recompute All v2.0 Statistics & Regenerate 5 300-DPI Figures (CPU Only, $0)
pip install numpy scipy matplotlib
python paper_study/analyze_and_plot_v2.py

# 3. Reproduce v2.0 Self-Play Execution-RPO Training & Evaluation (8 GB CUDA GPU)
python paper_study/harvest_real_oss_50.py
python paper_study/build_m5_sft_onpolicy.py --tag m5_qwen_s42 --sft-adapter M1_sft_15b
python paper_study/extract_selfplay_pairs.py --rollouts rollouts_m5_qwen_s42.jsonl --out ds_m5_selfplay_qwen_s42.jsonl --meta ds_m5_selfplay_qwen_s42_meta.json
python paper_study/train_v2_models.py --kind rpo_dpo --run-name M5_selfplay_exec_dpo_15b --dataset ds_m5_selfplay_qwen_s42.jsonl --init-adapter M1_sft_15b --epochs 2 --lr 5e-5 --beta 0.1 --sft-weight 0.1 --seed 42
python paper_study/eval_v2_all.py --kind local --tag M5_selfplay_exec_dpo_15b --adapter M5_selfplay_exec_dpo_15b --suites oss50 exec16 --max-new-tokens 640
```

---

## Citation

```bibtex
@misc{hobbyprogrammer5000_antigravity_2026_defensive_tds_v2,
  author       = {hobby-programmer-5000 and Antigravity (Google DeepMind AI Assistant)},
  title        = {Closing the Edge--Frontier Gap in Defensive Code Review: Execution-Verified Self-Play Preference Alignment Across 50 Real Open-Source Repositories},
  year         = {2026},
  version      = {2.0.1},
  publisher    = {Zenodo},
  doi          = {10.5281/zenodo.24739787},
  url          = {https://doi.org/10.5281/zenodo.24739787}
}
```
