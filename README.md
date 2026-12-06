# Defensive TDS: Execution-Verified Self-Play Alignment, Harness Auditing, and Zero-Tax Adapter Routing Across 50 Real Open-Source Repositories (v3.0)

[![Concept DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.24717733.svg)](https://doi.org/10.5281/zenodo.24717733)
[![v2.0.1 DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.24739787.svg)](https://doi.org/10.5281/zenodo.24739787)

**Closing the Edge–Frontier Gap in Defensive Code Review on a Single 8 GB Consumer GPU**

- **Authors:** `hobby-programmer-5000` (`hobbyprogrammer5000@gmail.com`, Independent Researcher) & `Antigravity` (AI Co-Author, Google DeepMind AI Assistant) — full CRediT roles in [CONTRIBUTORS.md](CONTRIBUTORS.md)
- **Zenodo Concept DOI (always resolves to latest version):** https://doi.org/10.5281/zenodo.24717733 (v2.0.1 frozen archive: https://doi.org/10.5281/zenodo.24739787)
- **Paper PDFs (v3.0.0):** [manuscript_en.pdf](paper_study/paper/manuscript_en.pdf) · [executive_summary_ko.pdf](paper_study/paper/executive_summary_ko.pdf)
- **LaTeX & BibTeX:** [paper_study/paper/paper.tex](paper_study/paper/paper.tex) · [paper_study/paper/references.bib](paper_study/paper/references.bib) (14/14 Crossref/DataCite verified DOIs)
- **Markdown Sources:** [paper_study/paper/paper.md](paper_study/paper/paper.md) · [paper_study/paper/summary_ko.md](paper_study/paper/summary_ko.md)
- **50 Real-OSS Manifest:** [heldout_50_real_oss_manifest.json](paper_study/data/heldout_50_real_oss_manifest.json) (50 unique public GitHub repos & 50 unique 40-char commit SHAs)
- **32-Task Disjoint Patch Training Suite:** [patch_train_bench.py](paper_study/patch_train_bench.py) (0% overlap with `exec16`; invariant: vulnerable `0/32`, reference `32/32`)
- **License:** MIT (Strictly Defensive Scope — Zero Exploit Payloads)

---

## What's New in v3.0.0

Executed on a single 8 GB consumer GPU (NVIDIA RTX 2070 Max-Q, peak VRAM `<= 5.29 GB`, cumulative v1.0–v3.0 cloud API spend `USD 7.270987`, **$0 extra cloud cost** for all v3.0 local GPU experiments):

1. **Hardened UTF-8 / 90 s Execution Harness Audit (`$0` Re-Scoring):** Eliminating Windows 30 s Go/Rust/Java cold-compile timeouts left **15/15 local models unchanged** while lifting all four hosted cloud tiers (`A1 Gemma 4 26B Free`: `62.5% -> 87.5%`, `U1 Gemini 4 Hydrogen`: `81.2% -> 87.5%`, `A2 Gemini 3.8 Flash`: `81.2% -> 93.8%`, `A3 Gemini 4 Neon`: `87.5% -> 93.8%`).
2. **Complete 6-Tier Cloud Ceiling (`gemini-4-neon`):** Flagship `gemini-4-neon` (`$45.49/1k` audits, `23.22 s`) is **11.1x costlier and 2.3x slower** than `gemini-3.8-flash` (`$4.10/1k`, `10.25 s`) with statistically indistinguishable review RLVR (`0.9911` vs. `0.9898`, $p = 0.655$), an **exact 25–25 (50.0%, $p = 1.000$; `14.44` vs. `14.46/15`) blind judge tie**, and identical `15/16` (`93.8%`) `exec16` Pass@1.
3. **Multi-Task SFT + Dual-Exec Self-Play RPO (`M6` 3-Seed + `D6`):**
   - `M6_rpo` (1,024-tok) sets a **new 3-seed local review SOTA** on Qwen 1.5B (`0.9683 ± 0.0030` RLVR, `97.3%` stack consistency, `8.7%` truncation, seed-42 native compiler validity `88.13%`, **`+7.77 pp` over `M6_sft`**, Wilcoxon $p = 0.0284$, exceeding `gemini-4-neon`'s `86.23%`) and beats local 7B `B1` **80.0%** (`40W–10L`, $p = 2.39 \times 10^{-5}$) in blind judge evaluation.
   - `D6_rpo` achieves **`16/16` (`100.0%`) `exec16` compilation** and recovers half the standalone alignment tax on DeepSeek-1.3B (`31.2% -> 37.5%`).
4. **Patch-Only LoRA Negative Control (`P1/P2`, `DP1/DP2`) & Zero-Tax PEFT Routing:** Pure 32-task patch-only LoRA drops both Qwen and DeepSeek to `3/16` (`18.8%`) via small-$N$ LoRA overfitting below frozen base weights (`M0` `37.5%`, `D0` `43.8%`). Toggling `M6_rpo` ON for grounded multi-stack reviews and OFF via PEFT `disable_adapter()` (`0 MB` extra VRAM) for standalone drop-in patching strictly dominates every monolithic weight configuration.

![v3.0 50 Real Open-Source Benchmark](paper_study/figures_v3/fig1_oss50_ablation_v3.png)

---

## Headline Empirical Results (50/50 Real Public GitHub Repos + Hardened 90 s `exec16`)

| System (Budget) | 50-OSS RLVR [95% CI] | `file:line` | Native Compiler Validity | Clean `exec16` Pass@1 (Compile) | Latency | Cost / 1k |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| `M0`: Qwen 1.5B Base (640 / 1,024) | 0.5835 / 0.6647 | 5.0% / 5.5% | 46.33% / 64.83% | **37.5% (93.8%)** | 7.31 / 9.49 s | \$0.00 |
| `B1`: Local 7B Ollama (640) | 0.7364 [0.680, 0.788] | 50.2% | 54.50% | 50.0% (93.8%) | 33.02 s | \$0.00 |
| `M1`: Qwen 1.5B SFT (1,024) | 0.9629 [0.943, 0.980] | 98.3% | 84.10% | 25.0% (75.0%) | 11.23 s | \$0.00 |
| `M5`: Review Self-Play RPO (640 / 1,024) | 0.8730 / 0.9670 | 97.8% | 65.87% / 84.50% | 25.0% (75.0%) | 8.84 / 10.18 s | \$0.00 |
| **`M6`: Dual-Exec RPO (1,024, v3)** | **0.9698** *(3-seed 0.9683)* | **97.3%** | **88.13%** *(34/50 all-valid)* | 12.5% (68.8%) | **14.29 s** | **\$0.00** |
| `P1`/`P2`: Qwen Patch-Only LoRA (v3) | — | — | — | 18.8% (81.2%) | — | \$0.00 |
| `D0`: DeepSeek 1.3B Base (1,024) | 0.5446 [0.485, 0.599] | 0.0% | 6.00% | **43.8% (93.8%)** | 15.93 s | \$0.00 |
| `D5`: DeepSeek Review RPO (1,024) | 0.8641 [0.841, 0.884] | 98.8% | 65.31% | 31.2% (87.5%) | 27.52 s | \$0.00 |
| **`D6`: DeepSeek Dual-RPO (1,024, v3)** | **0.8635 [0.839, 0.887]** | **98.3%** | **60.83%** | **37.5% (100.0%)** | **13.15 s** | **\$0.00** |
| `DP1`/`DP2`: DeepSeek Patch-Only (v3) | — | — | — | 18.8% (81.2%) | — | \$0.00 |
| **`A1`: Gemma 4 26B Free API** | **0.9801 [0.965, 0.993]** | 96.3% | **91.43%** | **87.5% (100.0%)** | 48.66 s | **\$0.00** |
| **`A2`: Gemini 3.8 Flash API** | **0.9898 [0.976, 1.000]** | **100.0%** | **91.83%** | **93.8% (100.0%)** | **10.25 s** | **\$4.10** |
| `U1`: Gemini 4 Hydrogen API | 0.9931 [0.981, 1.000] | 100.0% | 86.40% | 87.5% (93.8%) | 9.27 s | \$10.26 |
| `A3`: Gemini 4 Neon API (v3) | 0.9911 [0.979, 1.000] | 100.0% | 86.23% | 93.8% (93.8%) | 23.22 s | \$45.49 |

![Hardened Execution Pass@1 and Alignment Tax Ablation](paper_study/figures_v3/fig2_exec16_harness_and_alignment_tax_v3.png)

![Six-Tier Edge-to-Cloud Pareto Frontier](paper_study/figures_v3/fig5_pareto_economics_v3.png)

---

## Quick Reproduction

```bash
# 1. Deterministic Security Gate, 93 Unit Tests & Live Exec Invariants (CPU Only, $0)
pip install -e ".[dev]"
tds gate --skip-llm --with-secrets --with-deps
pytest -q
python paper_study/executable_patch_bench.py
python paper_study/patch_train_bench.py

# 2. Recompute All v3.0 Statistics & Regenerate 5 300-DPI Figures (CPU Only, $0)
pip install numpy scipy matplotlib
python paper_study/analyze_and_plot_v3.py

# 3. Reproduce v3.0 Harness Rescore, Multi-Task Dual-RPO & Patch-Only Controls (Windows PowerShell)
.\paper_study\run_v3_powershell.ps1 -Stage status
.\paper_study\run_v3_powershell.ps1 -Stage rescore
.\paper_study\run_v3_powershell.ps1 -Stage qwen_m6
.\paper_study\run_v3_powershell.ps1 -Stage qwen_m6_seeds
.\paper_study\run_v3_powershell.ps1 -Stage patch_lora
.\paper_study\run_v3_powershell.ps1 -Stage deepseek_d6
```

---

## Citation

```bibtex
@misc{hobbyprogrammer5000_antigravity_2026_defensive_tds_v3,
  author       = {hobby-programmer-5000 and Antigravity (Google DeepMind AI Assistant)},
  title        = {Closing the Edge--Frontier Gap in Defensive Code Review: Execution-Verified Self-Play Alignment, Harness Auditing, and Zero-Tax Adapter Routing Across 50 Real Open-Source Repositories},
  year         = {2026},
  version      = {3.0.0},
  publisher    = {Zenodo},
  doi          = {10.5281/zenodo.24717733},
  url          = {https://doi.org/10.5281/zenodo.24717733}
}
```
