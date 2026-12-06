# Defensive TDS: Execution-Verified Self-Play Alignment, Harness Auditing, and Zero-Tax Adapter Routing Across 50 Real Open-Source Repositories (v3.0.0)

[![Concept DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.24717733.svg)](https://doi.org/10.5281/zenodo.24717733)
[![v3.0.0 DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.24889767.svg)](https://doi.org/10.5281/zenodo.24889767)
[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)

> **Language:** [English (Primary)](#english) · [한국어 요약 (Korean)](#한국어-요약-korean)

---

<a id="english"></a>

## English

**Closing the Edge-Frontier Gap in Defensive Code Review on a Single 8 GB Consumer GPU**

- **Authors:** `hobby-programmer-5000` (`hobbyprogrammer5000@gmail.com`, Independent Researcher) and `Antigravity` (AI Co-Author, Google DeepMind AI Assistant). Full CRediT roles are documented in [CONTRIBUTORS.md](CONTRIBUTORS.md).
- **Zenodo Concept DOI (always resolves to latest version):** https://doi.org/10.5281/zenodo.24717733 (v3.0.0 frozen archive: https://doi.org/10.5281/zenodo.24889767; v2.0.1: https://doi.org/10.5281/zenodo.24739787)
- **Paper PDFs (v3.0.0):** [manuscript_en.pdf](paper_study/paper/manuscript_en.pdf) · [executive_summary_ko.pdf](paper_study/paper/executive_summary_ko.pdf)
- **LaTeX & BibTeX:** [paper_study/paper/paper.tex](paper_study/paper/paper.tex) · [paper_study/paper/references.bib](paper_study/paper/references.bib) (14/14 Crossref/DataCite verified DOIs)
- **Markdown Sources:** [paper_study/paper/paper.md](paper_study/paper/paper.md) · [paper_study/paper/summary_ko.md](paper_study/paper/summary_ko.md)
- **Release Notes (EN + KO):** [RELEASE_NOTES_v3.0.0.md](RELEASE_NOTES_v3.0.0.md)
- **50 Real-OSS Manifest:** [heldout_50_real_oss_manifest.json](paper_study/data/heldout_50_real_oss_manifest.json) (50 unique public GitHub repos and 50 unique 40-char commit SHAs across 8 backend stacks, 6,904 scanned files, 150 real deterministic static findings, 0% synthetic held-out leakage)
- **32-Task Disjoint Patch Training Suite:** [patch_train_bench.py](paper_study/patch_train_bench.py) (0% overlap with `exec16`; invariant: vulnerable `0/32`, reference `32/32`)
- **License:** MIT (strictly defensive scope, zero exploit payloads)

### What's New in v3.0.0

All local training and evaluation ran on a single 8 GB consumer GPU (NVIDIA RTX 2070 Max-Q, peak VRAM `<= 5.29 GB`) with **`$0` extra cloud cost** for all v3.0 local GPU experiments (cumulative v1.0-v3.0 cloud API spend: `USD 7.270987`, covering 1,100 blind judge evaluations and 4 hosted cloud tiers):

1. **Hardened UTF-8 / 90 s Execution Harness Audit (`$0` Re-Scoring):** Removing Windows 30 s Go/Rust/Java cold-compile timeouts and re-scoring all 19 saved v2.0 `exec16` runs left **15/15 local models unchanged** (`M0` 37.5%, `M5` 25.0%, `D0` 43.8%, `D5` 31.2%, `B1` 50.0%) while lifting all four cloud tiers (`A1 Gemma 4 26B Free`: `62.5% -> 87.5%`, `U1 Gemini 4 Hydrogen`: `81.2% -> 87.5%`, `A2 Gemini 3.8 Flash`: `81.2% -> 93.8%`, `A3 Gemini 4 Neon`: `87.5% -> 93.8%`).
2. **Complete 6-Tier Cloud Ceiling (`gemini-4-neon`):** Flagship `gemini-4-neon` (`$45.49/1k` audits, `23.22 s`) costs **11.1× more and runs 2.3× slower** than `gemini-3.8-flash` (`$4.10/1k`, `10.25 s`), yet matches it statistically on 50-OSS RLVR (`0.9911` vs. `0.9898`, *p* = 0.655), native compiler validity (`86.23%` vs. `91.83%`, *p* = 0.231), `exec16` Pass@1 (`15/16`, `93.8%` tie), and position-debiased blind judge evaluation (**exact 25-25 tie, 50.0%**, *p* = 1.000; `14.44` vs. `14.46/15`).
3. **Multi-Task SFT + Dual-Exec Self-Play RPO (`M6` 3-Seed + `D6`):**
   - `M6_rpo` (1,024-tok, seeds `42, 1337, 2026`) sets a new 3-seed local review SOTA on Qwen 1.5B (`0.9683 ± 0.0030` RLVR, `85.08 ± 2.79%` compile validity, `97.3%` stack consistency, `8.7%` truncation, `39.33/50` perfect audits). Seed-42 reaches `88.13%` native compiler validity (`34/50` all-valid, `+7.77 pp` over `M6_sft` `80.37%`, Wilcoxon *p* = 0.0284, exceeding `gemini-4-neon`'s `86.23%`) and beats local 7B `B1` **80.0%** (`40W–10L`, *p* = 2.39 × 10^-5) in blind judge scoring.
   - `D6_rpo` reaches **`16/16` (`100.0%`) `exec16` compilation** and recovers half the standalone alignment tax on DeepSeek 1.3B (`31.2% -> 37.5%`).
4. **Patch-Only LoRA Negative Control (`P1/P2`, `DP1/DP2`) and Zero-Tax PEFT Routing:** Pure 32-task patch-only LoRA drops both Qwen and DeepSeek to `3/16` (`18.8%`) from small-*N* (*N* = 32) LoRA overfitting below frozen base weights (`M0` `37.5%`, `D0` `43.8%`). Enabling `M6_rpo` for multi-stack grounded reviews and calling PEFT `disable_adapter()` (`0 MB` extra VRAM) for standalone drop-in patching dominates every monolithic weight configuration on a single 8 GB GPU.

![v3.0 50 Real Open-Source Benchmark](paper_study/figures_v3/fig1_oss50_ablation_v3.png)

### Headline Empirical Results (50/50 Real Public GitHub Repos + Hardened 90 s `exec16`)

| System (Budget) | 50-OSS RLVR [95% CI] | `file:line` | Native Compiler Validity | Clean `exec16` Pass@1 (Compile) | Latency | Cost / 1k |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| `M0`: Qwen 1.5B Base (640 / 1,024) | 0.5835 / 0.6647 | 5.0% / 5.5% | 46.33% / 64.83% | **37.5% (93.8%)** | 7.31 / 9.49 s | USD 0.00 |
| `B1`: Local 7B Ollama (640) | 0.7364 [0.680, 0.788] | 50.2% | 54.50% | 50.0% (93.8%) | 33.02 s | USD 0.00 |
| `M1`: Qwen 1.5B SFT (1,024) | 0.9629 [0.943, 0.980] | 98.3% | 84.10% | 25.0% (75.0%) | 11.23 s | USD 0.00 |
| `M5`: Review Self-Play RPO (640 / 1,024) | 0.8730 / 0.9670 | 97.8% | 65.87% / 84.50% | 25.0% (75.0%) | 8.84 / 10.18 s | USD 0.00 |
| **`M6`: Dual-Exec RPO (1,024, v3)** | **0.9698** *(3-seed 0.9683)* | **97.3%** | **88.13%** *(34/50 all-valid)* | 12.5% (68.8%) | **14.29 s** | **USD 0.00** |
| `P1`/`P2`: Qwen Patch-Only LoRA (v3) | - | - | - | 18.8% (81.2%) | - | USD 0.00 |
| `D0`: DeepSeek 1.3B Base (1,024) | 0.5446 [0.485, 0.599] | 0.0% | 6.00% | **43.8% (93.8%)** | 15.93 s | USD 0.00 |
| `D5`: DeepSeek Review RPO (1,024) | 0.8641 [0.841, 0.884] | 98.8% | 65.31% | 31.2% (87.5%) | 27.52 s | USD 0.00 |
| **`D6`: DeepSeek Dual-RPO (1,024, v3)** | **0.8635 [0.839, 0.887]** | **98.3%** | **60.83%** | **37.5% (100.0%)** | **13.15 s** | **USD 0.00** |
| `DP1`/`DP2`: DeepSeek Patch-Only (v3) | - | - | - | 18.8% (81.2%) | - | USD 0.00 |
| **`A1`: Gemma 4 26B Free API** | **0.9801 [0.965, 0.993]** | 96.3% | **91.43%** | **87.5% (100.0%)** | 48.66 s | **USD 0.00** |
| **`A2`: Gemini 3.8 Flash API** | **0.9898 [0.976, 1.000]** | **100.0%** | **91.83%** | **93.8% (100.0%)** | **10.25 s** | **USD 4.10** |
| `U1`: Gemini 4 Hydrogen API | 0.9931 [0.981, 1.000] | 100.0% | 86.40% | 87.5% (93.8%) | 9.27 s | USD 10.26 |
| `A3`: Gemini 4 Neon API (v3) | 0.9911 [0.979, 1.000] | 100.0% | 86.23% | 93.8% (93.8%) | 23.22 s | USD 45.49 |

![Hardened Execution Pass@1 and Alignment Tax Ablation](paper_study/figures_v3/fig2_exec16_harness_and_alignment_tax_v3.png)

![Six-Tier Edge-to-Cloud Pareto Frontier](paper_study/figures_v3/fig5_pareto_economics_v3.png)

### Quick Reproduction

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

### Citation

```bibtex
@misc{hobbyprogrammer5000_antigravity_2026_defensive_tds_v3,
  author       = {hobby-programmer-5000 and Antigravity (Google DeepMind AI Assistant)},
  title        = {Closing the Edge--Frontier Gap in Defensive Code Review: Execution-Verified Self-Play Alignment, Harness Auditing, and Zero-Tax Adapter Routing Across 50 Real Open-Source Repositories},
  year         = {2026},
  version      = {3.0.0},
  publisher    = {Zenodo},
  doi          = {10.5281/zenodo.24889767},
  url          = {https://doi.org/10.5281/zenodo.24889767}
}
```

---

<a id="한국어-요약-korean"></a>

## 한국어 요약 (Korean)

**단일 8 GB 소비자 GPU에서 방어적 코드 리뷰의 엣지-프론티어 격차 축소 (v3.0.0)**

본 연구는 단일 8 GB 소비자 GPU(NVIDIA RTX 2070 Max-Q, 피크 VRAM <= 5.29 GB)에서 동작하는 1.3B-1.5B 오픈웨이트 코딩 모델(`Qwen2.5-Coder-1.5B`, `DeepSeek-Coder-1.3B`)을 대상으로, 50개 실제 공개 GitHub 저장소(8개 백엔드 스택, 고유 40자 커밋 SHA 50개, 6,904개 실파일, 150건 실정적 탐지, 합성 평가 누출 0%)와 16개 실실행 보안 패치 과제(`exec16`)를 검증한다. v3.0.0의 로컬 GPU 실험은 추가 API 비용 `USD 0`으로 수행했으며, v1.0-v3.0 전체 누적 클라우드 API 지출은 `USD 7.270987`(블라인드 심판 1,100건 및 4개 클라우드 티어 포함)이다.

### v3.0.0 핵심 변경 및 실증 결과

1. **실행 하네스 UTF-8 / 90초 강화 및 `USD 0` 재채점:** 기존 Windows 30초 Go/Rust/Java 냉기동 타임아웃 편향을 제거하고 저장된 v2.0 `exec16` 출력 19개를 전수 재채점했다. 로컬 모델 15개는 0% 변동(`M0` 37.5%, `M5` 25.0%, `D0` 43.8%, `D5` 31.2%, `B1` 50.0%)이었고, 클라우드 4종은 모두 상승했다(`A1 Gemma 4 26B Free` `62.5% -> 87.5%`, `U1 Gemini 4 Hydrogen` `81.2% -> 87.5%`, `A2 Gemini 3.8 Flash` `81.2% -> 93.8%`, `A3 Gemini 4 Neon` `87.5% -> 93.8%`).
2. **6-Tier 클라우드 최상위 천장(`gemini-4-neon`) 측정:** 최상위 유료 추론 모델 `gemini-4-neon`(`USD 45.49/1k`, `23.22 s`)은 `gemini-3.8-flash`(`USD 4.10/1k`, `10.25 s`)보다 11.1배 비싸고 2.3배 느리지만, 50-OSS RLVR(`0.9911` vs. `0.9898`, *p* = 0.655), 네이티브 컴파일 유효율(`86.23%` vs. `91.83%`, *p* = 0.231), `exec16` Pass@1(`15/16`, `93.8%` 동률), 독립 블라인드 심판(**정확히 25승 25패 50.0% 무승부**, *p* = 1.000; `14.44` vs. `14.46/15`)에서 통계적 우위를 보이지 않았다.
3. **멀티태스크 SFT + 이중 실행 Self-Play RPO (`M6` 3-시드 + `D6`):**
   - `M6_rpo`(1,024토큰, 시드 `42, 1337, 2026`)는 3-시드 평균 `0.9683 ± 0.0030` RLVR, `85.08 ± 2.79%` 컴파일 유효율, `97.3%` 스택 일관성, `8.7%` 절단, `39.33/50` 만점으로 Qwen 1.5B 로컬 리뷰 신기록을 세웠다. 시드 42의 네이티브 컴파일 유효율은 `88.13%`(`34/50` 전원 통과, `M6_sft` `80.37%` 대비 `+7.77 pp`, Wilcoxon *p* = 0.0284)로 `gemini-4-neon`(`86.23%`)을 상회했으며, 블라인드 심판에서 로컬 7B `B1`에 **80.0%**(`40W-10L`, *p* = 2.39 × 10^-5)로 앞섰다.
   - `D6_rpo`는 DeepSeek 1.3B에서 `exec16` **16/16(100.0%) 컴파일**을 기록했고 단독 패치 정렬 세금의 절반을 회복했다(`31.2% -> 37.5%`).
4. **패치 전용 LoRA 음성 대조군(`P1/P2`, `DP1/DP2`)과 Zero-Tax PEFT 라우팅:** 리뷰 데이터를 제거하고 `exec16`과 0% 중복인 32개 패치 과제만 학습한 전용 LoRA는 소표본(*N* = 32) 과적합으로 Qwen과 DeepSeek 모두 `3/16`(`18.8%`)까지 떨어져 순정 베이스(`M0` `37.5%`, `D0` `43.8%`)를 밑돌았다. 단일 8 GB GPU에서는 근거 기반 멀티스택 리뷰에 `M6_rpo` LoRA를 켜고 단독 드롭인 패치에는 PEFT `disable_adapter()`(추가 VRAM `0 MB`)로 끄는 라우팅이 모든 단일 가중치 구성을 상회한다.

### 문서 및 아카이브 안내

- 영문 원고 PDF: [paper_study/paper/manuscript_en.pdf](paper_study/paper/manuscript_en.pdf)
- 국문 요약본 PDF: [paper_study/paper/executive_summary_ko.pdf](paper_study/paper/executive_summary_ko.pdf)
- 영문/국문 릴리스 노트: [RELEASE_NOTES_v3.0.0.md](RELEASE_NOTES_v3.0.0.md)
- Zenodo 아카이브: `v3.0.0` DOI https://doi.org/10.5281/zenodo.24889767 · Concept DOI https://doi.org/10.5281/zenodo.24717733
- 재현 명령어 및 인용(BibTeX)은 상단 영문 섹션과 동일하다.
