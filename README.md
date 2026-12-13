# Defensive TDS: Token-Normalized Self-Play RPO, Execution-Guided Self-Repair, and 8 GB Scaling Across 50 Real Open-Source Repositories and 80 Live Patch Suites (v4.0.0)

[![Concept DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.24717733.svg)](https://doi.org/10.5281/zenodo.24717733)
[![v4.0.1 Archive DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.24920975.svg)](https://doi.org/10.5281/zenodo.24920975)
[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)

> **Language:** [English (Primary)](#english) · [한국어 요약 (Korean)](#한국어-요약-korean)

---

<a id="english"></a>

## English

**Closing the Edge-Frontier Gap in Defensive Code Review on a Single 8 GB Consumer GPU**

- **Authors:** `hobby-programmer-5000` (`hobbyprogrammer5000@gmail.com`, Independent Researcher) and `Antigravity` (AI Co-Author, Google DeepMind AI Assistant). Full CRediT roles are documented in [CONTRIBUTORS.md](CONTRIBUTORS.md).
- **Zenodo Concept DOI (always resolves to latest version):** https://doi.org/10.5281/zenodo.24717733 (v4.0.1 complete archival bundle for v4.0.0: https://doi.org/10.5281/zenodo.24920975; v3.0.0: https://doi.org/10.5281/zenodo.24889767; v2.0.1: https://doi.org/10.5281/zenodo.24739787)
- **Paper PDFs (v4.0.0):** [manuscript_en.pdf](paper_study/paper/manuscript_en.pdf) · [executive_summary_ko.pdf](paper_study/paper/executive_summary_ko.pdf)
- **LaTeX & BibTeX:** [paper_study/paper/paper.tex](paper_study/paper/paper.tex) · [paper_study/paper/references.bib](paper_study/paper/references.bib) (14/14 Crossref/DataCite verified DOIs)
- **Markdown Sources:** [paper_study/paper/paper.md](paper_study/paper/paper.md) · [paper_study/paper/summary_ko.md](paper_study/paper/summary_ko.md)
- **Release Notes (EN + KO):** [RELEASE_NOTES_v4.0.0.md](RELEASE_NOTES_v4.0.0.md)
- **50 Real-OSS Manifest:** [heldout_50_real_oss_manifest.json](paper_study/data/heldout_50_real_oss_manifest.json) (50 unique public GitHub repos and 50 unique 40-char commit SHAs across 8 backend stacks, 6,904 scanned files, 150 real deterministic static findings, 0% synthetic held-out leakage)
- **80-Task Held-Out Live Patch Suite (`exec80`):** [exec80_bench.py](paper_study/exec80_bench.py) (8 stacks × 10 live runnable tasks = 80 tasks across `pytest`, `node --test`, `javac + java`, `go test`, and `rustc --test`; verified invariant: vulnerable `0/80`, reference `80/80`, `0/0/0` overlap with `patch_train_bench.py`)
- **32-Task Disjoint Patch Training Suite:** [patch_train_bench.py](paper_study/patch_train_bench.py) (0% overlap with `exec80`; invariant: vulnerable `0/32`, reference `32/32`)
- **License:** MIT (strictly defensive scope, zero exploit payloads)

### What's New in v4.0.0

All local training and evaluation ran sequentially on a single 8 GB consumer GPU (NVIDIA RTX 2070 Max-Q, peak VRAM <= 5.56 GB). Cumulative v1.0-v4.0 cloud API expenditure across all 4 hosted cloud tiers and 1,400 blind judge evaluations is `USD 10.646730` (`v4.0.0` incremental spend `USD 3.375743`). The v4.0.0 study spans **53 complete 50-repo evaluations**, **19 live `exec80` models** (15 local + 4 cloud), **9 local `EGR-2` 2-turn self-repair runs**, and **1,150 real-OSS blind position-debiased judge matchups**:

1. **5×-Expanded Live Security-Patch Suite (`exec80`, 8 Stacks × 10 Tasks = 80 Tasks):** Scales the hardened 90 s UTF-8 execution benchmark from 16 to 80 live tasks (`30 pytest`, `20 node --test`, `10 javac + java`, `10 go test`, `10 rustc --test`), cutting 95% Wilson CIs from ±24 pp to ±10.9 pp with programmatic `0/0/0` overlap against `patch_train_bench.py` and verified invariants (`0/80` vulnerable, `80/80` reference).
2. **Token-Normalized KL-Anchored Self-Play RPO (`M7` 3-Seed + `D7`, Alignment Tax Eliminated):** Keeping the exact same Stage-1 adapters (`M6_sft*`) and self-play preference pairs (`ds_v3_dual_*`), switching only the Stage-2 loss from unnormalized `sigmoid` (`beta = 0.1`, `M6`) to TRL 1.19's per-token length-normalized `sigmoid_norm` (`beta = 2.0`, `lambda_sft = 0.2`, `M7`) removes the 23:1 review-to-patch completion-token gradient asymmetry. Across 3 seeds (`42, 1337, 2026`), `M7` sets a new 1.5B local review record (`0.9688 ± 0.0042` RLVR, peak seed-1337 `0.9722`; `85.37 ± 3.02%` native compiler validity; `98.7%` stack consistency, seed-42 `100.0%`; `8.66 s` latency, faster than `gemini-3.8-flash` `10.25 s`; **84.0%** blind judge win rate over 4.7× larger local 7B `B1`, `42-8`, *p* = 1.16 × 10^-6) while lifting `exec80` Pass@1 from `M6`'s `20/80` (`25.0%`) to `35.8 ± 7.1%` (seed-42 `27/80`, `+8.75 pp`, exact McNemar *p* = 0.0391; seed-2026 `35/80 = 43.8%`, `+18.75 pp`, *p* = 0.000275; vs. base `M0` `28/80 = 35.0%`, *p* = 1.000).
3. **Execution-Guided 2-Turn Compiler Self-Repair (`EGR-2`, 0 MB Extra VRAM, `USD 0` API):** Feeding scrubbed native compiler and unit-test stderr/stdout (`<WORKDIR>/`) on Turn-1 failures back into the same frozen local weights improves **9/9 evaluated local models monotonically** (`0` regressions, exact two-sided sign test *p* = 0.00391, mean `+4.31 pp`, 31 tasks repaired: **27 from test assertion diagnostics = 87.1%**, **4 from compile errors = 12.9%**). `M7 + EGR-2` reaches `31/80` (`38.8%`, `+13.75 pp` over `M6`, *p* = 0.00342), passing both `M0` (`35.0%`) and `M0 + EGR-2` (`37.5%`) inside a single 1.5B adapter; `D0` reaches `40.0%`, `Q3` 3B reaches `50.0%`, and `B1` 7B reaches `52.5%`.
4. **8 GB 3B 4-Bit QLoRA (`Q3`) and 4-Bit NF4 Merge-Drift Discovery:** Single-adapter 4-bit `Q3_sft` (`Qwen2.5-Coder-3B-Instruct`, peak `4.25 GB` VRAM) achieves `0.9693` RLVR, `86.42%` compile validity, `100.0%` stack consistency, and `35/80` (`43.8%`) `exec80` Pass@1 with **0.0 pp alignment tax** vs. `Q3_base` (`35/80`, *p* = 1.000). By contrast, calling `merge_and_unload()` on 4-bit NF4 weights before Stage-2 RPO (`Q3_rpo`, `5.56 GB` VRAM) causes severe re-quantization drift (`first_logps_chosen = -286.35` vs. fp16 `M7` `-148.82`), dropping `oss50` RLVR by `-0.2361` (`0.9693 -> 0.7333`, *p* = 9.75 × 10^-10) and blind judge win rate vs. fp16 `M6` to `24.0%` (`12-38`, *p* = 0.000306), even though `exec80` reaches `36 -> 40/80` (`50.0%`). Practical 8 GB rule: deploy fp16 multi-stage `M7 + EGR-2` (1.5B) or single-adapter 4-bit `Q3_sft` (3B), never merging LoRA into 4-bit NF4 weights between stages.
5. **Monotonic 4-Tier Cloud `exec80` Ladder and Patch Economics:** On 80 tasks, cloud tiers separate monotonically: `A1 Gemma 4 26B Free` `70/80` (`87.5%`, `USD 0`) -> `A2 Gemini 3.8 Flash` `72/80` (`90.0%`, `100.0%` compile, `USD 1.74/1k` patches) -> `U1 Gemini 4 Hydrogen` `75/80` (`93.8%`, `USD 4.43/1k`) -> `A3 Gemini 4 Neon` `76/80` (`95.0%`, `USD 32.28/1k`). `A3` beats free `A1` by `+7.50 pp` (`6-0`, *p* = 0.0313), but costs **18.6× more per patch** and **11.1× more per review** than `A2` for a non-significant `+5.00 pp` patch gain (*p* = 0.219) and an exact 25-25 blind review tie.

![v4.0 50 Real Open-Source Benchmark](paper_study/figures_v4/fig1_oss50_ablation_v4.png)

### Headline Empirical Results (50/50 Real Public GitHub Repos + Live `exec80` + `EGR-2`)

| System | `oss50` RLVR [95% CI] | Stack | Review Comp. | Lat. | `exec80` Pass@1 (Comp.) | `exec80` + `EGR-2` | Cost / 1k (Rev / Patch) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `M0`: Qwen 1.5B Base | 0.6647 [0.617, 0.707] | 62.0% | 64.83% | 9.49 s | 28/80 (35.0%, 93.8%) | **30/80 (37.5%, +2.5)** | USD 0 / USD 0 |
| `M1`: Qwen 1.5B SFT | 0.9629 [0.943, 0.980] | 88.0% | 84.10% | 11.23 s | 17/80 (21.2%, 86.2%) | - | USD 0 / USD 0 |
| `M5`: Qwen Review RPO | 0.9670 [0.946, 0.985] | 94.0% | 84.50% | 10.18 s | 18/80 (22.5%, 86.2%) | - | USD 0 / USD 0 |
| `M6`: Qwen Dual-RPO (v3) | 0.9698 [0.948, 0.988] | 98.0% | **88.13%** | 14.29 s | 20/80 (25.0%, 85.0%) | 25/80 (31.2%, +6.2) | USD 0 / USD 0 |
| **`M7`: TokNorm RPO (s42, v4)** | **0.9702 [0.948, 0.988]** | **100.0%** | 82.03% | **8.66 s** | **27/80 (33.8%, 88.8%)** | **31/80 (38.8%, +5.0)** | **USD 0 / USD 0** |
| **`M7`: TokNorm (s1337 / s2026)** | **0.9722 / 0.9641** | **98.0%** | **86.17% / 87.91%** | **9.29 / 8.80 s** | **24/80 (30.0%) / 35/80 (43.8%)** | - | **USD 0 / USD 0** |
| `D0`: DeepSeek 1.3B Base | 0.5446 [0.485, 0.599] | 2.0% | 6.00% | 15.93 s | 27/80 (33.8%, 93.8%) | **32/80 (40.0%, +6.2)** | USD 0 / USD 0 |
| `D5`: DeepSeek Review RPO | 0.8641 [0.841, 0.884] | 38.0% | 65.31% | 27.52 s | 26/80 (32.5%, 90.0%) | - | USD 0 / USD 0 |
| `D6`: DeepSeek Dual (v3) | 0.8635 [0.839, 0.887] | 20.0% | 60.83% | 13.15 s | 25/80 (31.2%, 90.0%) | 27/80 (33.8%, +2.5) | USD 0 / USD 0 |
| `D7`: DeepSeek TokNorm (v4) | 0.8617 [0.833, 0.888] | 30.0% | 64.93% | 20.15 s | 22/80 (27.5%, 91.2%) | 23/80 (28.7%, +1.2) | USD 0 / USD 0 |
| `Q3`: Qwen 3B Base (4-bit) | 0.7377 [0.715, 0.758] | 68.0% | 73.95% | 36.23 s | 35/80 (43.8%, 92.5%) | **39/80 (48.8%, +5.0)** | USD 0 / USD 0 |
| **`Q3`: Qwen 3B SFT (4-bit, v4)** | **0.9693 [0.948, 0.987]** | **100.0%** | **86.42%** | 49.58 s | **35/80 (43.8%, 92.5%)** | - | **USD 0 / USD 0** |
| `Q3`: 3B 4b-Merge* (v4) | 0.7333 [0.701, 0.763] | 60.0% | 64.62% | 87.42 s | 36/80 (45.0%, 93.8%) | **40/80 (50.0%, +5.0)** | USD 0 / USD 0 |
| `B1`: Local 7B Ollama | 0.7364 [0.680, 0.788] | 72.0% | 54.50% | 33.02 s | 38/80 (47.5%, 93.8%) | **42/80 (52.5%, +5.0)** | USD 0 / USD 0 |
| **`A1`: Gemma 4 26B Free** | **0.9801 [0.965, 0.993]** | 94.0% | **91.43%** | 48.66 s | **70/80 (87.5%, 98.8%)** | - | **USD 0 / USD 0** |
| **`A2`: Gemini 3.8 Flash** | **0.9898 [0.976, 1.000]** | **100.0%** | **91.83%** | **10.25 s** | **72/80 (90.0%, 100.0%)** | - | **USD 4.10 / USD 1.74** |
| `U1`: Gemini 4 Hydrogen | 0.9931 [0.981, 1.000] | 100.0% | 86.40% | 9.27 s | 75/80 (93.8%, 98.8%) | - | USD 10.26 / USD 4.43 |
| `A3`: Gemini 4 Neon | 0.9911 [0.979, 1.000] | 100.0% | 86.23% | 23.22 s | **76/80 (95.0%, 98.8%)** | - | USD 45.49 / USD 32.28 |

![v4.0 exec80 Pass@1 and EGR-2 Compiler Self-Repair](paper_study/figures_v4/fig2_exec80_and_egr2_v4.png)

![v4.0 8 GB Capability Plane and Six-Tier Patch Economics](paper_study/figures_v4/fig5_pareto_and_4bit_v4.png)

### Quick Reproduction

```bash
# 1. Deterministic Security Gate, 96 Unit Tests & Live exec80 Invariants (CPU Only, $0)
pip install -e ".[dev]"
tds gate --skip-llm --with-secrets --with-deps
pytest -q
python paper_study/exec80_bench.py
python paper_study/patch_train_bench.py

# 2. Recompute All v4.0 Statistics & Regenerate 5 300-DPI Figures (CPU Only, $0)
pip install numpy scipy matplotlib
python paper_study/analyze_and_plot_v4.py

# 3. Reproduce v4.0 Token-Normalized RPO (M7/D7), 3B QLoRA (Q3), exec80, and EGR-2 (Windows PowerShell)
.\paper_study\run_v4_powershell.ps1 -Stage status
.\paper_study\run_v4_powershell.ps1 -Stage m7_d7_train
.\paper_study\run_v4_powershell.ps1 -Stage q3_train
.\paper_study\run_v4_powershell.ps1 -Stage exec80_local
.\paper_study\run_v4_powershell.ps1 -Stage egr2
```

**Safety note:** the `exec16` / `exec80` / `EGR-2` stages compile and run untrusted model-written code on the host with no sandbox (only credential-like environment variables are withheld from it), so run them in a disposable VM or container.

### Citation

```bibtex
@misc{hobbyprogrammer5000_antigravity_2026_defensive_tds_v4,
  author       = {hobby-programmer-5000 and Antigravity (Google DeepMind AI Assistant)},
  title        = {Closing the Edge--Frontier Gap in Defensive Code Review: Token-Normalized Self-Play RPO, Execution-Guided Self-Repair, and 8 GB Scaling Across 50 Real Open-Source Repositories and 80 Live Patch Suites},
  year         = {2026},
  version      = {4.0.1},
  publisher    = {Zenodo},
  doi          = {10.5281/zenodo.24920975},
  url          = {https://doi.org/10.5281/zenodo.24920975}
}
```

---

<a id="한국어-요약-korean"></a>

## 한국어 요약 (Korean)

**단일 8 GB 소비자 GPU에서 방어적 코드 리뷰의 엣지-프론티어 격차 해소: 토큰 정규화 Self-Play RPO, 실행 유도 자가수리 및 8 GB 스케일링 (v4.0.0)**

본 연구는 단일 8 GB 소비자 GPU(NVIDIA RTX 2070 Max-Q, 피크 VRAM <= 5.56 GB)에서 동작하는 1.3B-3B 오픈웨이트 코딩 모델(`Qwen2.5-Coder-1.5B/3B`, `DeepSeek-Coder-1.3B`)을 대상으로, 50개 실제 공개 GitHub 저장소(8개 백엔드 스택, 고유 40자 커밋 SHA 50개, 6,904개 실파일, 150건 실정적 탐지, 합성 누출 0%)와 5배 확장된 80개 실실행 보안 패치 벤치마크(`exec80`, 19모델 전수 평가)를 검증한다. v1.0-v4.0 전체 누적 클라우드 API 지출은 `USD 10.646730`(v4.0 순지출 `USD 3.375743`, 4개 클라우드 티어 및 블라인드 심판 1,400건 포함)이다.

### v4.0.0 핵심 확장 및 실증 결과

1. **5배 확장 실실행 보안 패치 벤치마크 (`exec80`, 8스택 × 10과제 = 80과제):** 기존 16과제(`exec16`)를 80과제로 5배 확장(`pytest` 30, `node --test` 20, `javac + java` 10, `go test` 10, `rustc --test` 10)해 95% Wilson 신뢰구간을 ±24 pp에서 ±10.9 pp로 축소했다. `patch_train_bench.py`(32과제)와 `0/0/0` 중복, 취약 코드 `0/80` · 참조 패치 `80/80` 통과 불변식을 실행 검증했다.
2. **토큰 정규화 KL-고정 Self-Play RPO (`M7` 3-시드 + `D7`, Alignment Tax 해소):** `M6`(비정규화 `sigmoid`, `beta = 0.1`)와 동일한 Stage-1 가중치·동일한 Self-Play 쌍 위에서 목적함수만 완료 토큰 길이 정규화(`sigmoid_norm`, `beta = 2.0`, `lambda_sft = 0.2`)로 교체해 23:1 리뷰-패치 토큰 기울기 비대칭을 제거했다. `M7`은 3-시드(`42, 1337, 2026`) 평균 `oss50` RLVR `0.9688 ± 0.0042`(시드 1337 `0.9722`), 컴파일 `85.37 ± 3.02%`, 스택 일관성 `98.7%`(시드 42 `100.0%`), 지연 `8.66 s`(`gemini-3.8-flash` `10.25 s`보다 빠름), 로컬 7B `B1` 대비 블라인드 심판 **84.0%**(`42-8`, *p* = 1.16 × 10^-6)를 달성하면서, `exec80` Pass@1을 `M6`(`20/80 = 25.0%`) 대비 시드 42 `27/80`(`+8.75 pp`, McNemar *p* = 0.0391), 시드 2026 `35/80 = 43.8%`(`+18.75 pp`, *p* = 0.000275), 3-시드 평균 `35.8 ± 7.1%`로 끌어올려 순정 베이스 `M0`(`28/80 = 35.0%`, *p* = 1.000) 대비 Alignment Tax를 단일 어댑터 내부에서 없앴다.
3. **실행 유도 2-Turn 컴파일러 자가수리 (`EGR-2`, 추가 VRAM `0 MB`, `USD 0`):** Turn-1 실패 과제에 5개 네이티브 컴파일러·단위테스트 진단 로그(임시 경로 `<WORKDIR>/` 마스킹)를 동일 모델에 재주입한 결과, **평가한 9/9 전 로컬 모델이 예외 없이 단조 상승**했다(평균 `+4.31 pp`, 퇴행 0건, 양측 부호검정 *p* = 0.00391, 총 31건 수리: 테스트 진단 27건 87.1% / 컴파일 오류 4건 12.9%). `M7 + EGR-2`는 `31/80`(`38.8%`, `M6` 대비 `+13.75 pp`, *p* = 0.00342)으로 `M0`(`35.0%`)와 `M0 + EGR-2`(`37.5%`)를 모두 앞섰고, `D0` `40.0%`, `Q3` 3B `50.0%`, `B1` 7B `52.5%`까지 상승했다.
4. **8 GB 3B 4-bit QLoRA (`Q3`) 및 4-bit NF4 병합 드리프트 규명:** `Qwen2.5-Coder-3B-Instruct` 4-bit 단일 어댑터 `Q3_sft`(피크 `4.25 GB` VRAM)는 `oss50` `0.9693` RLVR · `86.42%` 컴파일 · `100.0%` 스택과 `exec80` `35/80`(`43.8%`, 베이스 대비 Alignment Tax `0.0 pp`, *p* = 1.000)을 동시에 달성했다. 반면 Stage-1 어댑터를 4-bit NF4 가중치에 `merge_and_unload()`한 뒤 Stage-2 RPO를 수행한 `Q3_rpo`(`5.56 GB` VRAM)는 Step 1 재양자화 드리프트(`first_logps_chosen = -286.35` vs. fp16 `M7` `-148.82`)로 `oss50` RLVR이 `-0.2361`(*p* = 9.75 × 10^-10), fp16 `M6` 대비 블라인드 심판 승률이 `24.0%`(`12-38`, *p* = 0.000306)로 하락했다. 8 GB 실무 기준은 **fp16 1.5B 다단계 RPO(`M7 + EGR-2`)** 또는 **4-bit 3B 단일 어댑터 SFT(`Q3_sft`, 4-bit merge 금지)**이다.
5. **클라우드 4티어 `exec80` 단조 분리 및 비용 경제성:** `exec80`에서 클라우드 4티어는 `A1 Free` `87.5%`(`USD 0`) -> `A2 Flash` `90.0%`(`USD 1.74/1k` 패치) -> `U1 Hydrogen` `93.8%`(`USD 4.43/1k`) -> `A3 Neon` `95.0%`(`USD 32.28/1k`)로 단조 분리됐다(`A3` vs. `A1` *p* = 0.0313). `A3 Neon`은 `A2 Flash`보다 패치 비용이 18.6배, 리뷰 비용이 11.1배 비싸지만 `exec80` 차이는 통계적으로 비유의(`+5.00 pp`, *p* = 0.219)하다.

### 문서 및 아카이브 안내

- 영문 논문 원고 PDF: [paper_study/paper/manuscript_en.pdf](paper_study/paper/manuscript_en.pdf)
- 국문 요약본 PDF: [paper_study/paper/executive_summary_ko.pdf](paper_study/paper/executive_summary_ko.pdf)
- 영문/국문 릴리스 노트: [RELEASE_NOTES_v4.0.0.md](RELEASE_NOTES_v4.0.0.md)
- Zenodo 아카이브: `v4.0.1` 풀 아카이브 DOI https://doi.org/10.5281/zenodo.24920975 · Concept DOI https://doi.org/10.5281/zenodo.24717733 · `v3.0.0` DOI https://doi.org/10.5281/zenodo.24889767
- 재현 명령어 및 인용(BibTeX)은 상단 영문 섹션과 동일하다.
