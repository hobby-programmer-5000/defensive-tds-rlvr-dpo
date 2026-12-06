# Defensive TDS v3.0.0: Execution-Verified Self-Play Alignment, Harness Auditing, and Zero-Tax PEFT Routing

> **Language:** [English (Primary)](#english) · [한국어 (Korean)](#한국어-korean)

---

<a id="english"></a>

## English

### Overview

Defensive TDS `v3.0.0` extends the 50-real-OSS defensive code review study on a single 8 GB consumer GPU (NVIDIA RTX 2070 Max-Q, peak VRAM <= 5.29 GB, `USD 0` extra cloud cost for all v3.0 local GPU experiments; cumulative v1.0-v3.0 API spend `USD 7.270987` across 1,100 blind judge matchups and 4 cloud tiers). The benchmark spans 50 unique public GitHub repositories across 8 backend stacks (50 unique 40-char commit SHAs, 6,904 scanned files, 150 real deterministic static findings, 0% synthetic held-out leakage), 46 complete 50-repo evaluations, 31 hardened 90 s UTF-8 `exec16` evaluations, and 850 real-OSS position-debiased blind LLM judge matchups.

### What's New in v3.0.0

- **Hardened UTF-8 / 90 s Execution Harness Audit (`USD 0` Re-Scoring):** Eliminating Windows 30 s Go/Rust/Java cold-compile timeouts and re-scoring all 19 saved v2.0 `exec16` runs left **15/15 local models unchanged** (`M0` 37.5%, `M5` 25.0%, `D0` 43.8%, `D5` 31.2%, `B1` 50.0%) while lifting all four cloud tiers (`A1 Gemma 4 26B Free`: `62.5% -> 87.5%`, `U1 Gemini 4 Hydrogen`: `81.2% -> 87.5%`, `A2 Gemini 3.8 Flash`: `81.2% -> 93.8%`, `A3 Gemini 4 Neon`: `87.5% -> 93.8%`).
- **Complete 6-Tier Cloud Ceiling (`gemini-4-neon`):** Flagship `gemini-4-neon` (`USD 45.49/1k` audits, `23.22 s`) is **11.1× costlier and 2.3× slower** than `gemini-3.8-flash` (`USD 4.10/1k`, `10.25 s`) with no statistically significant gain on 50-OSS RLVR (`0.9911` vs. `0.9898`, *p* = 0.655), native compiler validity (`86.23%` vs. `91.83%`, *p* = 0.231), `exec16` Pass@1 (`15/16`, `93.8%` tie), or independent blind judge scoring (**exact 25-25 tie, 50.0%**, *p* = 1.000; `14.44` vs. `14.46/15`).
- **Compiler-Verified Stage-2 Self-Play RPO Jumps (*p* < 0.03, Three Independent Confirmations):** Reusing stale `M0` negatives (`M4`) gave no significant gain (`+3.40 pp`, *p* = 0.468), whereas fresh SFT self-play RPO lifted native compiler validity across `M5` at 640 tokens (`+11.37 pp`, *p* = 0.0296), `D5` at 1,024 tokens (`+15.98 pp`, *p* = 0.0289), and `M6` at 1,024 tokens (`+7.77 pp`, `80.37% -> 88.13%`, *p* = 0.0284) at `USD 0` extra API cost.
- **3-Seed Local Review Record (`M6`) and DeepSeek 100% Compile (`D6`):** Across seeds `42, 1337, 2026` at 1,024 tokens, `M6_rpo` averages **`0.9683 ± 0.0030` RLVR**, **`85.08 ± 2.79%` native compiler validity**, **`97.3%` stack consistency**, **`8.7%` truncation**, and **`39.33/50` perfect audits**, beating `M5` (`0.9639`) and `M1` (`0.9603`). On DeepSeek 1.3B, `D6_rpo` compiles **`16/16` (`100.0%`)** on `exec16` and recovers half the standalone alignment tax (`31.2% -> 37.5%`).
- **850 Real-OSS Blind LLM Judge Matchups (17 Matchups, `gemini-3.5-flash-lite`):** Position-debiased pairwise evaluation confirms `M5` (640-tok) beats all local baselines (`M3` 92.0%, `M0` 90.0%, `M2` 80.0%, local 7B `B1` 78.0%, `M1` SFT 70.0% at *p* = 0.0066, `M4` 64.0%). In the 5 new v3.0 matchups, `M6_rpo` beats local 7B `B1` **80.0%** (`40W-10L`, *p* = 2.39 × 10^-5) and edges out 1,024-tok `M1` (`60.0%`, *p* = 0.203) and `M5` (`56.0%`, `12.96` vs. `12.58/15`, *p* = 0.480).
- **Alignment Tax Diagnosis, Patch-Only Negative Controls (`P1/P2`, `DP1/DP2`), and Zero-Tax PEFT Routing:** `M6`'s 23:1 completion-token asymmetry (95.8% review vs. 4.2% patch) lowered Qwen `exec16` to `16.7 ± 7.2%` (3-seed mean; seed-42 `12.5%`). Dedicated 32-task patch-only LoRA (`P1/P2`, `DP1/DP2`, 0% overlap with `exec16`) also dropped both families to `3/16` (`18.8%`) from small-*N* (*N* = 32) LoRA overfitting below base weights (`M0` `37.5%`, `D0` `43.8%`). Enabling `M6_rpo` for reviews and calling PEFT `disable_adapter()` (`0 MB` extra VRAM) for standalone patching dominates every monolithic adapter configuration.
- **6-Tier Economics:** Reproducing `M6_rpo` plus PEFT routing costs `USD 1.98` in one-time teacher distillation, breaking even after ~44 audits against `gemini-4-neon` (`USD 45.49/1k`), ~193 against `gemini-4-hydrogen` (`USD 10.26/1k`), and ~483 against `gemini-3.8-flash` (`USD 4.10/1k`) with zero code egress.

### Release Assets & Verification

- `manuscript_en.pdf`: Camera-ready two-column English preprint v3.0.0 (5 300-DPI figures, 14/14 verified DOIs)
- `executive_summary_ko.pdf`: Korean executive summary v3.0.0 (3 300-DPI figures)
- `SHA256SUMS.txt`: SHA-256 checksums for the archival artifacts
- Source archives (`zip`, `tar.gz`): Full polyglot platform (`93/93` pytest passing), 50-repo manifest, hardened `exec16` and 32-task `patch_train_bench`, raw JSONL logs, LaTeX/BibTeX, and analysis scripts (`MIT` license, strictly defensive scope).
- Zenodo `v3.0.0` Archival DOI (includes full 369 MB LoRA bundle): https://doi.org/10.5281/zenodo.24889767 (Concept DOI: https://doi.org/10.5281/zenodo.24717733)

---

<a id="한국어-korean"></a>

## 한국어 (Korean)

### 개요

Defensive TDS `v3.0.0`은 단일 8 GB 소비자 GPU(NVIDIA RTX 2070 Max-Q, 피크 VRAM <= 5.29 GB)에서 수행한 50개 실제 오픈소스 저장소 방어적 코드 리뷰 연구의 확장판이다. v3.0 로컬 GPU 실험은 추가 API 비용 `USD 0`으로 완료했으며, v1.0-v3.0 전체 누적 API 지출은 `USD 7.270987`(블라인드 심판 1,100건 및 4개 클라우드 티어 포함)이다. 8개 백엔드 스택의 고유 공개 GitHub 저장소 50개(고유 40자 커밋 SHA 50개, 6,904개 실파일, 150건 실정적 탐지, 합성 평가 누출 0%), 50-저장소 전체 평가 46건, UTF-8 / 90초 강화 `exec16` 평가 31건, 실저장소 위치 교차 블라인드 LLM 심판 850건(17매치업)을 포함한다.

### v3.0.0 주요 결과

- **실행 하네스 UTF-8 / 90초 강화 및 `USD 0` 재채점:** 기존 Windows 30초 Go/Rust/Java 냉기동 타임아웃 편향을 제거하고 저장된 v2.0 `exec16` 출력 19개를 전수 재채점한 결과, 로컬 모델 15개는 0% 변동(`M0` 37.5%, `M5` 25.0%, `D0` 43.8%, `D5` 31.2%, `B1` 50.0%)이었고 클라우드 4종은 모두 상승했다(`A1 Gemma 4 26B Free` `62.5% -> 87.5%`, `U1 Gemini 4 Hydrogen` `81.2% -> 87.5%`, `A2 Gemini 3.8 Flash` `81.2% -> 93.8%`, `A3 Gemini 4 Neon` `87.5% -> 93.8%`).
- **6-Tier 클라우드 최상위 천장(`gemini-4-neon`) 완결:** 최상위 유료 추론 모델 `gemini-4-neon`(`USD 45.49/1k`, `23.22 s`)은 `gemini-3.8-flash`(`USD 4.10/1k`, `10.25 s`)보다 11.1배 비싸고 2.3배 느리지만, 50-OSS RLVR(`0.9911` vs. `0.9898`, *p* = 0.655), 네이티브 컴파일 유효율(`86.23%` vs. `91.83%`, *p* = 0.231), `exec16` Pass@1(`15/16`, `93.8%` 동률), 독립 블라인드 심판(**정확히 25승 25패 50.0% 무승부**, *p* = 1.000; `14.44` vs. `14.46/15`)에서 통계적 우위가 없었다.
- **실컴파일러 기반 Stage-2 Self-Play RPO 도약 (*p* < 0.03, 3회 독립 확인):** 구형 `M0` 오답을 재사용한 `M4`는 유의한 개선이 없었으나(`+3.40 pp`, *p* = 0.468), 최신 SFT Self-Play RPO는 `M5` 640토큰(`+11.37 pp`, *p* = 0.0296), `D5` 1,024토큰(`+15.98 pp`, *p* = 0.0289), `M6` 1,024토큰(`+7.77 pp`, `80.37% -> 88.13%`, *p* = 0.0284)에서 모두 추가 API 비용 `USD 0`으로 네이티브 컴파일 유효율을 유의하게 끌어올렸다.
- **3-시드 복제(`42, 1337, 2026`) 로컬 리뷰 신기록(`M6`) 및 DeepSeek 100% 컴파일(`D6`):** 1,024토큰에서 `M6_rpo` 3-시드 평균은 **`0.9683 ± 0.0030` RLVR**, **`85.08 ± 2.79%` 컴파일 유효율**, **`97.3%` 스택 일관성**, **`8.7%` 절단**, **`39.33/50` 만점**으로 `M5`(`0.9639`)와 `M1`(`0.9603`)을 일관되게 상회했다. DeepSeek 1.3B의 `D6_rpo`는 `exec16` **`16/16`(`100.0%`) 컴파일**과 정렬 세금 절반 회복(`31.2% -> 37.5%`)을 기록했다.
- **850 실저장소 독립 블라인드 LLM 심판 (17매치업, `gemini-3.5-flash-lite`):** 위치 교차 평가에서 `M5`(640토큰)는 모든 로컬 기준선을 제쳤다(`M3` 92.0%, `M0` 90.0%, `M2` 80.0%, 로컬 7B `B1` 78.0%, `M1` SFT 70.0% *p* = 0.0066, `M4` 64.0%). v3.0 신규 5매치업에서도 `M6_rpo`가 로컬 7B `B1`에 **80.0%**(`40W-10L`, *p* = 2.39 × 10^-5), 1,024토큰 `M1`(`60.0%`, *p* = 0.203)·`M5`(`56.0%`, `12.96` vs. `12.58/15`, *p* = 0.480)에 앞섰다.
- **Alignment Tax 원인 규명, 패치 전용 음성 대조군(`P1/P2`, `DP1/DP2`), Zero-Tax PEFT 라우팅:** `M6`의 23:1 토큰 비대칭(리뷰 95.8% vs. 패치 4.2%)으로 Qwen `exec16` 3-시드 평균은 `16.7 ± 7.2%`(시드 42 `12.5%`)로 낮아졌다. 리뷰를 제거한 32개 패치 전용 LoRA(`P1/P2`, `DP1/DP2`, `exec16` 중복 0%) 역시 소표본(*N* = 32) 과적합으로 양 모델 모두 `3/16`(`18.8%`)에 그쳐 순정 베이스(`M0` `37.5%`, `D0` `43.8%`)를 밑돌았다. 단일 8 GB GPU에서 리뷰는 `M6_rpo` ON, 단독 패치는 PEFT `disable_adapter()` OFF(추가 VRAM `0 MB`)로 라우팅하는 구성이 모든 단일 가중치 설정을 상회한다.
- **6-Tier 비용 경제성:** `M6_rpo` + PEFT 라우팅 재현 비용(`USD 1.98` 1회성 Teacher 증류)은 코드 외부 유출 없이 `gemini-4-neon`(`USD 45.49/1k`) 대비 ~44건, `gemini-4-hydrogen`(`USD 10.26/1k`) 대비 ~193건, `gemini-3.8-flash`(`USD 4.10/1k`) 대비 ~483건 감사 시 손익분기점에 도달한다.

### 포함 파일 및 검증

- `manuscript_en.pdf`: 영문 2단 논문 프리프린트 v3.0.0 (300 DPI 그림 5종, 14/14 검증 DOI)
- `executive_summary_ko.pdf`: 국문 핵심 요약본 v3.0.0 (300 DPI 그림 3종)
- `SHA256SUMS.txt`: 아카이브 무결성 SHA-256 체크섬
- 소스 아카이브(`zip`, `tar.gz`): 11-스택 방어 플랫폼(`pytest` `93/93` 통과), 50-저장소 매니페스트, 강화 `exec16` 및 32-과제 `patch_train_bench`, 원시 JSONL 로그, LaTeX/BibTeX 및 분석 스크립트 포함 (`MIT` 라이선스, 공격 페이로드 0건).
- Zenodo `v3.0.0` 아카이브 DOI (전체 369 MB LoRA 번들 포함): https://doi.org/10.5281/zenodo.24889767 (Concept DOI: https://doi.org/10.5281/zenodo.24717733)
