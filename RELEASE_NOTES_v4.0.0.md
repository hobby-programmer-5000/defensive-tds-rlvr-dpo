# Defensive TDS v4.0.0: Token-Normalized Self-Play RPO, Execution-Guided Self-Repair, and 8 GB Scaling Across 50 Real Repos and 80 Live Patch Suites

> **Language:** [English (Primary)](#english) · [한국어 (Korean)](#한국어-korean)

---

<a id="english"></a>

## English

### Overview

Defensive TDS `v4.0.0` extends the single-GPU (NVIDIA RTX 2070 Max-Q, 8 GB VRAM, peak <= 5.56 GB) defensive code review study across **50 unique real public GitHub repositories** (8 backend stacks, 50 unique 40-char commit SHAs, 6,904 scanned files, 150 real deterministic static findings, 0% synthetic held-out leakage), a **5×-expanded 80-task live runnable security-patch benchmark (`exec80`)** evaluated across 19 local and cloud models, **9 local Execution-Guided 2-Turn Compiler Self-Repair (`EGR-2`)** runs, and **1,150 real-OSS position-debiased blind LLM judge matchups** (`1,400` cumulative). Cumulative v1.0-v4.0 cloud API spend is `USD 10.646730` (`v4.0.0` incremental spend `USD 3.375743`).

### What's New in v4.0.0

- **5×-Expanded Live Security-Patch Suite (`exec80`, 8 Stacks × 10 Tasks = 80 Tasks):** Expands our hardened 90 s UTF-8 runnable patch suite from 16 to 80 tasks (`30 pytest`, `20 node --test`, `10 javac + java`, `10 go test`, `10 rustc --test`), shrinking 95% Wilson CIs from ±24 pp to ±10.9 pp with programmatic `0/0/0` overlap against `patch_train_bench.py` (32 tasks) and verified live invariants (`0/80` vulnerable, `80/80` reference).
- **Token-Normalized KL-Anchored Self-Play RPO (`M7` 3-Seed + `D7`, Alignment Tax Eliminated):** Initialized from the exact same Stage-1 adapters (`M6_sft*`) and self-play preference pairs (`ds_v3_dual_*`), replacing unnormalized `sigmoid` (`beta = 0.1`, `M6`) with TRL 1.19 per-token length-normalized `sigmoid_norm` (`beta = 2.0`, `lambda_sft = 0.2`, `M7`) removes the 23:1 review-to-patch completion-token gradient asymmetry. Across 3 seeds (`42, 1337, 2026`), `M7` sets new local 1.5B review records (`0.9688 ± 0.0042` RLVR, peak seed-1337 `0.9722`; `85.37 ± 3.02%` native compiler validity; `98.7%` stack consistency, seed-42 `100.0%`; `8.66 s` latency, faster than `gemini-3.8-flash` `10.25 s`) while lifting `exec80` Pass@1 from `M6`'s `20/80` (`25.0%`) to `35.8 ± 7.1%` (seed-42 `27/80`, `+8.75 pp`, exact McNemar *p* = 0.0391; seed-2026 `35/80 = 43.8%`, `+18.75 pp`, *p* = 0.000275; vs. base `M0` `28/80 = 35.0%`, *p* = 1.000). On DeepSeek 1.3B, `D7` lifts `oss50` compiler validity (`+4.10 pp` to `64.93%`) and stack consistency (`+10.0 pp` to `30.0%`) with `exec80` at `22/80` (`27.5%`, *p* = 0.250 vs. `D6` `25/80`).
- **Execution-Guided 2-Turn Compiler Self-Repair (`EGR-2`, 0 MB Extra VRAM, `USD 0` API):** Feeding scrubbed native compiler and test diagnostics (`<WORKDIR>/`) on Turn-1 failures back to the same frozen model improves **9/9 evaluated local models monotonically** (mean `+4.31 pp`, 0 regressions, exact two-sided sign test *p* = 0.00391, 31 tasks repaired: `27` from test assertion diagnostics = `87.1%`, `4` from compile errors = `12.9%`). `M7 + EGR-2` reaches `31/80` (`38.8%`, `+13.75 pp` over `M6`, *p* = 0.00342), beating both `M0` (`35.0%`) and `M0 + EGR-2` (`37.5%`) in one 1.5B adapter; `D0` reaches `40.0%`, `Q3` 3B reaches `50.0%`, and `B1` 7B reaches `52.5%`.
- **8 GB 3B 4-Bit QLoRA (`Q3`) and 4-Bit NF4 Merge-Drift Discovery:** Single-adapter 4-bit `Q3_sft` (`Qwen2.5-Coder-3B-Instruct`, peak `4.25 GB` VRAM) hits `0.9693` RLVR (`+0.2316`, *p* = 6.23 × 10^-10), `86.42%` compile validity, `100.0%` stack consistency, and `35/80` (`43.8%`) `exec80` Pass@1 with **0.0 pp alignment tax** (*p* = 1.000). Merging Stage-1 LoRA into 4-bit NF4 weights via `merge_and_unload()` before Stage-2 RPO (`Q3_rpo`, `5.56 GB` VRAM) triggers severe re-quantization drift (`first_logps_chosen = -286.35` vs. fp16 `M7` `-148.82`), collapsing `oss50` RLVR by `-0.2361` (*p* = 9.75 × 10^-10) and compile validity by `-21.81 pp` (*p* = 6.15 × 10^-5), even as `exec80` reaches `36 -> 40/80` (`50.0%`).
- **1,150 Real-OSS Blind LLM Judge Matchups (23 Pairs, `gemini-3.5-flash-lite`):** Adding 6 v4.0 matchups confirms `M7` sets a new local 1.5B-vs-7B record at **84.0%** (`42W-8L`, *p* = 1.16 × 10^-6, `13.34` vs. `10.16/15`), edges `M6` (`54.0%`, *p* = 0.672), and `D7` edges `D6` (`56.0%`, *p* = 0.480), whereas 4-bit-merged `Q3_rpo` loses `24.0%` (`12-38`, *p* = 0.000306) against fp16 `M6`.
- **Monotonic 4-Tier Cloud `exec80` Ladder and Cost Audit:** `A1 Gemma 4 26B Free` `70/80` (`87.5%`, `USD 0`) -> `A2 Gemini 3.8 Flash` `72/80` (`90.0%`, `100.0%` compile, `USD 1.74/1k` patches) -> `U1 Gemini 4 Hydrogen` `75/80` (`93.8%`, `USD 4.43/1k`) -> `A3 Gemini 4 Neon` `76/80` (`95.0%`, `USD 32.28/1k`). `A3` beats `A1` by `+7.50 pp` (*p* = 0.0313) but costs **18.6× more per patch** and **11.1× more per review** than `A2` for a non-significant `+5.00 pp` gain (*p* = 0.219).

### Release Assets & Verification

- `manuscript_en.pdf`: Camera-ready two-column English preprint v4.0.0 (8 pages, 5 300-DPI figures, 14/14 verified DOIs)
- `executive_summary_ko.pdf`: Korean executive summary v4.0.0 (3 pages, 3 300-DPI figures)
- `SHA256SUMS.txt`: UTF-8 (no BOM) SHA-256 checksums for all archival artifacts
- Source archives (`zip`, `tar.gz`): Full polyglot platform (`96/96` pytest passing), 50-repo manifest, `exec80` (80 tasks) and `patch_train_bench` (32 disjoint tasks), raw JSONL logs, LaTeX/BibTeX, 300-DPI figures, and exact API cost ledger (`MIT` license, strictly defensive scope).
- Zenodo `v4.0.1` Complete Archival DOI (includes both PDFs, 18 clean LoRA adapters across 2 split ZIPs, artifact ZIP, and SHA256SUMS): https://doi.org/10.5281/zenodo.24920975 (Concept DOI: https://doi.org/10.5281/zenodo.24717733)

---

<a id="한국어-korean"></a>

## 한국어 (Korean)

### 개요

Defensive TDS `v4.0.0`은 단일 8 GB 소비자 GPU(NVIDIA RTX 2070 Max-Q, 피크 VRAM <= 5.56 GB)에서 수행한 50개 실제 공개 GitHub 저장소(8개 백엔드 스택, 고유 40자 커밋 SHA 50개, 6,904개 실파일, 150건 실정적 탐지, 합성 누출 0%) 방어적 코드 리뷰 연구를 **5배 확장된 80개 실실행 보안 패치 벤치마크(`exec80`, 19모델 전수 평가)**, **9개 로컬 모델 실행 유도 2-Turn 컴파일러 자가수리(`EGR-2`)**, **1,150 실저장소 위치 교차 블라인드 LLM 심판(누적 1,400건)**으로 확장한 버전이다. v1.0-v4.0 누적 클라우드 API 지출은 `USD 10.646730`(v4.0 순지출 `USD 3.375743`)이다.

### v4.0.0 주요 결과

- **5배 확장 실실행 보안 패치 벤치마크 (`exec80`, 8스택 × 10과제 = 80과제):** 기존 16과제(`exec16`)를 80과제로 확장(`pytest` 30, `node --test` 20, `javac + java` 10, `go test` 10, `rustc --test` 10)해 95% Wilson 신뢰구간을 ±24 pp에서 ±10.9 pp로 좁혔다. `patch_train_bench.py`(32과제)와 `0/0/0` 중복, 취약 코드 `0/80` · 참조 패치 `80/80` 불변식을 확인했다.
- **토큰 정규화 KL-고정 Self-Play RPO (`M7` 3-시드 + `D7`, Alignment Tax 해소):** `M6`(`sigmoid`, `beta = 0.1`)와 동일한 Stage-1 가중치·Self-Play 쌍 위에서 목적함수만 완료 토큰 길이 정규화(`sigmoid_norm`, `beta = 2.0`, `lambda_sft = 0.2`)로 교체했다. `M7`은 3-시드(`42, 1337, 2026`) 평균 `oss50` RLVR `0.9688 ± 0.0042`(시드 1337 `0.9722`), 컴파일 `85.37 ± 3.02%`, 스택 일관성 `98.7%`(시드 42 `100.0%`), 지연 `8.66 s`(`gemini-3.8-flash` `10.25 s`보다 빠름)로 1.5B 로컬 리뷰 신기록을 세우면서, `exec80` Pass@1을 `M6`(`20/80 = 25.0%`) 대비 시드 42 `27/80`(`+8.75 pp`, McNemar *p* = 0.0391), 시드 2026 `35/80 = 43.8%`(`+18.75 pp`, *p* = 0.000275), 3-시드 평균 `35.8 ± 7.1%`로 회복해 순정 베이스 `M0`(`28/80 = 35.0%`, *p* = 1.000) 대비 Alignment Tax를 단일 어댑터 내부에서 제거했다.
- **실행 유도 2-Turn 컴파일러 자가수리 (`EGR-2`, 추가 VRAM `0 MB`, `USD 0`):** Turn-1 실패 과제에 5개 네이티브 컴파일러·테스트 진단 로그(`<WORKDIR>/` 마스킹)를 동일 모델에 재주입한 결과, **평가한 9/9 전 로컬 모델이 단조 상승**했다(평균 `+4.31 pp`, 퇴행 0건, 양측 부호검정 *p* = 0.00391, 총 31건 수리: 테스트 진단 27건 87.1% / 컴파일 오류 4건 12.9%). `M7 + EGR-2`는 `31/80`(`38.8%`, `M6` 대비 `+13.75 pp`, *p* = 0.00342)으로 `M0`(`35.0%`)와 `M0 + EGR-2`(`37.5%`)를 모두 상회했고, `D0` `40.0%`, `Q3` 3B `50.0%`, `B1` 7B `52.5%`를 기록했다.
- **8 GB 3B 4-bit QLoRA (`Q3`) 및 4-bit NF4 병합 드리프트 규명:** 단일 어댑터 `Q3_sft`(`Qwen2.5-Coder-3B-Instruct`, `4.25 GB` VRAM)는 `oss50` `0.9693` RLVR · `86.42%` 컴파일 · `100.0%` 스택과 `exec80` `35/80`(`43.8%`, Alignment Tax `0.0 pp`, *p* = 1.000)을 기록했다. 반면 Stage-1 어댑터를 4-bit NF4 가중치에 `merge_and_unload()`한 뒤 Stage-2 RPO를 적용한 `Q3_rpo`(`5.56 GB` VRAM)는 Step 1 재양자화 드리프트(`first_logps_chosen = -286.35` vs. fp16 `M7` `-148.82`)로 `oss50` RLVR이 `-0.2361`(*p* = 9.75 × 10^-10), 컴파일이 `-21.81 pp`(*p* = 6.15 × 10^-5) 하락했다.
- **1,150 실저장소 독립 블라인드 LLM 심판 (23매치업, `gemini-3.5-flash-lite`):** v4.0 신규 6매치업에서 `M7`이 로컬 7B `B1`을 **84.0%**(`42승 8패`, *p* = 1.16 × 10^-6, `13.34` vs. `10.16/15`)로 제쳐 역대 최고 승률을 기록했고, `M7` vs. `M6`(`54.0%`, *p* = 0.672), `D7` vs. `D6`(`56.0%`, *p* = 0.480)에서 근소 우위를 보였으며, 4-bit 병합 `Q3_rpo`는 fp16 `M6`에 `24.0%`(`12-38`, *p* = 0.000306)로 밀렸다.
- **클라우드 4티어 `exec80` 단조 분리 및 비용 감사:** `A1 Free` `70/80`(`87.5%`, `USD 0`) -> `A2 Flash` `72/80`(`90.0%`, `100.0%` 컴파일, `USD 1.74/1k` 패치) -> `U1 Hydrogen` `75/80`(`93.8%`, `USD 4.43/1k`) -> `A3 Neon` `76/80`(`95.0%`, `USD 32.28/1k`) 순으로 단조 분리됐다(`A3` vs. `A1` *p* = 0.0313). `A3 Neon`은 `A2 Flash`보다 패치 18.6배·리뷰 11.1배 비싸지만 `exec80` 격차(`+5.00 pp`, *p* = 0.219)는 통계적으로 유의하지 않았다.

### 포함 파일 및 검증

- `manuscript_en.pdf`: 영문 2단 논문 프리프린트 v4.0.0 (8쪽, 300 DPI 그림 5종, 14/14 검증 DOI)
- `executive_summary_ko.pdf`: 국문 핵심 요약본 v4.0.0 (3쪽, 300 DPI 그림 3종)
- `SHA256SUMS.txt`: UTF-8(BOM 없음) 아카이브 무결성 SHA-256 체크섬
- 소스 아카이브(`zip`, `tar.gz`): 11-스택 방어 플랫폼(`pytest` `96/96` 통과), 50-저장소 매니페스트, `exec80`(80과제) 및 `patch_train_bench`(32과제), 원시 JSONL 로그, LaTeX/BibTeX, 300 DPI 그림 및 API 비용 원장 (`MIT` 라이선스, 공격 페이로드 0건).
- Zenodo `v4.0.1` 풀 아카이브 DOI (PDF 2종, 18개 클린 LoRA 2분할 ZIP, 아카이브 ZIP, SHA256SUMS 포함): https://doi.org/10.5281/zenodo.24920975 (Concept DOI: https://doi.org/10.5281/zenodo.24717733)
