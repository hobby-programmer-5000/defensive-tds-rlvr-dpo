# Closing the Edge–Frontier Gap in Defensive Code Review: Execution-Verified Self-Play Preference Alignment Across 50 Real Open-Source Repositories

**Authors:** `hobby-programmer-5000` (`hobbyprogrammer5000@gmail.com`, Independent Researcher) & `Antigravity` (AI Co-Author, Google DeepMind AI Assistant)  
**Artifact & Code:** Defensive TDS Polyglot Security Platform & Reproducibility Bundle (MIT License, v2.0.0)

---

## Abstract

Small open-weight coding models can run locally on developer laptops with zero code egress, making them attractive for privacy-sensitive application security (AppSec) reviews. In practice, unaligned 1.3B–1.5B models fail systematically on multi-stack static audit synthesis. Across 50 strictly real public GitHub repositories spanning eight backend stacks (FastAPI, Django, Flask, Express/NestJS, Next.js, Spring Boot, Go Web, and Rust Web; 50 unique commit SHAs, 6,904 scanned files, 150 real static findings, zero synthetic held-out leakage), unaligned `Qwen2.5-Coder-1.5B-Instruct` (`M0`) omits inline `file:line` citations in 100.0% of audits, misses at least one `HIGH`-severity finding in 16.0%, and compiles only 46.33% of its fenced code blocks under native language toolchains, scoring 0.5835 on composite deterministic Verifiable Reward (RLVR). Base `DeepSeek-Coder-1.3B-Instruct` (`D0`) performs even worse (0.5639 RLVR, 0.0% exact `file:line` grounding, 8.67% code validity).

We investigate whether execution-verified two-stage alignment on a single 8 GB consumer GPU (RTX 2070 Max-Q, peak VRAM $\le$ 5.29 GB, total cumulative study cloud API spend \$4.34 across all baselines and 850 blind judge matchups) can close the gap to multi-tier hosted cloud models (`gemma-4-26b-a4b-it`, `gemini-3.8-flash`, and `gemini-4-hydrogen`). We first show that standard Stage-2 DPO reusing stale base-model negatives (`M4`) suffers an initial 171.8-nat off-policy log-probability gap against $\pi_{\text{SFT}}$, yielding no significant improvement over Stage-1 SFT (`M1`) on real open-source repositories (0.8702 vs. 0.8711 RLVR, $p = 0.891$; compiler validity $+3.40$ pp, $p = 0.468$). Replacing stale negatives with 100% pure $\pi_{\text{SFT}}$ self-play pairs scored by real native compilers (`ast.parse`, Node v24 `stripTypeScriptTypes`, `javac`, `gofmt`, `rustc`) and optimized with iterative DPO+NLL (`M5`, 87 pairs, 14.1 min, \$0 extra API cost) raises 640-token native compiler code validity by $+11.37$ pp over `M1` (54.50% to 65.87%, Wilcoxon $p = 0.0296$) and wins 70.0% of blind position-debiased judge matchups against `M1` (35W–15L, $p = 0.0066$), 64.0% against `M4` (32W–18L), 78.0% against 4.7$\times$ larger local 7B `qwen2.5:7b-instruct` (39W–11L, $p = 9.02 \times 10^{-5}$, 3.7$\times$ faster), and 90.0% against `M0` (45W–5L). Results replicate across three random seeds (`42, 1337, 2026`: 640-token block compile 59.4$\pm$2.1% to 63.7$\pm$0.5%; 1,024-token RLVR 0.9603$\pm$0.0033 to 0.9639$\pm$0.0027, reaching 0.9670 and 39/50 perfect reviews on seed 42, or 97.4% of cloud frontier `gemini-4-hydrogen`'s 0.9931) and transfer to a second architecture family (`DeepSeek-Coder-1.3B`, where `D5` raises 1,024-token native compiler validity by $+15.98$ pp over `D1`, 49.33% to 65.31%, $p = 0.0289$). Finally, a live 16-task runnable security-patch `Execution Pass@1` suite (`pytest`, `node --test`, `javac`, `go test`, `rustc --test`) exposes an honest cross-family alignment tax: review-only SFT drops standalone standard-library patching by $-12.5$ pp identically on both families (Qwen 37.5% to 25.0%; DeepSeek 43.8% to 31.2%) via framework-import over-conditioning, whereas hosted cloud models reach 62.5%–81.2%.

**Keywords:** Defensive Application Security, Execution-Verified RLVR, Self-Play Iterative RPO, Direct Preference Optimization, Small Language Models, On-Premise Code Review.

---

## 1. Introduction

Automated security code review poses a direct operational trade-off between synthesis quality and source-code confidentiality. Cloud frontier models produce accurate, stack-native remediation patches and CI test assertions from static application security testing (SAST) outputs, yet regulated enterprises, defense contractors, and privacy-sensitive teams often prohibit sending proprietary source code or vulnerability manifests to external cloud APIs. Local small coding models (1.3B–7B parameters) satisfy strict zero-egress rules at \$0 marginal API cost, but empirical audits show that off-the-shelf language models struggle with dependable security reasoning (Pearce et al., 2022; Ullah et al., 2024).

When deployed on consumer 8 GB GPUs as grounded SAST-to-patch reviewers across heterogeneous backend stacks (FastAPI, Django, Flask, Express/NestJS, Next.js, Spring Boot, Go Web, and Rust Web), unaligned 1.3B–1.5B models exhibit predictable failure modes. Rather than generating concise `file:line` assessments, valid code patches, and stack-native CI tests, base `Qwen2.5-Coder-1.5B-Instruct` (Hui et al., 2024) and `DeepSeek-Coder-1.3B-Instruct` (Guo et al., 2024) omit inline line citations, miss `HIGH`-severity findings, emit broken syntax or unclosed code fences, and exhaust edge token budgets before completing test suites.

Preference alignment methods—Direct Preference Optimization (DPO) (Rafailov et al., 2023), Reinforcement Learning from AI Feedback (RLAIF) (Bai et al., 2022; Lee et al., 2023), Reinforcement Learning with Verifiable Rewards (RLVR) (Lambert et al., 2024), and Iterative Reasoning Preference Optimization (RPO / DPO+NLL) (Pang et al., 2024)—offer lightweight post-training on consumer hardware. Yet four critical gaps remain in prior small-model security studies:

1. **Execution Verification vs. String Heuristics:** Heuristic rubrics alone cannot verify whether generated patches and CI tests actually compile under native compilers or pass executable security assertions.
2. **Real Open-Source Held-Out Generalization:** Synthetic benchmarks risk template leakage and overestimate transfer to messy public repositories with real multi-file dependency, secret, and infrastructure findings.
3. **Stale-Negative Collapse in Stage-2 DPO:** Initializing Stage-2 DPO from $\pi_{\text{SFT}}$ while reusing stale base-model (`M0`) rejected outputs places negatives far off-policy relative to $\pi_{\text{SFT}}$, causing early saturation and vanishing Stage-2 gains.
4. **Cross-Seed, Cross-Family, and Multi-Tier Cloud Calibration:** Single-seed, single-backbone studies leave open whether alignment recipes generalize across random initializations, distinct model architectures, and realistic hosted cloud tiers.

We address five research questions through a strictly defensive empirical study executed on a single 8 GB laptop GPU (NVIDIA RTX 2070 Max-Q, peak VRAM $\le$ 5.29 GB) paired with multi-tier hosted Gemini API comparisons under a hard \$5.00 cumulative API cap (actual measured total spend across all v1.0 and v2.0 stages: \$4.34):

- **RQ1 (Real-OSS Failure Taxonomy):** Which structural, grounding, and real-compiler failures dominate unaligned 1.3B, 1.5B, and 7B local coding models across 50 public GitHub repositories spanning eight backend stacks?
- **RQ2 (Stale vs. Self-Play Execution-Verified Stage-2 DPO):** Why does naive Stage-2 DPO with stale base negatives (`M4`) plateau against Stage-1 SFT (`M1`), and can 100% pure $\pi_{\text{SFT}}$ self-play pairs scored by real 5-language compilers and optimized with DPO+NLL (`M5`) overcome this plateau at \$0 extra cloud data cost?
- **RQ3 (Multi-Seed & Cross-Family Generalization):** Do execution-verified self-play gains hold across three training seeds (`42, 1337, 2026`) on `Qwen2.5-Coder-1.5B-Instruct` and transfer to an independent architecture family (`DeepSeek-Coder-1.3B-Instruct`, Llama MHA)?
- **RQ4 (Live Execution Pass@1 & Alignment Tax):** How do local aligned models and hosted cloud tiers (`gemma-4-26b-a4b-it`, `gemini-3.8-flash`, `gemini-4-hydrogen`) perform on live runnable security-patch unit tests across Python, Node.js, Java, Go, and Rust, and does review-only SFT introduce a measurable alignment tax?
- **RQ5 (Verifier Agreement, Latency, and Cost Pareto):** Where do text-only neural LLM judges miss compilation errors caught by native toolchains, and where does on-premise 1.5B alignment break even against multi-tier cloud APIs?

This work makes five concrete contributions:

1. **100% Real Open-Source 50-Repo Benchmark (`heldout_50_real_oss`):** 50 distinct public GitHub repositories across eight web stacks (50 unique 40-char commit SHAs, 6,904 scanned files, 150 real deterministic static findings, 193,916 cumulative stars, zero synthetic held-out leakage) plus a strictly defensive 200-scenario polyglot training split.
2. **Two-Level Native Execution Verification Suite:** Level A audits every fenced code block across all 50 real-OSS reviews via five native compilers/parsers (Python `ast.parse`/`compile`, Node v24 `stripTypeScriptTypes`, `javac`, `gofmt -e`, `rustc --edition 2021`). Level B executes 16 live runnable security-patch tasks (8 stacks $\times$ 2) via `pytest`, `node --test`, `javac`+`java`, `go test`, and `rustc --test` (verified invariant: vulnerable starter 0/16 pass, reference patch 16/16 pass).
3. **Pure $\pi_{\text{SFT}}$ Self-Play Execution-Verified RPO (`M5` / `D5`):** Diagnoses the 171.8-nat stale-negative gap in `M4` and replaces stale `M0` rejections with 100% $\pi_{\text{SFT}}$ self-play compiler-verified pairs (step-1 gap 8.8 nats on Qwen, 5.6 nats on DeepSeek), delivering statistically significant native-compiler gains on both Qwen2.5-1.5B ($+11.37$ pp, $p = 0.0296$) and DeepSeek-1.3B ($+15.98$ pp, $p = 0.0289$) plus 70.0% blind judge preference over SFT ($p = 0.0066$).
4. **Multi-Seed, Cross-Family, and Multi-Tier Cloud Evaluation:** 29 full 50-repo evaluations, 18 live 16-task execution evaluations, 600 v2.0 blind judge matchups, 3-seed variance bounds, and direct Pareto benchmarking against local 7B (`qwen2.5:7b-instruct`) and three Google hosted API tiers (`gemma-4-26b-a4b-it`, `gemini-3.8-flash`, `gemini-4-hydrogen`).
5. **Reproducible Alignment-Tax Discovery:** Documents an identical $-12.5$ pp standalone standard-library `Execution Pass@1` drop after review-only SFT across both model families caused by framework-import over-conditioning, pointing directly to mixed-task post-training as a remedy.

---

## 2. Background and Related Work

### 2.1 LLMs for Application Security and Grounded Code Review

Empirical security audits demonstrate that ungrounded code-generation models frequently emit insecure patterns and unreliable vulnerability explanations. Pearce et al. (2022) audited GitHub Copilot across CWE scenarios and found that roughly 40% of generated programs contained security weaknesses. Ullah et al. (2024) evaluated frontier and open LLMs on vulnerability identification and reasoning, documenting high non-determinism, unfaithful justifications, and sensitivity to minor code perturbations. Our architecture separates detection from synthesis: deterministic polyglot static analyzers extract exact vulnerability coordinates (`rule_id`, `severity`, `file`, `line`, `message`) with zero stochasticity, while the compact language model serves strictly as a grounded remediation and defensive CI-test synthesizer.

### 2.2 On-Policy Preference Optimization, Iterative RPO, and Verifiable Rewards

Direct Preference Optimization (Rafailov et al., 2023) optimizes a Bradley–Terry preference objective over pairs $(x, y_w, y_l)$ relative to a reference policy $\pi_{\text{ref}}$, typically initialized from Stage-1 SFT ($\pi_{\text{SFT}}$). Constitutional AI (Bai et al., 2022) and RLAIF (Lee et al., 2023) replaced human preference annotations with rubric-guided AI critics, while Tülu 3 (Lambert et al., 2024) established Reinforcement Learning with Verifiable Rewards (RLVR) using deterministic programmatic verifiers to prevent reward hacking.

Three theoretical findings directly explain our Stage-2 alignment design. First, Tajwar et al. (2024) demonstrated that preference tuning relies critically on suboptimal **on-policy** negatives drawn from the current policy rather than off-policy pairs far from its support. Second, Pang et al. (2024) showed in Iterative Reasoning Preference Optimization (IRPO) that pairing self-generated winning and losing reasoning trajectories with a composite **DPO + negative log-likelihood (NLL)** loss prevents chosen-likelihood displacement during preference updates. Third, Park et al. (2024) showed that length asymmetry between chosen and rejected completions induces verbosity exploitation under standard DPO. Our `M4` vs. `M5` ablation isolates all three mechanisms directly on real open-source code reviews.

### 2.3 LLM-as-a-Judge Biases and Consumer-GPU Adaptation

Zheng et al. (2023) documented systematic position and verbosity biases in LLM-as-a-Judge protocols. Even with alternating A/B position swapping, our evaluation reveals a second blind spot: text-only neural judges miss real syntactic and type defects inside code blocks that native language compilers catch immediately.

On the systems side, LoRA (Hu et al., 2021) and QLoRA (Dettmers et al., 2023) enabled single-GPU adapter tuning for compact coding models including `Qwen2.5-Coder` (Hui et al., 2024) and `DeepSeek-Coder` (Guo et al., 2024). We also verified against official Gemini API release notes (May 27, 2025) that hosted fine-tuning is discontinued on the Gemini Developer API; accordingly, we adopt a clean hybrid methodology using Google's hosted Interactions API for frontier teacher synthesis, blind judging, and large-model baselines while running open-weight LoRA/RPO weight training locally in native `fp16` inside 5.29 GB VRAM.

---

## 3. Defensive Threat Model and Benchmark Construction

Every analyzer, prompt, and test harness in this study enforces a strictly defensive security boundary. Neither the static engine nor any model prompt generates exploit payloads, weaponized proofs of concept, or offensive intrusion instructions. Outputs are restricted to (1) grounded risk summaries citing exact `file:line` and `rule_id` evidence, (2) concrete defensive code patches (parameterized queries, ownership guards, explicit CORS allowlists, `PBKDF2`/`Argon2` hashing, non-root containers), and (3) stack-native defensive CI test assertions verifying security invariants (such as HTTP 401/403 enforcement).

### 3.1 Training Split and 50/50 Real Open-Source Held-Out Split

- **Training Split ($N = 200$):** 25 balanced scenarios per stack across eight web stacks (`fastapi`, `django`, `flask`, `express_nestjs`, `nextjs`, `spring_boot`, `go_web`, `rust_web`) generated deterministically across 10 disjoint training business domains. Every single Stage-1 SFT run (`M1` across 3 seeds, `D1`) uses the exact same 200 `gemini-4-hydrogen` teacher completions (`ds_sft_200.jsonl`, mean length 745.4 Qwen tokens).
- **100% Real Open-Source Held-Out Split (`heldout_50_real_oss`, $N = 50$):** To eliminate synthetic held-out leakage completely, we harvested and live-audited 50 distinct public, non-archived GitHub repositories via shallow `git clone --depth 1` across all eight stacks: `fastapi` (7), `django` (6), `flask` (6), `express_nestjs` (7), `nextjs` (6), `spring_boot` (6), `go_web` (6), and `rust_web` (6). We deduplicated GitHub org-redirect forks so all 50 entries have **50 unique `owner/repo` slugs and 50 unique 40-character commit SHAs** (e.g., `nestjs/nest` 77.2k stars, `encode/django-rest-framework` 30.3k stars, `fastapi/full-stack-fastapi-template` 30.0k stars, `amplication/amplication` 16.0k stars, `spring-projects/spring-petclinic` 8.0k stars, `lujakob/nestjs-realworld-example-app` 3.5k stars, `gothinkster/django-realworld-example-app` 2.8k stars, `fastapi-practices/fastapi-best-architecture` 2.6k stars, `notiz-dev/nestjs-prisma-starter` 2.5k stars, `thnkrn/go-gin-clean-arch`, `sheroz/axum-rest-api-sample`, `joisandresky/rust-ddd-oauth-casbin`). Across all 50 repositories, our polyglot static, secret, dependency, and IaC auditors scanned **6,904 real source files** and extracted **150 deduplicated real findings** (**85 `HIGH`**, present in 49/50 repos; cumulative 193,916 GitHub stars, median 177–220 stars). All temporary clones were deleted immediately after read-only audit extraction.

---

## 4. Methodology

### 4.1 Deterministic RLVR and Two-Level Native Execution Verification

We evaluate every model along three complementary verification axes:

1. **Deterministic 6-Metric RLVR ($R_{\text{RLVR}}(y, x) \in [0, 1]$):** Scores review grounding and completeness at \$0 cost:

$$R_{\text{RLVR}}(y, x) = \operatorname{clip}_{[0,1]}\!\Big(0.40\,H + 0.25\,F + 0.15\,L + 0.10\,S + 0.10\,C - P_{\text{pen}}\Big)$$

where $H$ (`high_fact_recall`) measures recall of `HIGH`-severity findings, $F$ (`fact_recall`) covers all findings, $L$ (`location_grounding`) checks exact `file:line` citations, $S$ (`stack_test_consistency`) verifies stack-native CI test frameworks without cross-stack contamination, $C$ (`structural_completeness`) checks all three Markdown sections without truncation or unclosed code fences, and $P_{\text{pen}} \in [0, 0.25]$ penalizes invented `TDS-*` rule IDs ($0.12$ each), cross-stack framework hallucinations ($0.10$), generic filler ($0.04$), and template bullet spam ($0.02$).

2. **Level-A Native 5-Language Compiler/Parser Verification (`exec_verifier.py`):** Extracts every fenced code block from every 50-repo review and routes it to the real installed language toolchain: Python `ast.parse` + `compile()` (`fastapi`, `django`, `flask`), Node.js v24 native `module.stripTypeScriptTypes()` + JS parser (`express_nestjs`, `nextjs`), `javac` syntax-verified compilation (`spring_boot`), `gofmt -e` (`go_web`), and `rustc --edition 2021 --emit=metadata` (`rust_web`). Any unclosed truncated code fence counts as one failed code block. We report both per-review mean `Code Validity Rate` and aggregate `Block-Level Compile Rate`.

3. **Level-B 16-Task Live Runnable Security Patch `Execution Pass@1` Suite (`executable_patch_bench.py`):** Supplies 16 standalone vulnerable source files (2 per stack $\times$ 8 stacks) paired with deterministic findings and automated defensive security+functional test suites executed live via `pytest` (6 Python tasks), `node --test` (4 JS tasks), `javac`+`java` (2 Java tasks), `go test` (2 Go tasks), and `rustc --test` (2 Rust tasks). Self-verification confirms the strict invariant: **vulnerable starter code passes 0/16 tests (0.0%) and reference defensive patches pass 16/16 tests (100.0%)**.

### 4.2 Diagnosing Stale-Negative Collapse (`M4`) and Pure $\pi_{\text{SFT}}$ Self-Play Execution RPO (`M5` / `D5`)

In standard two-stage `SFT -> DPO` (`M4`), Stage 2 merges Stage-1 SFT (`M1`) as $\pi_{\text{ref}} = \pi_{\text{SFT}}$, yet reuses rejected drafts sampled earlier from the unaligned base model (`M0`). Inspecting step-1 training diagnostics reveals why `M4` stalls: under $\pi_{\text{SFT}}$, `M0`'s stale negatives already carry dramatically lower log-probability than chosen teacher completions (`logps/rejected = -383.8` vs. `logps/chosen = -212.0`, a **171.8-nat off-policy gap**), causing DPO gradients to vanish within one epoch without repairing `M1`'s actual residual errors (syntax failures, unclosed fences, and cross-stack leakage).

To solve this cleanly with **zero new cloud Teacher completions (\$0 extra API cost)**, we sample $K = 3$ stochastic rollouts (`temperature=0.85`, `top_p=0.95`, `max_new_tokens=720`) directly from $\pi_{\text{SFT}}$ (`M1` or `D1`) across `train_200.json` and score every rollout with a composite execution-RLVR objective:

$$R_{\text{exec}}(y, x) = 0.60\,R_{\text{RLVR}}(y, x) + 0.20\,V_{\text{compile}}(y, x) + 0.20\,B_{640}(y)$$

where $V_{\text{compile}}$ is the real 5-language compiler validity rate and $B_{640}(y)$ rewards non-truncated completion inside the edge token budget. We compare two Stage-2 data constructions:

- **Mixed Teacher-Fallback (`M5_iter`, 200 pairs):** Uses `M1`'s best rollout when perfect (57/200, 28.5%) and falls back to the 745-token Teacher on 143/200 pairs (`mean_chosen_tokens = 725.3 > rejected 714.5`).
- **100% Pure $\pi_{\text{SFT}}$ Self-Play Execution-Filtered (`M5_selfplay` on Qwen, 87 pairs; `D5` on DeepSeek, 173 pairs):** Drops all Teacher fallbacks and retains strictly self-generated pairs $(y_w, y_l) \sim \pi_{\text{SFT}}$ where $y_w$ compiles cleanly and outscores $y_l$ by at least $+0.04$ composite reward. On Qwen2.5-1.5B, these 87 pure self-play pairs exhibit **0.0% chosen truncation vs. 93.1% rejected truncation**, **97.76% chosen compiler validity vs. 60.48% rejected** ($+37.28$ pp), **0.9720 vs. 0.8663 RLVR**, and **60.2 fewer chosen tokens** (653.0 vs. 713.2). On DeepSeek-1.3B, 173 pure self-play pairs exhibit **89.14% vs. 29.38% compiler validity** ($+59.76$ pp).

Following Pang et al. (2024), Stage 2 trains a fresh LoRA adapter ($r = 8$, $\alpha = 16$, all seven attention/MLP projections, 2 epochs, `lr=5e-5`, $\beta = 0.1$) from merged $\pi_{\text{ref}} = \pi_{\text{SFT}}$ using `trl 1.19` composite RPO-DPO loss (`loss_type=["sigmoid", "sft"]`, `loss_weights=[1.0, 0.1]`). On Windows Turing `sm_75` hardware (RTX 2070 Max-Q, 8 GB VRAM), native `fp16` weights with activation checkpointing and explicit `torch.float32` master LoRA casting run in **14.1 minutes** (`M5_selfplay`, 22 optimizer steps, peak 5,288 MiB VRAM) and **19.5 minutes** (`D5`, 44 steps, peak 4,887 MiB VRAM) with zero NaNs. Crucially, `M5_selfplay` starts at an **8.76-nat on-policy log-prob gap** (`-249.74` vs. `-258.50`, vs. `M4`'s 171.8-nat stale gap) and finishes with **higher chosen log-probability (`-245.18`) and lower rejected log-probability (`-260.78`)**, eliminating DPO chosen-likelihood displacement.

---

## 5. Experimental Setup

We evaluate **13 primary systems** (plus 3-seed replications for `M1` and `M5` across `seeds = {42, 1337, 2026}`, mixed-fallback ablation `M5_iter`, and 1,024-token budget sensitivity runs; 29 `oss50` evaluations and 18 `exec16` evaluations total):

- **Qwen2.5-Coder-1.5B Family (GQA, 2 KV heads, 1.54B):** `M0` (Base), `M1` (Stage-1 SFT, 3 seeds), `M2` (Off-Policy Synth-DPO), `M3` (1-Stage Base On-Policy DPO), `M4` (Stale `M0`-Negative Stage-2 DPO), `M5_iter` (Mixed Teacher-Fallback Exec-RPO), and **`M5` (`M5_selfplay`, Pure $\pi_{\text{SFT}}$ Self-Play Exec-RPO, 3 seeds)**.
- **DeepSeek-Coder-1.3B Family (Llama MHA, 16 KV heads, 1.35B):** `D0` (Base), `D1` (Stage-1 SFT on exact same `ds_sft_200.jsonl`), and **`D5` (Pure $\pi_{\text{SFT}}$ Self-Play Exec-RPO)**. Because MHA uses 8$\times$ larger KV cache than Qwen's GQA, DeepSeek inference uses `batch_size=4` (peak 4.0 GB VRAM, zero PCIe paging).
- **Cross-Scale Local & Multi-Tier Google Hosted API Baselines:** `B1` (Local 4.7$\times$ larger `qwen2.5:7b-instruct` via Ollama, `\$0`), `A1` (Hosted Free-Tier `gemma-4-26b-a4b-it`, `\$0`), `A2` (Hosted Paid Mid-Tier `gemini-3.8-flash`, `thinking_level="low"`, `\$0.75/\$3.75` per 1M tokens), and `U1` (Hosted Paid Frontier `gemini-4-hydrogen`, `thinking_level="low"`, `\$1.50/\$7.50` per 1M tokens).

All paired statistical tests compute two-sided Wilcoxon signed-rank $p$-values, paired Cohen's $d$, and 10,000-resample paired bootstrap 95% confidence intervals (`seed=2026`) over the 50 real-OSS repositories. Blind LLM-as-a-Judge evaluations use independent `gemini-3.5-flash-lite` (`thinking_level="low"`) with deterministic alternating A/B position swapping across 600 v2.0 matchups (12 head-to-head pairs $\times$ 50 real OSS repos) and exact two-sided binomial $p$-values.

---

## 6. Empirical Results

![50/50 Real Open-Source Benchmark: RLVR and Real 5-Language Compiler Code Validity](../figures_v2/fig1_oss50_ablation_v2.png)
*Figure 1: 50/50 real public GitHub repository benchmark (eight web stacks, zero synthetic leakage) comparing deterministic RLVR and real 5-language native compiler code validity with 95% bootstrap confidence intervals across Qwen 1.5B, DeepSeek 1.3B, local 7B, and three Google hosted cloud API tiers.*

### 6.1 Main 50/50 Real Open-Source Benchmark (RQ1 & RQ2)

Table 1 reports complete metrics across all 50 distinct public GitHub repositories under both the 640-token edge budget and the 1,024-token relaxed budget (cloud APIs run unconstrained at their natural response lengths of 714–968 tokens).

**Table 1: Complete 50/50 Real Open-Source Benchmark Results (N = 50 Unique Public GitHub Repos, 8 Web Stacks)**

| System (Budget) | RLVR [95% CI] | HIGH Rec. | `file:line` | Stack Consist. | Trunc. | Perfect | Native Compiler Validity | Block Compile (Valid/Chk) | Latency | Cost / 1k |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `M0`: Qwen 1.5B Base (640) | 0.5835 [0.532, 0.630] | 90.3% | 5.0% | 28.0% | 90.0% | 0/50 | 46.33% | 52.9% (64/121) | 7.31 s | \$0.00 |
| `M2`: Off-Policy DPO (640) | 0.7031 [0.656, 0.747] | 94.5% | 35.2% | 34.0% | 92.0% | 1/50 | 46.71% | 55.2% (74/134) | 6.32 s | \$0.00 |
| `B1`: Local 7B Ollama (640) | 0.7364 [0.680, 0.788] | 91.0% | 50.2% | 72.0% | 78.0% | 3/50 | 54.50% | 52.5% (95/181) | 33.02 s | \$0.00 |
| `M3`: 1-Stage On-Pol DPO (640) | 0.7899 [0.758, 0.821] | 98.5% | 43.7% | 44.0% | 52.0% | 2/50 | 41.47% | 67.5% (54/80) | 7.04 s | \$0.00 |
| `M1`: Qwen 1.5B SFT (640) | 0.8711 [0.854, 0.887] | 99.5% | 98.3% | 58.0% | 84.0% | 3/50 | 54.50% | 58.7% (74/126) | 6.29 s | \$0.00 |
| `M4`: Stale-Neg DPO (640) | 0.8702 [0.850, 0.890] | 99.5% | 98.3% | 66.0% | 88.0% | 4/50 | 57.90% | 58.8% (77/131) | 6.25 s | \$0.00 |
| `M5_iter`: Mixed-Fallback (640) | 0.8697 [0.842, 0.895] | 98.5% | 98.3% | 70.0% | 82.0% | 7/50 | 58.60% | 62.8% (86/137) | 19.45 s | \$0.00 |
| **`M5`: Self-Play Exec-RPO (640)** | **0.8730 [0.853, 0.892]** | **99.5%** | **97.8%** | **60.0%** | **86.0%** | **6/50** | **65.87%** | **63.2% (86/136)** | **8.84 s** | **\$0.00** |
| `M0`: Qwen 1.5B Base (1,024) | 0.6647 [0.617, 0.707] | 91.8% | 5.5% | 62.0% | 44.0% | 0/50 | 64.83% | 71.3% (122/171) | 9.49 s | \$0.00 |
| `M1`: Qwen 1.5B SFT (1,024) | 0.9629 [0.943, 0.980] | 100.0% | 98.3% | 88.0% | 14.0% | 35/50 | 84.10% | 84.7% (127/150) | 11.23 s | \$0.00 |
| `M4`: Stale-Neg DPO (1,024) | 0.9605 [0.940, 0.979] | 100.0% | 98.3% | 90.0% | 14.0% | 35/50 | 87.73% | 85.1% (126/148) | 9.49 s | \$0.00 |
| **`M5`: Self-Play Exec-RPO (1,024)** | **0.9670 [0.946, 0.985]** | **99.5%** | **97.8%** | **94.0%** | **12.0%** | **39/50** | **84.50%** | **82.5% (132/160)** | **10.18 s** | **\$0.00** |
| `D0`: DeepSeek 1.3B Base (640) | 0.5639 [0.505, 0.616] | 79.8% | 0.0% | 2.0% | 22.0% | 0/50 | 8.67% | 50.0% (5/10) | 32.01 s | \$0.00 |
| `D1`: DeepSeek 1.3B SFT (640) | 0.8203 [0.803, 0.836] | 98.5% | 96.8% | 8.0% | 92.0% | 0/50 | 43.83% | 48.1% (38/79) | 10.14 s | \$0.00 |
| **`D5`: DeepSeek Exec-RPO (640)** | **0.8259 [0.809, 0.840]** | **98.5%** | **98.8%** | **8.0%** | **94.0%** | **0/50** | **48.67%** | **51.8% (44/85)** | **10.19 s** | **\$0.00** |
| `D0`: DeepSeek 1.3B Base (1,024) | 0.5446 [0.485, 0.599] | 77.8% | 0.0% | 2.0% | 6.0% | 0/50 | 6.00% | 57.1% (4/7) | 15.93 s | \$0.00 |
| `D1`: DeepSeek 1.3B SFT (1,024) | 0.8669 [0.844, 0.889] | 99.0% | 96.8% | 34.0% | 68.0% | 4/50 | 49.33% | 53.4% (63/118) | 29.56 s | \$0.00 |
| **`D5`: DeepSeek Exec-RPO (1,024)** | **0.8641 [0.841, 0.884]** | **99.0%** | **98.8%** | **38.0%** | **78.0%** | **4/50** | **65.31%** | **68.3% (97/142)** | **27.52 s** | **\$0.00** |
| `A1`: Gemma 4 26B Free API | 0.9801 [0.965, 0.993] | 98.5% | 96.3% | 94.0% | 0.0% | 41/50 | 91.43% | 93.0% (133/143) | 48.66 s | \$0.00 |
| `A2`: Gemini 3.8 Flash API | 0.9898 [0.976, 1.000] | 98.5% | 100.0% | 100.0% | 0.0% | 47/50 | 91.83% | 90.0% (99/110) | 10.25 s | \$4.10 |
| `U1`: Gemini 4 Hydrogen API | 0.9931 [0.981, 1.000] | 99.0% | 100.0% | 100.0% | 0.0% | 48/50 | 86.40% | 84.4% (119/141) | 9.27 s | \$10.26 |

Three key empirical findings emerge immediately from Table 1 and the paired Wilcoxon tests in Table 2:

1. **Severe Unaligned Failure on Real OSS (RQ1):** Both unaligned small models collapse on grounding (`M0` 5.0% `file:line`, `D0` 0.0% `file:line`) and emit broken or missing code blocks (`M0` 46.33%, `D0` 8.67% code validity). Even 4.7$\times$ larger local 7B (`B1`) reaches only 0.7364 RLVR, 50.2% `file:line`, and 52.5% block compilation at 33.02 s/repo.
2. **Why `M4` Stalls and How Pure Self-Play `M5` Breaks Through (RQ2):** Under 640 tokens, stale-negative `M4` produces no significant gain over `M1` on either RLVR ($\Delta = -0.0009$, $p = 0.891$) or native compiler validity ($\Delta = +3.40$ pp, $p = 0.468$). By contrast, pure $\pi_{\text{SFT}}$ self-play execution RPO (`M5`) delivers a statistically significant **$+11.37$ pp native compiler validity jump over `M1`** (54.50% to 65.87%, 95% CI $[+1.43, +21.27\text{ pp}]$, Wilcoxon $p = 0.0296$, $d = 0.310$), raises all-blocks-valid reviews from 8/50 to 13/50 (+62.5%), doubles perfect 1.000 reviews (3/50 to 6/50), beats `B1` Local 7B by $+0.1366$ RLVR ($p = 1.83 \times 10^{-5}$) and $+11.37$ pp compile validity while running 3.7$\times$ faster, and beats `M0`, `M2`, and `M3` with $p \le 3.1 \times 10^{-5}$.
3. **1,024-Token Frontier Parity:** Because Teacher training reviews average 745.4 tokens, the 640-token cap creates an irreducible ~84% truncation ceiling for all Stage-1/Stage-2 models. Lifting the cap to 1,024 tokens cuts `M5` truncation from 86.0% to 12.0% and raises `M5` to **0.9670 RLVR** (**39/50 perfect 1.000 reviews**, **94.0% stack consistency**, **84.50% native compiler validity**—within 1.9 pp of cloud frontier `gemini-4-hydrogen`'s 86.40% and 97.4% of its 0.9931 RLVR at \$0 marginal inference cost).

**Table 2: Paired Wilcoxon Signed-Rank & 10,000-Resample Bootstrap Tests Across N = 50 Real OSS Repositories**

| Comparison | RLVR $\Delta$ [95% CI] | RLVR $d$ / $p$-value | Native Compiler $\Delta$ [95% CI] | Compiler $d$ / $p$-value |
| :--- | :---: | :---: | :---: | :---: |
| `M5` vs. `M0` (640) | $+0.2895$ $[+0.241, +0.344]$ | $1.545$ / $7.94 \times 10^{-10}$ | $+0.1953$ $[+0.089, +0.303]$ | $0.502$ / $0.00149$ |
| `M5` vs. `M2` (640) | $+0.1699$ $[+0.125, +0.217]$ | $1.005$ / $8.15 \times 10^{-8}$ | $+0.1915$ $[+0.076, +0.306]$ | $0.457$ / $0.00498$ |
| `M5` vs. `B1` 7B (640) | $+0.1366$ $[+0.085, +0.194]$ | $0.699$ / $1.83 \times 10^{-5}$ | $+0.1137$ $[+0.010, +0.220]$ | $0.295$ / $0.0571$ |
| `M5` vs. `M3` (640) | $+0.0830$ $[+0.049, +0.116]$ | $0.686$ / $3.13 \times 10^{-5}$ | $+0.2440$ $[+0.126, +0.363]$ | $0.562$ / $0.00062$ |
| `M4` vs. `M1` (640, Stale) | $-0.0009$ $[-0.020, +0.018]$ | $-0.013$ / $0.891$ (n.s.) | $+0.0340$ $[-0.058, +0.132]$ | $0.100$ / $0.468$ (n.s.) |
| **`M5` vs. `M1` (640, Ours)** | $+0.0019$ $[-0.015, +0.018]$ | $0.031$ / $0.645$ | **$+0.1137$ $[+0.014, +0.213]$** | **$0.310$ / $0.0296$** |
| `M5` vs. `M0` (1,024) | $+0.3024$ $[+0.255, +0.353]$ | $1.700$ / $7.93 \times 10^{-10}$ | $+0.1967$ $[+0.093, +0.305]$ | $0.509$ / $0.00128$ |
| `D5` vs. `D0` (640, 2nd Fam.) | $+0.2620$ $[+0.209, +0.320]$ | $1.305$ / $6.25 \times 10^{-10}$ | $+0.4000$ $[+0.270, +0.527]$ | $0.840$ / $1.37 \times 10^{-5}$ |
| **`D5` vs. `D1` (1,024, 2nd Fam.)** | $-0.0029$ $[-0.030, +0.025]$ | $-0.029$ / $0.665$ | **$+0.1598$ $[+0.021, +0.300]$** | **$0.315$ / $0.0289$** |

### 6.2 Three-Seed Replication and Cross-Family Transfer (RQ3)

Table 3 confirms that pure $\pi_{\text{SFT}}$ self-play execution RPO generalizes robustly across three independent random seeds (`42, 1337, 2026`, varying both Stage-1 and Stage-2 LoRA initialization and minibatch order). On **3 out of 3 seeds**, `M5` beats its own matched Stage-1 `M1` checkpoint in both 640-token and 1,024-token budgets while sharply reducing variance: 640-token RLVR standard deviation drops 6.1$\times$ ($0.0043 \to 0.0007$), block-level compile pass rate rises from 59.36$\pm$2.05% to **63.66$\pm$0.48%** (4.3$\times$ lower variance), 640-token perfect reviews jump 63% (3.67 to 6.00/50), and 1,024-token perfect reviews climb from 35.33 to **38.67/50**.

**Table 3: Three-Seed Replication on Qwen2.5-Coder-1.5B (`seeds 42, 1337, 2026`, mean $\pm$ std across 50 Real OSS Repos)**

| Budget & Stage | RLVR (mean $\pm$ std) | Review Compile Validity | Block Compile Rate | Stack Consist. | Truncation | Perfect / 50 |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| 640-tok: `M1` (SFT, 3 seeds) | 0.8689 $\pm$ 0.0043 | 57.70% $\pm$ 3.99% | 59.36% $\pm$ 2.05% | 60.0% | 85.3% | 3.67 |
| **640-tok: `M5` (Self-Play Exec-RPO, 3 seeds)** | **0.8724 $\pm$ 0.0007** | **63.42% $\pm$ 2.70%** | **63.66% $\pm$ 0.48%** | **65.3%** | **86.0%** | **6.00** |
| 1,024-tok: `M1` (SFT, 3 seeds) | 0.9603 $\pm$ 0.0033 | 84.53% $\pm$ 0.61% | 83.31% $\pm$ 1.21% | 92.0% | 16.0% | 35.33 |
| **1,024-tok: `M5` (Self-Play Exec-RPO, 3 seeds)** | **0.9639 $\pm$ 0.0027** | **84.70% $\pm$ 1.74%** | **83.94% $\pm$ 1.83%** | **94.7%** | **14.0%** | **38.67** |

Cross-family transfer to `DeepSeek-Coder-1.3B-Instruct` (Llama MHA, distinct tokenizer and 2T-token pretraining corpus) reproduces the exact two-stage pattern (Figure 2b): Stage-1 `D1` lifts RLVR from 0.5639 to 0.8203 (640-tok) and 0.5446 to 0.8669 (1,024-tok), while Stage-2 pure self-play `D5` drives a statistically significant **$+15.98$ pp jump in real 5-language compiler validity** at 1,024 tokens (49.33% to 65.31%, $p = 0.0289$; block-level 53.39% to 68.31%, all-valid reviews 15/50 to 20/50) and $+4.84$ pp at 640 tokens (43.83% to 48.67%).

![Live 16-Task Execution Pass@1 and Cross-Seed/Cross-Family Compiler Validity](../figures_v2/fig2_exec_pass1_and_multiseed.png)
*Figure 2: (a) Live Execution Pass@1 and Compile Pass@1 across 16 runnable multi-stack security-patch tasks (`pytest`, `node --test`, `javac`+`java`, `go test`, `rustc --test`); (b) consistent Stage-2 native compiler validity improvements across three Qwen 1.5B seeds and the independent DeepSeek-Coder-1.3B architecture family.*

### 6.3 Live 16-Task Runnable Execution Pass@1 and Alignment Tax (RQ4)

Figure 2a reveals a sharp, honest boundary between **grounded review synthesis** (`oss50`) and **zero-shot standalone standard-library patching** (`exec16`). Hosted cloud models lead strongly on `exec16`: both `gemini-4-hydrogen` (`U1`) and `gemini-3.8-flash` (`A2`) pass **13/16 (81.25%)** live security+functional test suites (87.5% compile), free-tier `gemma-4-26b-a4b-it` (`A1`) compiles **16/16 (100.0%)** and passes **10/16 (62.5%)**, and local 7B `B1` passes **8/16 (50.0%, 93.8% compile)**.

Crucially, both 1.3B–1.5B model families exhibit an **identical $-12.5$ pp standalone alignment tax after review-only SFT**: `M0 Base` passes 6/16 (37.5%, 93.8% compile) vs. `M1 SFT` 4/16 (25.0%, 75.0% compile; 3-seed mean 22.9$\pm$3.6%) and `M5` 4/16 (25.0%, 3-seed 20.8$\pm$3.6%); `D0 Base` passes 7/16 (43.8%, 93.8% compile) vs. `D1 SFT` 5/16 (31.2%, 81.2% compile) and `D5` 5/16 (31.2%). Inspecting every failing compiler log pinpoints the exact mechanism: review-only SFT teaches small models to emit framework-specific imports (`from django.utils.html import escape`, `import org.springframework.security.*`, `import { NextRequest } from 'next/server'`, `use http::StatusCode`) that are idiomatic inside 3-section Markdown repository reviews but fail compilation when dropped into isolated standard-library unit tests. Even `gemini-3.8-flash` (`A2`) failed both Spring Boot tasks (0/2 compile) for the exact same reason. By contrast, 1-stage DPO (`M2`, `M3`, both 37.5% exec / 93.8% compile) stayed closer to the base coding prior and avoided this import tax.

### 6.4 Cross-Stack Generalization, Failure Elimination, and 600 Blind Judge Matchups (RQ1, RQ2, RQ5)

![Per-Stack Generalization Heatmap Across 50 Distinct Public GitHub Repositories](../figures_v2/fig3_stack_heatmap_v2.png)
*Figure 3: Per-stack mean RLVR across all 50 real open-source repositories (8 web stacks). At 1,024 tokens, local 1.5B `M5` hits 1.00 on Flask, Express/NestJS, and Spring Boot, 0.99 on Django, 0.96 on Next.js, 0.95 on Go Web, 0.92 on Rust Web, and 0.91 on FastAPI.*

![Failure-Mode and Real Compiler Error Elimination Across Alignment Stages](../figures_v2/fig4_failure_taxonomy_v2.png)
*Figure 4: Quantitative elimination of `HIGH` omissions, missing `file:line` citations, cross-stack hallucinations, review truncations, and native compiler block failures across `M0`–`M5` (640 and 1,024 tokens).*

Table 4 summarizes all **600 v2.0 independent blind, position-debiased LLM judge matchups** (`gemini-3.5-flash-lite`) across the 50 real-OSS repositories. Replacing stale-negative `M4` with pure self-play `M5` transforms the critical Stage-2 vs. Stage-1 verdict: `M5` defeats `M1` in **70.0% of real-OSS reviews (35W–15L, exact binomial $p = 0.0066$)**, winning in **both** A/B orderings (`swap=False`: 76.0%, `swap=True`: 64.0%; mean rubric 12.14 vs. 11.18/15), and defeats stale-negative `M4` in **64.0% (32W–18L, 12.22 vs. 11.50/15)**. `M5` also decisively defeats `M3` (92.0%), `M0` (90.0%), `M2` (80.0%), and 4.7$\times$ larger local 7B `B1` (78.0%, $p = 9.02 \times 10^{-5}$).

On `DeepSeek-Coder-1.3B`, `D5` crushes `D0 Base` at **98.0% (49W–1L, $p = 9.06 \times 10^{-14}$)** in both 640 and 1,024 tokens. Yet on `D5` vs. `D1` at 1,024 tokens, the text-only judge rates the pair nearly tied (52.0%, 10.80 vs. 10.06/15, $p = 0.888$) even though our real 5-language compilers verified a statistically significant **$+15.98$ pp ($p = 0.0289$)** leap in compiling code blocks—empirical proof that text-only LLM judges overlook syntax/compilation bugs and must be paired with real compiler verification.

**Table 4: Independent Blind Position-Debiased LLM Judge (`gemini-3.5-flash-lite`, 600 Matchups on 50 Real OSS Repos)**

| Head-to-Head Matchup (Primary vs. Opponent) | Win Rate (W–L) | Exact Binom. $p$ | Score (/15) | Swap=False / True | Pos. $\Delta$ |
| :--- | :---: | :---: | :---: | :---: | :---: |
| `M5` (640) vs. `M0` Base 1.5B (640) | **90.0%** (45–5) | $4.21 \times 10^{-9}$ | 13.22 vs. 8.48 | 88.0% / 92.0% | 4.0 pp |
| `M5` (640) vs. `M3` 1-Stage DPO (640) | **92.0%** (46–4) | $4.46 \times 10^{-10}$ | 13.10 vs. 9.42 | 88.0% / 96.0% | 8.0 pp |
| `M5` (640) vs. `M2` Off-Policy DPO (640) | **80.0%** (40–10) | $2.39 \times 10^{-5}$ | 12.66 vs. 9.72 | 76.0% / 84.0% | 8.0 pp |
| `M5` (640) vs. `B1` Local 7B (640) | **78.0%** (39–11) | $9.02 \times 10^{-5}$ | 12.36 vs. 10.08 | 68.0% / 88.0% | 20.0 pp |
| **`M5` (640) vs. `M1` SFT 1.5B (640)** | **70.0%** (35–15) | **$0.0066$** | **12.14 vs. 11.18** | **76.0% / 64.0%** | **12.0 pp** |
| **`M5` (640) vs. `M4` Stale-DPO (640)** | **64.0%** (32–18) | $0.0649$ | **12.22 vs. 11.50** | 52.0% / 76.0% | 24.0 pp |
| `M5` (1,024) vs. `M0` Base (1,024) | **90.0%** (45–5) | $4.21 \times 10^{-9}$ | 13.46 vs. 8.82 | 92.0% / 88.0% | 4.0 pp |
| `M5` (1,024) vs. `M1` SFT (1,024) | 54.0% (27–23) | $0.672$ | 12.82 vs. 12.46 | 60.0% / 48.0% | 12.0 pp |
| `D5` (640) vs. `D0` DeepSeek Base (640) | **98.0%** (49–1) | $9.06 \times 10^{-14}$ | 11.82 vs. 5.86 | 96.0% / 100.0% | 4.0 pp |
| `D5` (1,024) vs. `D0` DeepSeek Base (1,024) | **98.0%** (49–1) | $9.06 \times 10^{-14}$ | 12.78 vs. 6.00 | 96.0% / 100.0% | 4.0 pp |
| `D5` (1,024) vs. `D1` DeepSeek SFT (1,024) | 52.0% (26–24) | $0.888$ | 10.80 vs. 10.06 | 44.0% / 60.0% | 16.0 pp |

### 6.5 Multi-Tier Edge–Cloud Pareto Economics (RQ5)

![Edge-to-Cloud Pareto Frontier: Latency vs. 50 Real-OSS Quality](../figures_v2/fig5_pareto_economics_v2.png)
*Figure 5: Edge-to-cloud latency–quality Pareto frontier on 50 real public GitHub repositories. Local 1.5B `M5` (1,024 tokens, 10.18 s, \$0/1k, zero egress) sits directly adjacent to paid cloud APIs `gemini-3.8-flash` (10.25 s, \$4.10/1k) and `gemini-4-hydrogen` (9.27 s, \$10.26/1k), while running 3.2$\times$ faster than local 7B `B1` and 4.8$\times$ faster than free-tier `gemma-4-26b-a4b-it` (48.66 s).*

Total cumulative cloud API expenditure across the entire v1.0 + v2.0 study—encompassing 200 Teacher completions (\$1.98), 200 training RLAIF audits (\$0.16), multi-tier cloud baselines (`A1` \$0.00, `A2` \$0.43 including a pre-fix retry, `U1` \$1.07 across v1.0+v2.0+`exec16`), and 850 total blind judge evaluations (\$0.70)—was exactly **\$4.336161**. Because Stage-2 self-play sampling and 5-language compiler verification incur **\$0.00** API cost, reproducing `M5` from scratch requires only the one-time **\$1.98** Stage-1 Teacher distillation plus ~28 minutes of local 8 GB GPU compute (`M1` 14.1 min + `M5` 14.1 min), breaking even after **~193 repository audits** against `gemini-4-hydrogen` (\$10.26/1k) or **~483 audits** against `gemini-3.8-flash` (\$4.10/1k) with strictly zero source-code egress.

---

## 7. Threats to Validity and Limitations

- **Standalone Patch Alignment Tax:** Review-only SFT caused a consistent $-12.5$ pp drop on zero-shot standalone `exec16` tasks across both model families due to framework-import conditioning. Combining 3-section review SFT with standalone standard-library patch examples in Stage 1 is a straightforward next step.
- **Static Analyzer Recall Ceiling:** Our pipeline synthesizes grounded remediations strictly from deterministic static findings; vulnerabilities missed by the upstream static ruleset remain outside model scope.
- **Budget Coupling at 640 Tokens:** Because Stage-1 Teacher completions average 745.4 tokens, hard 640-token caps still trigger 82%–86% truncation; teams requiring strict sub-640-token reviews should distill concise ($\le 520$-token) Stage-1 targets alongside Stage-2 self-play RPO.
- **Standalone Compiler Scope in Level A:** Level-A verification checks genuine native language syntax and AST/type structure (`ast.parse`, Node v24 `stripTypeScriptTypes`, `javac`, `gofmt`, `rustc`) rather than compiling arbitrary external project dependencies (e.g., Maven/Cargo lockfiles), which is why Level B (`exec16`) complements Level A with full runtime test execution.

---

## 8. Ethics, Defensive Scope, and Human–AI Co-Authorship Disclosure

All software artifacts, benchmarks, and model outputs remain strictly defensive with zero exploit payloads or offensive code. All 50 public GitHub repositories were cloned shallowly, audited read-only locally for defensive research metrics, and deleted immediately; only repository identifiers, commit SHAs, and high-level static rule summaries appear in the manifest.

In accordance with transparent scholarly attribution, this study and open artifact were **co-authored by a human independent researcher (`hobby-programmer-5000`, First & Corresponding Author)** and an **AI co-author (`Antigravity`, Google DeepMind AI Assistant)**. Following the CRediT taxonomy (`CONTRIBUTORS.md`), `hobby-programmer-5000` led research conceptualization, experimental scope, real-OSS and execution-verification requirements, API budget governance (\$5.00 cap; actual spend \$4.34), quality-gate mandates, and publication sign-off, while `Antigravity` led software implementation, benchmark harvesting, multi-seed and cross-family model training/evaluation, statistical aggregation, figure generation, and manuscript drafting. All empirical numbers, commit SHAs, $p$-values, and USD costs come verbatim from executed logs in the reproducibility bundle.

---

## 9. Conclusion

Across 50 real public GitHub repositories spanning eight backend stacks, unaligned 1.3B–1.5B coding models fail severely on grounded defensive code review (`M0` 0.5835 RLVR, 46.3% native compiler validity; `D0` 0.5639 RLVR, 8.7% compiler validity). Naive Stage-2 DPO reusing stale base negatives (`M4`) stalls behind a 171.8-nat off-policy gap. Replacing stale negatives with 100% pure $\pi_{\text{SFT}}$ self-play rollouts filtered by real 5-language compilers and optimized via DPO+NLL (`M5` / `D5`, 14–19 min on 8 GB VRAM, \$0 extra API cost) produces statistically significant native-compiler validity gains across both `Qwen2.5-Coder-1.5B` ($+11.37$ pp at 640 tokens, $p = 0.0296$; 70.0% blind judge win rate over SFT, $p = 0.0066$) and `DeepSeek-Coder-1.3B` ($+15.98$ pp at 1,024 tokens, $p = 0.0289$), replicates tightly across three random seeds, and reaches 0.9670 RLVR (97.4% of cloud frontier `gemini-4-hydrogen`, 39/50 perfect reviews) at 1,024 tokens with zero source-code egress. Live 16-task execution benchmarking simultaneously reveals a reproducible $-12.5$ pp standalone alignment tax from review-only SFT, establishing a clear empirical baseline for multi-task defensive edge alignment.

---

## References

- Bai, Y., Kadavath, S., Kundu, S., Askell, A., Kernion, J., Jones, A., Chen, A., Goldie, A., Mirhoseini, A., McKinnon, C., et al. (2022). Constitutional AI: Harmlessness from AI Feedback. *arXiv preprint arXiv:2212.08073*. https://doi.org/10.48550/arXiv.2212.08073
- Dettmers, T., Pagnoni, A., Holtzman, A., & Zettlemoyer, L. (2023). QLoRA: Efficient Finetuning of Quantized LLMs. *Advances in Neural Information Processing Systems (NeurIPS)*, 36. https://doi.org/10.48550/arXiv.2305.14314
- Guo, D., Zhu, Q., Yang, D., Xie, Z., Dong, K., Zhang, W., Chen, G., Bi, X., Wu, Y., Li, Y. K., et al. (2024). DeepSeek-Coder: When the Large Language Model Meets Programming -- The Rise of Code Intelligence. *arXiv preprint arXiv:2401.14196*. https://doi.org/10.48550/arXiv.2401.14196
- Hu, E. J., Shen, Y., Wallis, P., Allen-Zhu, Z., Li, Y., Wang, S., Wang, L., & Chen, W. (2021). LoRA: Low-Rank Adaptation of Large Language Models. *arXiv preprint arXiv:2106.09685 (ICLR 2022)*. https://doi.org/10.48550/arXiv.2106.09685
- Hui, B., Yang, J., Cui, Z., Yang, J., Liu, D., Zhang, L., Liu, T., Zhang, J., Yu, B., Lu, K., et al. (2024). Qwen2.5-Coder Technical Report. *arXiv preprint arXiv:2409.12186*. https://doi.org/10.48550/arXiv.2409.12186
- Lambert, N., Morrison, J., Pyatkin, V., Huang, S., Ivison, H., Brahman, F., Miranda, L. J. V., Liu, A., Dziri, N., Lyu, S., et al. (2024). Tülu 3: Pushing Frontiers in Open Language Model Post-Training. *arXiv preprint arXiv:2411.15124*. https://doi.org/10.48550/arXiv.2411.15124
- Lee, H., Phatale, S., Mansoor, H., Mesnard, T., Ferret, J., Lu, K., Bishop, C., Hall, E., Carbune, V., Rastogi, A., & Prakash, S. (2023). RLAIF: Scaling Reinforcement Learning from Human Feedback with AI Feedback. *arXiv preprint arXiv:2309.00267 (ICML 2024)*. https://doi.org/10.48550/arXiv.2309.00267
- Pang, R. Y., Yuan, W., Cho, K., He, H., Sukhbaatar, S., & Weston, J. E. (2024). Iterative Reasoning Preference Optimization. *Advances in Neural Information Processing Systems (NeurIPS)*, 37. https://doi.org/10.48550/arXiv.2404.19733
- Park, R., Rafailov, R., Ermon, S., & Finn, C. (2024). Disentangling Length from Quality in Direct Preference Optimization. *Findings of the Association for Computational Linguistics: ACL 2024*, 4998–5017. https://doi.org/10.18653/v1/2024.findings-acl.297
- Pearce, H., Ahmad, B., Tan, B., Dolan-Gavitt, B., & Karri, R. (2022). Asleep at the Keyboard? Assessing the Security of GitHub Copilot's Code Contributions. *2022 IEEE Symposium on Security and Privacy (SP)*, 754–768. https://doi.org/10.1109/SP46214.2022.9833571
- Rafailov, R., Sharma, A., Mitchell, E., Manning, C. D., Ermon, S., & Finn, C. (2023). Direct Preference Optimization: Your Language Model is Secretly a Reward Model. *Advances in Neural Information Processing Systems (NeurIPS)*, 36. https://doi.org/10.48550/arXiv.2305.18290
- Tajwar, F., Singh, A., Sharma, A., Rafailov, R., Schneider, J., Xie, T., Ermon, S., Finn, C., & Kumar, A. (2024). Preference Fine-Tuning of LLMs Should Leverage Suboptimal, On-Policy Data. *Proceedings of the 41st International Conference on Machine Learning (ICML)*. https://doi.org/10.48550/arXiv.2404.14367
- Ullah, S., Han, M., Pujar, S., Pearce, H., Coskun, A., & Stringhini, G. (2024). LLMs Cannot Reliably Identify and Reason About Security Vulnerabilities (Yet?): A Comprehensive Evaluation, Framework, and Benchmarks. *2024 IEEE Symposium on Security and Privacy (SP)*, 862–880. https://doi.org/10.1109/SP54263.2024.00210
- Zheng, L., Chiang, W.-L., Sheng, Y., Zhuang, S., Wu, Z., Zhuang, Y., Lin, Z., Li, Z., Li, D., Xing, E. P., Zhang, H., Gonzalez, J. E., & Stoica, I. (2023). Judging LLM-as-a-Judge with MT-Bench and Chatbot Arena. *Advances in Neural Information Processing Systems (NeurIPS)*, 36. https://doi.org/10.48550/arXiv.2306.05685
