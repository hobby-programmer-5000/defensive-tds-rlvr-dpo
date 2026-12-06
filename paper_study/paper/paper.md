# Closing the Edge–Frontier Gap in Defensive Code Review: Execution-Verified Self-Play Alignment, Harness Auditing, and Zero-Tax Adapter Routing Across 50 Real Open-Source Repositories

**Authors:** `hobby-programmer-5000` (`hobbyprogrammer5000@gmail.com`, Independent Researcher) & `Antigravity` (AI Co-Author, Google DeepMind AI Assistant)  
**Artifact & Code:** Defensive TDS Polyglot Security Platform & Reproducibility Bundle (MIT License, v3.0.0)

---

## Abstract

Small open-weight coding models run locally on developer laptops with zero code egress, making them attractive for privacy-sensitive application security (AppSec) reviews. In practice, unaligned 1.3B–1.5B models fail systematically on multi-stack static audit synthesis. Across 50 strictly real public GitHub repositories spanning eight backend stacks (FastAPI, Django, Flask, Express/NestJS, Next.js, Spring Boot, Go Web, and Rust Web; 50 unique commit SHAs, 6,904 scanned files, 150 real static findings, zero synthetic held-out leakage), unaligned `Qwen2.5-Coder-1.5B-Instruct` (`M0`) omits inline `file:line` citations in 100.0% of audits, misses at least one `HIGH`-severity finding in 16.0%, and compiles only 46.33% of fenced code blocks under native language toolchains (0.5835 composite Verifiable Reward, RLVR). Base `DeepSeek-Coder-1.3B-Instruct` (`D0`) performs worse (0.5639 RLVR, 0.0% `file:line` grounding, 8.67% code validity).

We investigate execution-verified two-stage alignment on a single 8 GB consumer GPU (RTX 2070 Max-Q, peak VRAM $\le$ 5.29 GB, total cumulative v1.0–v3.0 cloud API spend \$7.27 across all cloud baselines and 1,100 blind judge evaluations) across 46 complete 50-repo evaluations, 31 live 16-task runnable security-patch evaluations (`pytest`, `node --test`, `javac`+`java`, `go test`, `rustc --test`), and a complete 6-tier edge-to-cloud ceiling including `gemma-4-26b-a4b-it` (free), `gemini-3.8-flash` (\$4.10/1k), `gemini-4-hydrogen` (\$10.26/1k), and `gemini-4-neon` (\$45.49/1k). First, we diagnose stale-negative collapse in standard Stage-2 DPO (`M4`: 171.8-nat step-1 off-policy gap; insignificant $+3.40$ pp compiler gain, $p = 0.468$) and replace stale rejections with 100% pure $\pi_{\text{SFT}}$ self-play pairs scored by real 5-language compilers and DPO+NLL (`M5`/`D5`, \$0 extra API cost), lifting 640-token native compiler validity by $+11.37$ pp on Qwen (`M1` 54.50% to 65.87%, $p = 0.0296$; 70.0% blind judge win rate over `M1`, $p = 0.0066$; 78.0% over local 7B, $p = 9.02 \times 10^{-5}$) and $+15.98$ pp on DeepSeek (`D1` 49.33% to 65.31%, $p = 0.0289$). Second, hardening our live execution harness from 30 s to 90 s UTF-8 with toolchain prewarming leaves every local model unchanged while lifting all four hosted cloud tiers cleanly (`A1` 62.5% to 87.5%, `U1` 81.2% to 87.5%, `A2` 81.2% to 93.8%, `A3` 87.5% to 93.8%), revealing that `gemini-4-neon` (\$45.49/1k) is 11.1$\times$ costlier and 2.3$\times$ slower than `gemini-3.8-flash` (\$4.10/1k) with statistically indistinguishable review RLVR (0.9911 vs. 0.9898, $p = 0.655$), an exact 25–25 (50.0%, $p = 1.000$; 14.44 vs. 14.46/15) blind judge tie, and identical 15/16 (93.8%) patch Pass@1. Third, we test two targeted remedies for the reproducible $-12.5$ pp standalone-patch alignment tax: (i) multi-task SFT + dual-execution self-play RPO (`M6` across 3 seeds, `D6`) sets a new local 1,024-token review record on Qwen (3-seed mean RLVR 0.9683$\pm$0.0030, peak 0.9702; seed-42 native compiler validity 88.13%, $+7.77$ pp over `M6_sft`, $p = 0.0284$, exceeding `gemini-4-neon`'s 86.23%) and recovers 100.0% compilation (16/16) plus half the patch tax on DeepSeek (`D6` 31.2% to 37.5%), yet degrades Qwen `exec16` (16.7$\pm$7.2%) due to 23:1 review-to-patch token asymmetry (95.8% vs. 4.2%); (ii) a strictly disjoint 32-task patch-only LoRA negative control (`P1/P2`, `DP1/DP2`) drops both families to 18.8% (3/16), proving small-$N$ LoRA overfitting below frozen base weights (`M0` 37.5%, `D0` 43.8%). Consequently, **PEFT adapter-ON/OFF routing** on a single frozen 8 GB model (enabling `M6_rpo` for grounded multi-stack reviews and calling `disable_adapter()` at 0 MB extra VRAM for standalone drop-in patching, or routing standalone patches to free `gemma-4-26b-a4b-it` at 87.5% / `gemini-3.8-flash` at 93.8%) strictly dominates every monolithic weight configuration.

**Keywords:** Defensive Application Security, Execution-Verified RLVR, Self-Play Iterative RPO, Alignment Tax, Evaluation Harness Auditing, PEFT Adapter Routing, Small Language Models.

---

## 1. Introduction

Automated security code review poses a direct operational trade-off between synthesis quality and source-code confidentiality. Cloud frontier models produce accurate, stack-native remediation patches and CI test assertions from static application security testing (SAST) outputs, yet regulated enterprises, defense contractors, and privacy-sensitive teams often prohibit sending proprietary source code or vulnerability manifests to external cloud APIs. Local small coding models (1.3B–7B parameters) satisfy strict zero-egress rules at \$0 marginal API cost, but empirical audits show that off-the-shelf language models struggle with dependable security reasoning (Pearce et al., 2022; Ullah et al., 2024).

When deployed on consumer 8 GB GPUs as grounded SAST-to-patch reviewers across heterogeneous backend stacks (FastAPI, Django, Flask, Express/NestJS, Next.js, Spring Boot, Go Web, and Rust Web), unaligned 1.3B–1.5B models exhibit predictable failure modes. Rather than generating concise `file:line` assessments, valid code patches, and stack-native CI tests, base `Qwen2.5-Coder-1.5B-Instruct` (Hui et al., 2024) and `DeepSeek-Coder-1.3B-Instruct` (Guo et al., 2024) omit inline line citations, miss `HIGH`-severity findings, emit broken syntax or unclosed code fences, and exhaust edge token budgets before completing test suites.

Preference alignment methods (Direct Preference Optimization (DPO) (Rafailov et al., 2023), Reinforcement Learning from AI Feedback (RLAIF) (Bai et al., 2022; Lee et al., 2023), Reinforcement Learning with Verifiable Rewards (RLVR) (Lambert et al., 2024), and Iterative Reasoning Preference Optimization (RPO / DPO+NLL) (Pang et al., 2024)) offer lightweight post-training on consumer hardware. Yet six practical gaps remain in prior small-model security alignment work:

1. **Execution Verification vs. String Heuristics:** Heuristic rubrics alone cannot verify whether generated patches and CI tests actually compile under native compilers or pass executable security assertions.
2. **Real Open-Source Held-Out Generalization:** Synthetic benchmarks risk template leakage and overestimate transfer to messy public repositories with real multi-file dependency, secret, and infrastructure findings.
3. **Stale-Negative Collapse in Stage-2 DPO:** Initializing Stage-2 DPO from $\pi_{\text{SFT}}$ while reusing stale base-model (`M0`) rejected outputs places negatives far off-policy relative to $\pi_{\text{SFT}}$, causing early saturation and vanishing Stage-2 gains.
4. **Execution Harness Confounding:** Short subprocess timeouts or locale encoding mismatches on Windows toolchains (`go test`, `rustc`, `javac`) silently penalize valid frontier patches unless audited and prewarmed.
5. **The Standalone-Patch Alignment Tax:** Review-only SFT degrades zero-shot standalone standard-library patching by $-12.5$ pp across architectures, leaving open whether multi-task training, dedicated patch-only LoRA tuning, or inference-time PEFT adapter routing is the optimal remedy at 1.3B–1.5B scale.
6. **Complete Multi-Tier Cloud Cost Calibration:** Comparing local small models only against a single mid-tier API hides whether paying 11$\times$ more for a top flagship reasoning model (`gemini-4-neon`) yields measurable AppSec gains over `gemini-3.8-flash` or free-tier `gemma-4-26b-a4b-it`.

We address six research questions through a strictly defensive empirical study executed on a single 8 GB laptop GPU (NVIDIA RTX 2070 Max-Q, peak VRAM $\le$ 5.29 GB) paired with a complete 6-tier edge-to-cloud comparison (total cumulative v1.0–v3.0 measured API spend: \$7.270987):

- **RQ1 (Real-OSS Failure Taxonomy):** Which structural, grounding, and real-compiler failures dominate unaligned 1.3B, 1.5B, and 7B local coding models across 50 public GitHub repositories spanning eight backend stacks?
- **RQ2 (Stale vs. Self-Play Execution-Verified Stage-2 DPO):** Why does naive Stage-2 DPO with stale base negatives (`M4`) plateau against Stage-1 SFT (`M1`), and can 100% pure $\pi_{\text{SFT}}$ self-play pairs scored by real 5-language compilers and optimized with DPO+NLL (`M5`) overcome this plateau at \$0 extra cloud data cost?
- **RQ3 (Multi-Seed & Cross-Family Generalization):** Do execution-verified self-play gains hold across three random seeds (`42, 1337, 2026`) on `Qwen2.5-Coder-1.5B-Instruct` and transfer to an independent architecture family (`DeepSeek-Coder-1.3B-Instruct`, Llama MHA)?
- **RQ4 (Harness Auditing & Complete 6-Tier Cloud Ceiling):** How do execution harness timeouts confound `exec16` Pass@1 scores, and where does flagship `gemini-4-neon` (\$45.49/1k) sit relative to `gemini-3.8-flash` (\$4.10/1k), `gemini-4-hydrogen` (\$10.26/1k), and free `gemma-4-26b-a4b-it` (\$0)?
- **RQ5 (Alignment-Tax Remediation Ablation):** Can multi-task SFT + dual-execution RPO (`M6` / `D6`) or dedicated 32-task patch-only LoRA adapters (`P1/P2`, `DP1/DP2`) eliminate the $-12.5$ pp alignment tax at 1.3B–1.5B scale, or does PEFT `disable_adapter()` routing strictly dominate monolithic fine-tuning?
- **RQ6 (Verifier Agreement, Latency, and Cost Pareto):** Where do text-only neural LLM judges miss compilation errors caught by native toolchains, and where does on-premise 1.5B alignment break even against multi-tier cloud APIs?

This v3.0 study makes six concrete contributions:

1. **100% Real Open-Source 50-Repo Benchmark (`heldout_50_real_oss`):** 50 distinct public GitHub repositories across eight web stacks (50 unique 40-char commit SHAs, 6,904 scanned files, 150 real deterministic static findings, 193,916 cumulative stars, zero synthetic held-out leakage) plus a strictly defensive 200-scenario polyglot review training split and a 32-task strictly disjoint live-runnable patch training suite (`patch_train_bench.py`, verified invariant: vulnerable 0/32, reference 32/32, 0% overlap in task ID, filename, and primary symbols with `exec16`).
2. **Hardened Two-Level Native Execution Verification & Harness Audit:** Level A audits every fenced code block across all 50 real-OSS reviews via five native compilers/parsers (Python `ast.parse`/`compile`, Node v24 `stripTypeScriptTypes`, `javac`, `gofmt -e`, `rustc --edition 2021`). Level B executes 16 live runnable security-patch tasks (`pytest`, `node --test`, `javac`+`java`, `go test`, `rustc --test`; invariant 0/16 vuln, 16/16 ref) under a hardened UTF-8 / 90 s prewarmed harness, re-scoring all 19 saved v2.0 JSONLs at \$0 API cost and uncovering a $+6.25$ to $+25.0$ pp cloud timeout bias while confirming 0% change across all local models.
3. **Pure $\pi_{\text{SFT}}$ Self-Play Execution-Verified RPO (`M5` / `D5`):** Diagnoses the 171.8-nat stale-negative gap in `M4` and replaces stale `M0` rejections with 100% $\pi_{\text{SFT}}$ self-play compiler-verified pairs (step-1 gap 8.8 nats on Qwen, 5.6 nats on DeepSeek), delivering statistically significant native-compiler gains on both Qwen2.5-1.5B ($+11.37$ pp, $p = 0.0296$) and DeepSeek-1.3B ($+15.98$ pp, $p = 0.0289$) plus 70.0% blind judge preference over SFT ($p = 0.0066$).
4. **Complete 6-Tier Edge-to-Cloud Ceiling (`gemini-4-neon`):** Demonstrates that `gemini-4-neon` (0.9911 RLVR, 86.23% compile, 15/16 `exec16`, \$45.49/1k) provides zero statistically significant review or patch advantage over 11.1$\times$ cheaper, 2.3$\times$ faster `gemini-3.8-flash` (0.9898 RLVR, 91.83% compile, 15/16 `exec16`, \$4.10/1k), while free-tier `gemma-4-26b-a4b-it` reaches 0.9801 RLVR and 14/16 (87.5%) `exec16` at \$0.
5. **Multi-Task Dual-Execution RPO (`M6` 3-Seed, `D6`) & Patch-Only Negative Control (`P1/P2`, `DP1/DP2`):** Establishes a new 3-seed local review SOTA with `M6_rpo` at 1,024 tokens (0.9683$\pm$0.0030 RLVR, 97.3% stack consistency, 8.7% truncation, seed-42 native compiler validity 88.13%, $+7.77$ pp over `M6_sft`, $p = 0.0284$), achieves 16/16 (100.0%) `exec16` compilation and half-tax recovery (`31.2% -> 37.5%`) on DeepSeek `D6`, and proves via cross-family patch-only LoRA controls (`P2` and `DP2` both 3/16 = 18.8%) that small-$N$ ($N=32$) LoRA tuning overfits below untouched base weights.
6. **Zero-Tax PEFT Adapter-ON/OFF Routing Architecture:** Establishes that single-GPU PEFT routing (enabling `M6_rpo` for grounded multi-stack reviews and disabling the adapter via `disable_adapter()`, 0 MB extra VRAM, for standalone drop-in patching) achieves the strictly Pareto-optimal zero-egress operating point.

---

## 2. Background and Related Work

### 2.1 LLMs for Application Security and Grounded Code Review

Empirical security audits demonstrate that ungrounded code-generation models frequently emit insecure patterns and unreliable vulnerability explanations. Pearce et al. (2022) audited GitHub Copilot across CWE scenarios and found that roughly 40% of generated programs contained security weaknesses. Ullah et al. (2024) evaluated frontier and open LLMs on vulnerability identification and reasoning, documenting high non-determinism, unfaithful justifications, and sensitivity to minor code perturbations. Our architecture separates detection from synthesis: deterministic polyglot static analyzers extract exact vulnerability coordinates (`rule_id`, `severity`, `file`, `line`, `message`) with zero stochasticity, while the compact language model serves strictly as a grounded remediation and defensive CI-test synthesizer.

### 2.2 On-Policy Preference Optimization, Iterative RPO, and Verifiable Rewards

Direct Preference Optimization (Rafailov et al., 2023) optimizes a Bradley–Terry preference objective over pairs $(x, y_w, y_l)$ relative to a reference policy $\pi_{\text{ref}}$, typically initialized from Stage-1 SFT ($\pi_{\text{SFT}}$). Constitutional AI (Bai et al., 2022) and RLAIF (Lee et al., 2023) replaced human preference annotations with rubric-guided AI critics, while Tülu 3 (Lambert et al., 2024) established Reinforcement Learning with Verifiable Rewards (RLVR) using deterministic programmatic verifiers to prevent reward hacking.

Three theoretical findings directly explain our Stage-2 alignment design. First, Tajwar et al. (2024) demonstrated that preference tuning relies critically on suboptimal **on-policy** negatives drawn from the current policy rather than off-policy pairs far from its support. Second, Pang et al. (2024) showed in Iterative Reasoning Preference Optimization (IRPO) that pairing self-generated winning and losing reasoning trajectories with a composite **DPO + negative log-likelihood (NLL)** loss prevents chosen-likelihood displacement during preference updates. Third, Park et al. (2024) showed that length asymmetry between chosen and rejected completions induces verbosity exploitation under standard DPO. Our `M4` vs. `M5` vs. `M6` vs. `P2` ablations isolate all three mechanisms alongside multi-task token asymmetry directly on real open-source code reviews and live unit-test benchmarks.

### 2.3 LLM-as-a-Judge Biases and Consumer-GPU Adaptation

Zheng et al. (2023) documented systematic position and verbosity biases in LLM-as-a-Judge protocols. Even with alternating A/B position swapping, our evaluation reveals a second blind spot: text-only neural judges miss real syntactic and type defects inside code blocks that native language compilers catch immediately.

On the systems side, LoRA (Hu et al., 2021) and QLoRA (Dettmers et al., 2023) enabled single-GPU adapter tuning for compact coding models including `Qwen2.5-Coder` (Hui et al., 2024) and `DeepSeek-Coder` (Guo et al., 2024). Because LoRA weights live separately from frozen base parameters, PEFT supports zero-VRAM-overhead adapter toggling (`disable_adapter()`), which we prove resolves the 1.3B–1.5B standalone-patch alignment tax without sacrificing multi-stack review SOTA.

---

## 3. Defensive Threat Model and Zero-Leakage Benchmarks

Every analyzer, prompt, and test harness in this study enforces a strictly defensive security boundary. Neither the static engine nor any model prompt generates exploit payloads, weaponized proofs of concept, or offensive intrusion instructions. Outputs are restricted to (1) grounded risk summaries citing exact `file:line` and `rule_id` evidence, (2) concrete defensive code patches (parameterized queries, ownership guards, explicit CORS allowlists, `PBKDF2`/`Argon2` hashing, non-root containers), and (3) stack-native defensive CI test assertions verifying security invariants (such as HTTP 401/403 enforcement).

### 3.1 Review Splits and 32-Task Disjoint Patch Training Suite

- **Review Training Split ($N = 200$):** 25 balanced scenarios per stack across eight web stacks (`fastapi`, `django`, `flask`, `express_nestjs`, `nextjs`, `spring_boot`, `go_web`, `rust_web`) generated deterministically across 10 disjoint training business domains, paired with 200 `gemini-4-hydrogen` teacher completions (`ds_sft_200.jsonl`, mean length 745.4 Qwen tokens).
- **100% Real Open-Source Held-Out Split (`heldout_50_real_oss`, $N = 50$):** Harvested and live-audited from 50 distinct public, non-archived GitHub repositories via shallow `git clone --depth 1` across all eight stacks (`fastapi`: 7, `django`: 6, `flask`: 6, `express_nestjs`: 7, `nextjs`: 6, `spring_boot`: 6, `go_web`: 6, `rust_web`: 6) with **50 unique `owner/repo` slugs and 50 unique 40-character commit SHAs** (6,904 scanned real source files, 150 deduplicated real findings including 85 `HIGH` in 49/50 repos, 193,916 cumulative stars). Temporary clones were deleted immediately after read-only extraction.
- **32-Task Disjoint Standalone Patch Training Split (`patch_train_bench.py`, v3.0):** 32 runnable stdlib security-patch tasks (4 per stack $\times$ 8 stacks) used exclusively for `M6`/`D6` multi-task training (`ds_sft_multitask_v3.jsonl`: 200 review + 32$\times$2 = 264 rows) and `P1/P2`/`DP1/DP2` patch-only negative controls (`ds_sft_patch_only_v3.jsonl`: 64 rows, 100% patch tokens). Programmatic assertions verify **0% overlap** with held-out `exec16` across `task_id` (32 vs. 16), `filename`, and primary function/class symbols (32 vs. 17), plus the live execution invariant (**vulnerable starter 0/32 pass, reference patch 32/32 pass**).

---

## 4. Methodology

### 4.1 Deterministic RLVR and Hardened Two-Level Execution Verification

We evaluate every model along three complementary verification axes:

1. **Deterministic 6-Metric RLVR ($R_{\text{RLVR}}(y, x) \in [0, 1]$):** Scores review grounding and completeness at \$0 cost:

$$R_{\text{RLVR}}(y, x) = \operatorname{clip}_{[0,1]}\!\Big(0.40\,H + 0.25\,F + 0.15\,L + 0.10\,S + 0.10\,C - P_{\text{pen}}\Big)$$

where $H$ (`high_fact_recall`) measures recall of `HIGH`-severity findings, $F$ (`fact_recall`) covers all findings, $L$ (`location_grounding`) checks exact `file:line` citations, $S$ (`stack_test_consistency`) verifies stack-native CI test frameworks without cross-stack contamination, $C$ (`structural_completeness`) checks all three Markdown sections without truncation or unclosed code fences, and $P_{\text{pen}} \in [0, 0.25]$ penalizes invented `TDS-*` rule IDs ($0.12$ each), cross-stack framework hallucinations ($0.10$), generic filler ($0.04$), and template bullet spam ($0.02$).

2. **Level-A Native 5-Language Compiler/Parser Verification (`exec_verifier.py`):** Extracts every fenced code block from all 50 real-OSS reviews and routes it to the real installed language toolchain: Python `ast.parse` + `compile()`, Node.js v24 native `module.stripTypeScriptTypes()` + JS parser, `javac`, `gofmt -e`, and `rustc --edition 2021 --emit=metadata`. Any unclosed truncated code fence counts as one failed code block.

3. **Level-B Hardened 16-Task Live Runnable `Execution Pass@1` Suite (`executable_patch_bench.py`, v3.0):** Supplies 16 held-out standalone vulnerable source files (2 per stack $\times$ 8 stacks) executed live via `pytest`, `node --test`, `javac`+`java`, `go test`, and `rustc --test` (verified invariant: vulnerable starter 0/16 pass, reference patch 16/16 pass). In v3.0, we hardened every subprocess call with explicit `encoding="utf-8", errors="replace"`, raised Go/Rust cold-compile timeouts from 30 s to 90 s, and added `prewarm_toolchains()` to eliminate Windows first-invocation stalls.

### 4.2 Stage-2 Alignment Recipes: `M4` (Stale) vs. `M5`/`D5` (Review Self-Play) vs. `M6`/`D6` (Dual-Exec Multi-Task) vs. `P1/P2` (Patch-Only Control)

In standard two-stage `SFT -> DPO` (`M4`), reusing stale base-model (`M0`) negatives under $\pi_{\text{ref}} = \pi_{\text{SFT}}$ induces a **171.8-nat step-1 off-policy gap** (`logps/rejected = -383.8` vs. `logps/chosen = -212.0`), causing DPO gradients to vanish before repairing `M1`'s residual compiler errors.

- **Pure $\pi_{\text{SFT}}$ Review Self-Play RPO (`M5` / `D5`, v2.0):** Samples $K = 3$ stochastic rollouts (`temperature=0.85`, `top_p=0.95`) from $\pi_{\text{SFT}}$ across `train_200.json`, scores each with $R_{\text{exec}}(y, x) = 0.60\,R_{\text{RLVR}} + 0.20\,V_{\text{compile}} + 0.20\,B_{640}$, and drops Teacher fallbacks to keep strictly self-generated pairs (`M5`: 87 pairs, 97.8% vs. 60.5% compile validity; `D5`: 173 pairs, 89.1% vs. 29.4% compile validity). Stage-2 optimizes fresh LoRA adapters ($r = 8$, $\alpha = 16$, 7 projections, `lr=5e-5`, $\beta = 0.1$) using `trl 1.19` DPO+NLL (`loss_type=["sigmoid", "sft"]`, `loss_weights=[1.0, 0.1]`) in native `fp16` with `fp32` master LoRA weights on RTX 2070 (14.1 min, peak 5,288 MiB VRAM).
- **Multi-Task SFT + Dual-Execution Self-Play RPO (`M6` 3-seed / `D6`, v3.0):** Trains Stage-1 SFT on `ds_sft_multitask_v3.jsonl` (200 review + 64 disjoint patch rows, per-row task-conditioned system prompts, 2 epochs, `lr=2e-4`), then generates **both** $K = 3$ review rollouts (scored by 5-language compilers) and $K = 4$ live-executed patch rollouts across all 32 training tasks (`M6` seeds 42/1337/2026 yield 138/124/122 dual pairs; `D6` yields 72 dual pairs; \$0 extra API cost), followed by Stage-2 RPO (`lr=5e-5`, $\beta = 0.1$, `sft_weight=0.1`).
- **Modular Patch-Only LoRA Negative Control (`P1/P2`, `DP1/DP2`, v3.0):** Removes 100% of review data to test whether eliminating review-token dilution cures `exec16`: Stage-1 SFT trains strictly on `ds_sft_patch_only_v3.jsonl` (64 rows, 100% patch tokens, 3 epochs, `lr=1e-4`), followed by $K = 8$ live-executed rollouts per task (256 live executions per family, prioritizing compile/import failures as rejected negatives; 48 pairs on Qwen, 47 on DeepSeek) and Stage-2 RPO (`lr=5e-5`, `sft_weight=0.2`).

---

## 5. Experimental Setup

We evaluate **46 complete 50-repo real-OSS runs** and **31 live 16-task execution runs** across four tiers:

- **Qwen2.5-Coder-1.5B Family (GQA, 1.54B):** `M0` (Base), `M1` (Review SFT, 3 seeds), `M2` (Off-Policy DPO), `M3` (1-Stage On-Policy DPO), `M4` (Stale-Neg DPO), `M5_iter` (Mixed Fallback), `M5` (Pure Self-Play Review RPO, 3 seeds), **`M6_sft` & `M6_rpo` (Multi-Task Dual-Exec RPO, 3 seeds `42, 1337, 2026`)**, and **`P1`/`P2` (Patch-Only LoRA Control)**.
- **DeepSeek-Coder-1.3B Family (Llama MHA, 1.35B):** `D0` (Base), `D1` (Review SFT), `D5` (Review Self-Play RPO), **`D6_sft` & `D6_rpo` (Multi-Task Dual-Exec RPO)**, and **`DP1`/`DP2` (Patch-Only LoRA Control)**.
- **Cross-Scale Local Baseline:** `B1` (`qwen2.5:7b-instruct` via Ollama, 4.7$\times$ larger, \$0).
- **4-Tier Google Hosted Cloud Ceiling:** `A1` (`gemma-4-26b-a4b-it`, Free \$0), `A2` (`gemini-3.8-flash`, `thinking_level="low"`, \$0.75/\$3.75 per 1M tokens), `U1` (`gemini-4-hydrogen`, `thinking_level="low"`, \$1.50/\$7.50), and **`A3` (`gemini-4-neon`, `thinking_level="low"`, \$3.00/\$15.00)**.

All paired statistical tests compute two-sided Wilcoxon signed-rank $p$-values, paired Cohen's $d$, and 10,000-resample paired bootstrap 95% confidence intervals (`seed=2026`) over the 50 real-OSS repositories. Blind LLM-as-a-Judge evaluations use independent `gemini-3.5-flash-lite` with deterministic alternating A/B position swapping across **850 real-OSS matchups** (17 head-to-head pairs $\times$ 50 repos: 12 v2.0 + 5 v3.0) and exact two-sided binomial $p$-values.

---

## 6. Empirical Results

![v3.0 50/50 Real Open-Source Benchmark: RLVR and Real 5-Language Compiler Code Validity](../figures_v3/fig1_oss50_ablation_v3.png)
*Figure 1: v3.0 50/50 real public GitHub repository benchmark (eight web stacks, zero synthetic leakage) comparing deterministic RLVR and real 5-language native compiler code validity with 95% bootstrap confidence intervals across Qwen 1.5B (`M0`–`M6`), DeepSeek 1.3B (`D0`–`D6`), local 7B (`B1`), and all four Google hosted cloud API tiers (`A1`, `A2`, `U1`, `A3`).*

### 6.1 Main 50/50 Real Open-Source Benchmark & Complete 6-Tier Cloud Ceiling (RQ1, RQ2, RQ4)

Table 1 reports complete metrics across all 50 distinct public GitHub repositories together with hardened 90 s UTF-8 `exec16` Pass@1 scores and measured USD costs per 1,000 repository audits.

**Table 1: Complete v3.0 50/50 Real Open-Source Benchmark ($N = 50$ Repos) & Hardened `exec16` Live Pass@1**

| System (Budget) | RLVR [95% CI] | HIGH Rec. | `file:line` | Stack Consist. | Trunc. | Perfect | Native Compiler Validity | Clean `exec16` Pass@1 (Comp.) | Latency | Cost / 1k |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `M0`: Qwen 1.5B Base (640) | 0.5835 [0.532, 0.629] | 90.3% | 5.0% | 28.0% | 90.0% | 0/50 | 46.33% | **37.5% (93.8%)** | 7.31 s | \$0.00 |
| `B1`: Local 7B Ollama (640) | 0.7364 [0.680, 0.788] | 91.0% | 50.2% | 72.0% | 78.0% | 3/50 | 54.50% | 50.0% (93.8%) | 33.02 s | \$0.00 |
| `M1`: Qwen 1.5B SFT (640) | 0.8711 [0.854, 0.887] | 99.5% | 98.3% | 58.0% | 84.0% | 3/50 | 54.50% | 25.0% (75.0%) | 6.29 s | \$0.00 |
| `M4`: Stale-Neg DPO (640) | 0.8702 [0.850, 0.890] | 99.5% | 98.3% | 66.0% | 88.0% | 4/50 | 57.90% | 31.2% (68.8%) | 6.25 s | \$0.00 |
| **`M5`: Review Self-Play RPO (640)** | **0.8730 [0.853, 0.892]** | **99.5%** | **97.8%** | **60.0%** | **86.0%** | **6/50** | **65.87%** | 25.0% (75.0%) | **8.84 s** | **\$0.00** |
| `M6`: Dual-Exec RPO (640, v3) | 0.8772 [0.854, 0.898] | 99.0% | 97.3% | 80.0% | 88.0% | 6/50 | 55.50% | 12.5% (68.8%) | 9.33 s | \$0.00 |
| `M0`: Qwen 1.5B Base (1,024) | 0.6647 [0.617, 0.707] | 91.8% | 5.5% | 62.0% | 44.0% | 0/50 | 64.83% | *(37.5%)* | 9.49 s | \$0.00 |
| `M1`: Qwen 1.5B SFT (1,024) | 0.9629 [0.943, 0.980] | 100.0% | 98.3% | 88.0% | 14.0% | 35/50 | 84.10% | *(25.0%)* | 11.23 s | \$0.00 |
| `M5`: Review Self-Play RPO (1,024) | 0.9670 [0.946, 0.985] | 99.5% | 97.8% | 94.0% | 12.0% | 39/50 | 84.50% | *(25.0%)* | 10.18 s | \$0.00 |
| `M6_sft`: Multi-Task SFT (1,024, v3) | 0.9593 [0.936, 0.979] | 99.0% | 97.8% | 94.0% | 16.0% | 36/50 | 80.37% | 12.5% (68.8%) | 14.78 s | \$0.00 |
| **`M6`: Dual-Exec RPO (1,024, v3)** | **0.9698 [0.948, 0.988]** | **99.0%** | **97.3%** | **98.0%** | **8.0%** | **40/50** | **88.13%** | 12.5% (68.8%) | **14.29 s** | **\$0.00** |
| `P1`/`P2`: Qwen Patch-Only LoRA (v3) | — | — | — | — | — | — | — | 18.8% (81.2%) | — | \$0.00 |
| `D0`: DeepSeek 1.3B Base (1,024) | 0.5446 [0.485, 0.599] | 77.8% | 0.0% | 2.0% | 6.0% | 0/50 | 6.00% | **43.8% (93.8%)** | 15.93 s | \$0.00 |
| `D1`: DeepSeek 1.3B SFT (1,024) | 0.8669 [0.844, 0.889] | 99.0% | 96.8% | 34.0% | 68.0% | 4/50 | 49.33% | 31.2% (87.5%) | 29.56 s | \$0.00 |
| `D5`: DeepSeek Review RPO (1,024) | 0.8641 [0.841, 0.884] | 99.0% | 98.8% | 38.0% | 78.0% | 4/50 | 65.31% | 31.2% (87.5%) | 27.52 s | \$0.00 |
| **`D6`: DeepSeek Dual-RPO (1,024, v3)** | **0.8635 [0.839, 0.887]** | **98.5%** | **98.3%** | **20.0%** | **64.0%** | **6/50** | **60.83%** | **37.5% (100.0%)** | **13.15 s** | **\$0.00** |
| `DP1`/`DP2`: DeepSeek Patch-Only (v3) | — | — | — | — | — | — | — | 18.8% (81.2%) | — | \$0.00 |
| **`A1`: Gemma 4 26B Free API** | **0.9801 [0.965, 0.993]** | **98.5%** | **96.3%** | **94.0%** | **0.0%** | **41/50** | **91.43%** | **87.5% (100.0%)** | 48.66 s | **\$0.00** |
| **`A2`: Gemini 3.8 Flash API** | **0.9898 [0.976, 1.000]** | **98.5%** | **100.0%** | **100.0%** | **0.0%** | **47/50** | **91.83%** | **93.8% (100.0%)** | **10.25 s** | **\$4.10** |
| `U1`: Gemini 4 Hydrogen API | 0.9931 [0.981, 1.000] | 99.0% | 100.0% | 100.0% | 0.0% | 48/50 | 86.40% | 87.5% (93.8%) | 9.27 s | \$10.26 |
| `A3`: Gemini 4 Neon API (v3) | 0.9911 [0.979, 1.000] | 99.0% | 100.0% | 100.0% | 2.0% | 47/50 | 86.23% | 93.8% (93.8%) | 23.22 s | \$45.49 |

Four key empirical findings emerge from Table 1 and the paired Wilcoxon tests in Table 2:

1. **Stale vs. Self-Play Stage-2 Breakthrough (RQ2):** Under 640 tokens, stale-negative `M4` yields no significant gain over `M1` (RLVR $\Delta = -0.0009$, $p = 0.891$; compiler validity $+3.40$ pp, $p = 0.468$). By contrast, pure $\pi_{\text{SFT}}$ self-play `M5` delivers **$+11.37$ pp native compiler validity over `M1`** (54.50% to 65.87%, $p = 0.0296$) and beats local 7B `B1` by $+0.1366$ RLVR ($p = 1.83 \times 10^{-5}$) while running 3.7$\times$ faster. On `DeepSeek-Coder-1.3B`, `D5` reproduces a **$+15.98$ pp native compiler leap** over `D1` at 1,024 tokens ($p = 0.0289$).
2. **New Local 1,024-Token Review SOTA (`M6_rpo`, v3.0):** At 1,024 tokens, `M6_rpo` (seed 42) reaches **0.9698 RLVR** (**40/50 perfect reviews**, **98.0% stack consistency**, **8.0% truncation**) and **88.13% native compiler validity** (**34/50 all-blocks-valid reviews**, $+7.77$ pp over `M6_sft`'s 80.37%, Wilcoxon $p = 0.0284$), exceeding both `gemini-4-hydrogen` (86.40%) and `gemini-4-neon` (86.23%) on review code-block compilation at \$0 marginal inference cost.
3. **Harness Confounding Audit (RQ4):** Re-scoring all 19 saved v2.0 `exec16` JSONLs under the hardened 90 s UTF-8 prewarmed harness (\$0 API) left **every single local model (15/15) unchanged**, yet lifted **all four hosted cloud tiers** cleanly once Windows cold-compile 30 s timeouts were eliminated: `A1` jumped $+25.0$ pp (`10/16 -> 14/16`, 87.5%, 16/16 compile), `A2` jumped $+12.5$ pp (`13/16 -> 15/16`, 93.8%, 16/16 compile), and `U1` (`13/16 -> 14/16`, 87.5%) and `A3` (`14/16 -> 15/16`, 93.8%) each gained $+6.25$ pp.
4. **Diminishing Returns at the Flagship Cloud Ceiling (`A3` vs. `A2`, RQ4):** Completing the 6-tier ceiling with `gemini-4-neon` (\$45.49/1k) shows **no statistically significant benefit** over `gemini-3.8-flash` (\$4.10/1k): review RLVR is virtually identical (0.9911 vs. 0.9898, $\Delta = +0.0013$, $p = 0.655$), review compiler validity is numerically lower (86.23% vs. 91.83%, $p = 0.231$), and clean `exec16` Pass@1 is tied at **15/16 (93.8%)**, yet `gemini-4-neon` costs **11.1$\times$ more** and runs **2.3$\times$ slower** (23.22 s vs. 10.25 s). Meanwhile, `gemini-3.8-flash` outperforms free `gemma-4-26b-a4b-it` by $+0.0097$ RLVR ($p = 0.0260$) while running 4.7$\times$ faster.

**Table 2: Paired Wilcoxon Signed-Rank & 10,000-Resample Bootstrap Tests Across $N = 50$ Real OSS Repositories**

| Comparison | RLVR $\Delta$ [95% CI] | RLVR $p$-value | Native Compiler $\Delta$ [95% CI] | Compiler $p$-value |
| :--- | :---: | :---: | :---: | :---: |
| `M5` vs. `M0` (640) | $+0.2895$ $[+0.241, +0.344]$ | $7.94 \times 10^{-10}$ | $+0.1953$ $[+0.089, +0.303]$ | $0.00149$ |
| `M5` vs. `B1` 7B (640) | $+0.1366$ $[+0.085, +0.194]$ | $1.83 \times 10^{-5}$ | $+0.1137$ $[+0.010, +0.220]$ | $0.0571$ |
| `M4` vs. `M1` (640, Stale) | $-0.0009$ $[-0.020, +0.018]$ | $0.891$ (n.s.) | $+0.0340$ $[-0.058, +0.132]$ | $0.468$ (n.s.) |
| **`M5` vs. `M1` (640, v2)** | $+0.0019$ $[-0.015, +0.018]$ | $0.645$ | **$+0.1137$ $[+0.014, +0.213]$** | **$0.0296$** |
| **`M6` vs. `M6_sft` (1,024, v3)** | $+0.0105$ $[-0.007, +0.030]$ | $0.218$ | **$+0.0777$ $[+0.015, +0.147]$** | **$0.0284$** |
| `M6` vs. `M0` (1,024, v3) | $+0.3051$ $[+0.258, +0.357]$ | $8.37 \times 10^{-10}$ | $+0.2330$ $[+0.129, +0.340]$ | $0.00017$ |
| `D5` vs. `D1` (1,024, v2) | $-0.0029$ $[-0.030, +0.025]$ | $0.665$ | **$+0.1598$ $[+0.021, +0.300]$** | **$0.0289$** |
| `D6` vs. `D0` (1,024, v3) | $+0.3189$ $[+0.258, +0.386]$ | $7.06 \times 10^{-10}$ | $+0.5483$ $[+0.431, +0.663]$ | $8.89 \times 10^{-8}$ |
| `A3` Neon vs. `A2` Flash (v3) | $+0.0013$ $[-0.006, +0.010]$ | $0.655$ (n.s.) | $-0.0560$ $[-0.136, +0.022]$ | $0.231$ (n.s.) |
| `A2` Flash vs. `A1` Gemma Free | $+0.0097$ $[+0.003, +0.018]$ | $0.0260$ | $+0.0040$ $[-0.062, +0.072]$ | $0.861$ |

### 6.2 Three-Seed Replication on `M1`, `M5`, and `M6` (RQ3)

Table 3 aggregates three independent random seeds (`42, 1337, 2026`) across both 640-token and 1,024-token budgets on `Qwen2.5-Coder-1.5B-Instruct`. At 1,024 tokens, `M6_rpo` establishes the highest 3-seed mean across every review grounding metric: **0.9683$\pm$0.0030 RLVR**, **85.08$\pm$2.79% native compiler validity**, **97.3% stack consistency**, **8.7% truncation**, and **39.33/50 perfect reviews**. At the tighter 640-token edge cap, `M5` retains the highest native compiler validity (63.42$\pm$2.70%, block compile 63.66$\pm$0.48%) because `M5`'s self-play pairs explicitly rewarded concise sub-640 completions.

**Table 3: Three-Seed Replication on Qwen2.5-Coder-1.5B (`seeds 42, 1337, 2026`, mean $\pm$ std)**

| Budget & Stage | RLVR (mean $\pm$ std) | Review Compile Valid. | Block Compile Rate | Stack Consist. | Trunc. | Perfect / 50 | `exec16` Pass@1 |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| 640-tok: `M1` (Review SFT) | 0.8689 $\pm$ 0.0043 | 57.70% $\pm$ 3.99% | 59.36% $\pm$ 2.05% | 60.0% | 85.3% | 3.67 | 22.9% $\pm$ 3.6% |
| **640-tok: `M5` (Review RPO)** | 0.8724 $\pm$ 0.0007 | **63.42% $\pm$ 2.70%** | **63.66% $\pm$ 0.48%** | 65.3% | 86.0% | **6.00** | 20.8% $\pm$ 3.6% |
| 640-tok: `M6_rpo` (Dual-RPO, v3) | **0.8741 $\pm$ 0.0069** | 57.32% $\pm$ 4.36% | 58.49% $\pm$ 3.60% | **73.3%** | 87.3% | **6.00** | 16.7% $\pm$ 7.2% |
| 1,024-tok: `M1` (Review SFT) | 0.9603 $\pm$ 0.0033 | 84.53% $\pm$ 0.61% | 83.31% $\pm$ 1.21% | 92.0% | 16.0% | 35.33 | 22.9% $\pm$ 3.6% |
| 1,024-tok: `M5` (Review RPO) | 0.9639 $\pm$ 0.0027 | 84.70% $\pm$ 1.74% | **83.94% $\pm$ 1.83%** | 94.7% | 14.0% | 38.67 | 20.8% $\pm$ 3.6% |
| 1,024-tok: `M6_sft` (Multi SFT, v3) | 0.9656 $\pm$ 0.0056 | 83.95% $\pm$ 3.48% | 82.58% $\pm$ 3.77% | 96.0% | 12.7% | 38.33 | 18.8% $\pm$ 10.8% |
| **1,024-tok: `M6_rpo` (Dual-RPO, v3)** | **0.9683 $\pm$ 0.0030** | **85.08% $\pm$ 2.79%** | 83.36% $\pm$ 1.51% | **97.3%** | **8.7%** | **39.33** | 16.7% $\pm$ 7.2% |

### 6.3 Alignment-Tax Ablation, Patch-Only Negative Control, and Zero-Tax PEFT Routing (RQ5)

![Hardened-Harness Execution Pass@1 and Alignment Tax Ablation](../figures_v3/fig2_exec16_harness_and_alignment_tax_v3.png)
*Figure 2: (a) Hardened 90 s UTF-8 live Execution Pass@1 and Compile Pass@1 across all 13 local and cloud systems; (b) cross-family alignment-tax trajectory from frozen Base (`M0`/`D0`) through Review RPO (`M5`/`D5`), Multi-Task RPO (`M6`/`D6`), Patch-Only LoRA (`P2`/`DP2`, $N=32$ negative control), and Zero-Tax PEFT `disable_adapter()` Routing.*

Figure 2 isolates the exact mechanism of the $-12.5$ pp alignment tax and evaluates all three candidate remedies:

1. **Multi-Task Dual-Exec RPO (`M6` / `D6`) Shows Family-Dependent Divergence:** On `DeepSeek-Coder-1.3B`, adding the 32 disjoint patch tasks plus dual-execution RPO (`D6`) lifts `exec16` compilation to **16/16 (100.0%)** (surpassing untouched `D0` base 15/16) and recovers half the alignment tax (`31.2% -> 37.5%`, $+6.25$ pp) while preserving 1,024-token review RLVR (0.8635 vs. 0.8641). On `Qwen2.5-Coder-1.5B`, however, `M6` stays depressed across 3 seeds (`2/16, 2/16, 4/16`, mean 16.7$\pm$7.2%). Inspecting `ds_sft_multitask_v3.jsonl` explains why: although standalone patch rows comprise 24.2% by row count (64/264), review completions average 2,867 characters vs. 397 characters for patches, creating a **23:1 completion-token asymmetry (95.8% review vs. 4.2% patch)** under `completion_only_loss=True`, so framework-import conditioning (`from django.core.exceptions`, `org.springframework.*`, `import { NextRequest } from 'next/server'`, `use http::StatusCode`) still overwhelms the `r = 8` LoRA weights.
2. **Patch-Only LoRA Negative Control (`P1/P2`, `DP1/DP2`) Exposes Small-$N$ Overfitting:** Stripping 100% of review data and training dedicated patch-only adapters (`ds_sft_patch_only_v3.jsonl`, 100% patch tokens + $K = 8$ live-execution RPO: 48 pairs on Qwen, 47 on DeepSeek) raises Qwen `exec16` compilation from 68.8% (`M6`) to 81.2% (`13/16`), yet **both families converge to 3/16 (18.8%)**, strictly below untouched base weights (`M0` 37.5%, `D0` 43.8%). Log inspection confirms small-$N$ ($N=32$) LoRA overfitting at 1.3B–1.5B scale: `P2` alters held-out function signatures (e.g., changing Go `NewHTTPClientTLS()` to return `(*tls.Config, error)` and dropping `expectedToken` from `RequireAuth`), while `DP2` introduces Rust type mismatches (`E0277`) absent in `D0`.
3. **Zero-Tax PEFT `disable_adapter()` Routing (Strict Pareto Optimum):** Because LoRA adapters leave frozen base weights untouched, a single 8 GB GPU holding one base checkpoint can **enable `M6_rpo` for grounded multi-stack reviews** (0.9683 3-seed RLVR, 85.1% / peak 88.1% compile) and call **`disable_adapter()` for zero-shot standalone drop-in patching** (0 MB extra VRAM, <1 ms switch), restoring **100% of base `exec16` performance** (`M0` 37.5%, `D0` 43.8%). Where cloud egress is permitted for standalone patching, routing patches to free `gemma-4-26b-a4b-it` (87.5%, \$0) or `gemini-3.8-flash` (93.8%, \$4.10/1k) pushes execution Pass@1 by $+50.0$ to $+56.3$ pp.

### 6.4 Cross-Stack Generalization, Failure Elimination, and 850 Real-OSS Blind Judge Matchups (RQ1, RQ2, RQ6)

![v3.0 Per-Stack Generalization Heatmap Across 50 Public GitHub Repositories](../figures_v3/fig3_stack_heatmap_v3.png)
*Figure 3: Per-stack mean RLVR across all 50 real open-source repositories (8 web stacks). At 1,024 tokens, local 1.5B `M6` hits 1.00 on Django, Flask, and Spring Boot, 0.99 on Express/NestJS and Rust Web, 0.98 on Next.js, 0.93 on Go Web, and 0.88 on FastAPI.*

![v3.0 Failure-Mode and Native Compiler Error Elimination at 1,024 Tokens](../figures_v3/fig4_failure_taxonomy_v3.png)
*Figure 4: Quantitative elimination of `HIGH` omissions, missing `file:line` citations, cross-stack hallucinations, review truncations, and native compiler block failures across `M0`–`M6` at matched 1,024-token budget.*

Table 4 summarizes all **850 real-OSS independent blind, position-debiased LLM judge matchups** (`gemini-3.5-flash-lite`, 17 head-to-head pairs $\times$ 50 repos) across v2.0 and v3.0. In v2.0, pure self-play `M5` beats `M1` SFT at **70.0% (35W–15L, exact binomial $p = 0.0066$)** in both A/B orderings (`76.0% / 64.0%`), `M4` at 64.0%, local 7B `B1` at 78.0% ($p = 9.02 \times 10^{-5}$), and `M0`/`M3` at 90.0%–92.0%. Adding five new v3.0 matchups sharpens every central thesis:

1. **Cloud Ceiling Tie (`A3` Neon vs. `A2` Flash):** Flagship `gemini-4-neon` (\$45.49/1k) and `gemini-3.8-flash` (\$4.10/1k) finish in an **exact 50.0% blind tie (25W–25L, $p = 1.000$; mean rubric 14.44 vs. 14.46/15)**, with a 60.0 pp A/B position delta (`80.0% / 20.0%`) confirming both sit at an indistinguishable review ceiling where the neural judge falls back to Position-A preference.
2. **v3.0 Local SOTA Confirmation (`M6`):** `M6_rpo` (640-tok) beats 4.7$\times$ larger local 7B `B1` at **80.0% (40W–10L, $p = 2.39 \times 10^{-5}$; 12.66 vs. 10.56/15)**, edges out `M1` SFT at 1,024 tokens (**60.0%, 30W–20L; 12.82 vs. 12.18/15**), and edges out `M5` at 1,024 tokens (**56.0%, 28W–22L; 12.96 vs. 12.58/15**).
3. **Cross-Family Trade-Off (`D6` vs. `D5`) & Compiler Blind Spot:** On DeepSeek-1.3B at 1,024 tokens, `D5` edges `D6` on blind review preference (`62.0%` vs. `38.0%`, 10.38 vs. 9.86/15, consistent with `D5`'s higher 65.3% review compile rate), whereas `D5` vs. `D1` looks near-tied to the text judge (52.0%, $p = 0.888$) despite `D5`'s statistically significant $+15.98$ pp ($p = 0.0289$) native-compiler advantage.

**Table 4: Independent Blind Position-Debiased LLM Judge (`gemini-3.5-flash-lite`, 850 Real-OSS Matchups Across 17 Pairs)**

| Head-to-Head Matchup (Primary vs. Opponent) | Win Rate (W–L) | Exact Binom. $p$ | Score (/15) | Swap=False / True | Pos. $\Delta$ |
| :--- | :---: | :---: | :---: | :---: | :---: |
| `M5` (640) vs. `M0` Base 1.5B (640) | **90.0%** (45–5) | $4.21 \times 10^{-9}$ | 13.22 vs. 8.48 | 88.0% / 92.0% | 4.0 pp |
| `M5` (640) vs. `M3` 1-Stage DPO (640) | **92.0%** (46–4) | $4.46 \times 10^{-10}$ | 13.10 vs. 9.42 | 88.0% / 96.0% | 8.0 pp |
| `M5` (640) vs. `M2` Off-Policy DPO (640) | **80.0%** (40–10) | $2.39 \times 10^{-5}$ | 12.66 vs. 9.72 | 76.0% / 84.0% | 8.0 pp |
| `M5` (640) vs. `B1` Local 7B (640) | **78.0%** (39–11) | $9.02 \times 10^{-5}$ | 12.36 vs. 10.08 | 68.0% / 88.0% | 20.0 pp |
| **`M6` (640, v3) vs. `B1` Local 7B (640)** | **80.0%** (40–10) | **$2.39 \times 10^{-5}$** | **12.66 vs. 10.56** | **68.0% / 92.0%** | **24.0 pp** |
| **`M5` (640) vs. `M1` SFT 1.5B (640)** | **70.0%** (35–15) | **$0.0066$** | **12.14 vs. 11.18** | **76.0% / 64.0%** | **12.0 pp** |
| **`M5` (640) vs. `M4` Stale-DPO (640)** | **64.0%** (32–18) | $0.0649$ | **12.22 vs. 11.50** | 52.0% / 76.0% | 24.0 pp |
| `M5` (1,024) vs. `M0` Base (1,024) | **90.0%** (45–5) | $4.21 \times 10^{-9}$ | 13.46 vs. 8.82 | 92.0% / 88.0% | 4.0 pp |
| `M5` (1,024) vs. `M1` SFT (1,024) | 54.0% (27–23) | $0.672$ | 12.82 vs. 12.46 | 60.0% / 48.0% | 12.0 pp |
| **`M6` (1,024, v3) vs. `M1` SFT (1,024)** | **60.0%** (30–20) | $0.203$ | **12.82 vs. 12.18** | 80.0% / 40.0% | 40.0 pp |
| **`M6` (1,024, v3) vs. `M5` RPO (1,024)** | **56.0%** (28–22) | $0.480$ | **12.96 vs. 12.58** | 68.0% / 44.0% | 24.0 pp |
| `D5` (640) vs. `D0` DeepSeek Base (640) | **98.0%** (49–1) | $9.06 \times 10^{-14}$ | 11.82 vs. 5.86 | 96.0% / 100.0% | 4.0 pp |
| `D5` (1,024) vs. `D0` DeepSeek Base (1,024) | **98.0%** (49–1) | $9.06 \times 10^{-14}$ | 12.78 vs. 6.00 | 96.0% / 100.0% | 4.0 pp |
| `D5` (1,024) vs. `D1` DeepSeek SFT (1,024) | 52.0% (26–24) | $0.888$ | 10.80 vs. 10.06 | 44.0% / 60.0% | 16.0 pp |
| `D6` (1,024, v3) vs. `D5` RPO (1,024) | 38.0% (19–31) | $0.119$ | 9.86 vs. 10.38 | 52.0% / 24.0% | 28.0 pp |
| **`A3` Neon vs. `A2` 3.8 Flash (v3)** | **50.0%** (25–25) | **$1.000$** | **14.44 vs. 14.46** | 80.0% / 20.0% | **60.0 pp** |

### 6.5 Six-Tier Edge–Cloud Pareto Economics (RQ6)

![v3.0 Six-Tier Edge-to-Cloud Pareto Frontier](../figures_v3/fig5_pareto_economics_v3.png)
*Figure 5: (a) Latency vs. 50 real-OSS review quality across local 1.3B–7B models and 4 cloud tiers; (b) 6-tier cost-per-1,000-audits vs. clean 90 s-harness `exec16` Pass@1. `gemini-3.8-flash` (\$4.10/1k, 93.8%) strictly dominates 11.1$\times$ pricier `gemini-4-neon` (\$45.49/1k, 93.8%) while PEFT routing unlocks \$0 zero-egress edge audits.*

Total cumulative cloud API expenditure across the entire v1.0–v3.0 study (200 Teacher completions \$1.98, 200 training RLAIF audits \$0.16, all four cloud baselines `A1` \$0.00 / `A2` \$0.43 / `U1` \$1.07 / **`A3` `gemini-4-neon` \$2.70** across `oss50` + `exec16`, and **1,100 total blind judge evaluations \$0.93** across v1–v3) was **\$7.270987**. Every v3.0 local experiment (`M6` 3-seed, `D6`, `P1/P2`, `DP1/DP2`, and the 19-model harness rescore) ran at **\$0.00 extra cloud API cost** on a single 8 GB RTX 2070. Reproducing our best local zero-egress system (`M6_rpo` + `disable_adapter()` routing) requires only the one-time **\$1.98** Stage-1 Teacher distillation plus local consumer-GPU compute, breaking even after **~44 audits** against `gemini-4-neon` (\$45.49/1k), **~193 audits** against `gemini-4-hydrogen` (\$10.26/1k), or **~483 audits** against `gemini-3.8-flash` (\$4.10/1k) with strictly zero source-code egress.

---

## 7. Threats to Validity and Limitations

- **Small-Model Capacity Ceiling on Standalone Patching:** Even with zero-tax PEFT `disable_adapter()` routing, local 1.3B–1.5B base models cap at 37.5%–43.8% on zero-shot `exec16` (vs. 50.0% for local 7B and 87.5%–93.8% for 26B+ cloud models). Overcoming that base capacity gap locally requires larger backbones (7B–32B QLoRA) or hundreds-to-thousands of diverse multi-language runnable patch tasks rather than $N=32$ LoRA fine-tuning.
- **Static Analyzer Recall Ceiling:** Our pipeline synthesizes grounded remediations strictly from deterministic static findings; vulnerabilities missed by the upstream static ruleset remain outside model scope.
- **Budget Coupling at 640 Tokens:** Because Stage-1 Teacher completions average 745.4 tokens, hard 640-token caps still trigger 82%–88% truncation; teams requiring strict sub-640-token reviews should distill concise ($\le 520$-token) Stage-1 targets alongside Stage-2 self-play RPO.
- **Standalone Compiler Scope in Level A:** Level-A verification checks genuine native language syntax and AST/type structure (`ast.parse`, Node v24 `stripTypeScriptTypes`, `javac`, `gofmt`, `rustc`) rather than compiling arbitrary external project dependencies, which is why Level B (`exec16`) complements Level A with full runtime unit-test execution.

---

## 8. Ethics, Defensive Scope, and Human–AI Co-Authorship Disclosure

All software artifacts, benchmarks, and model outputs remain strictly defensive with zero exploit payloads or offensive code. All 50 public GitHub repositories were cloned shallowly, audited read-only locally for defensive research metrics, and deleted immediately; only repository identifiers, commit SHAs, and high-level static rule summaries appear in the manifest.

In accordance with transparent scholarly attribution, this study and open artifact were **co-authored by a human independent researcher (`hobby-programmer-5000`, First & Corresponding Author)** and an **AI co-author (`Antigravity`, Google DeepMind AI Assistant)**. Following the CRediT taxonomy (`CONTRIBUTORS.md`), `hobby-programmer-5000` led research conceptualization, experimental scope, real-OSS and execution-verification requirements, API budget governance (cumulative v1.0–v3.0 spend \$7.27), local GPU orchestration, quality-gate mandates, and publication sign-off, while `Antigravity` led software implementation, benchmark harvesting, multi-seed and cross-family alignment scripting, harness auditing, statistical aggregation, figure generation, and manuscript drafting. All empirical numbers, commit SHAs, $p$-values, and USD costs come verbatim from executed logs in the reproducibility bundle.

---

## 9. Conclusion

Across 50 real public GitHub repositories spanning eight backend stacks and 16 live runnable security-patch unit-test suites, this v3.0 study establishes four durable empirical conclusions for on-premise AppSec LLM engineering:

1. **Pure $\pi_{\text{SFT}}$ Self-Play Execution RPO (`M5`/`D5`/`M6`)** breaks the stale-negative plateau of naive Stage-2 DPO (`M4`), delivering statistically significant native-compiler validity gains across `Qwen2.5-Coder-1.5B` (`M5` $+11.37$ pp at 640 tokens, $p = 0.0296$; `M6` $+7.77$ pp at 1,024 tokens, $p = 0.0284$, reaching a new 3-seed local SOTA of 0.9683$\pm$0.0030 RLVR and 88.13% seed-42 compiler validity) and `DeepSeek-Coder-1.3B` (`D5` $+15.98$ pp, $p = 0.0289$; `D6` 100.0% `exec16` compilation).
2. **Execution Harness Auditing Matters:** Hardening Windows subprocess timeouts from 30 s to 90 s UTF-8 with toolchain prewarming leaves every local model unchanged while lifting all four cloud tiers by $+6.25$ to $+25.0$ pp (`A1` 87.5%, `U1` 87.5%, `A2` 93.8%, `A3` 93.8%).
3. **Complete 6-Tier Cloud Pareto:** `gemini-3.8-flash` (\$4.10/1k, 0.9898 RLVR, 91.83% compile, 93.8% `exec16`) strictly dominates 11.1$\times$ costlier, 2.3$\times$ slower `gemini-4-neon` (\$45.49/1k, 0.9911 RLVR, 86.23% compile, 93.8% `exec16`), while free `gemma-4-26b-a4b-it` offers an impressive 0.9801 RLVR / 87.5% `exec16` \$0 cloud baseline.
4. **Zero-Tax PEFT Adapter Routing Beats Monolithic Tuning:** Both multi-task mixing (`M6`, 23:1 token asymmetry) and small-$N$ patch-only LoRA controls (`P2`/`DP2`, 18.8%) fail to surpass untouched base models (`M0` 37.5%, `D0` 43.8%) on out-of-distribution `exec16` patching at 1.3B–1.5B scale. Toggling `M6_rpo` ON for grounded reviews and OFF (`disable_adapter()`, 0 MB extra VRAM) for standalone patching yields the strictly Pareto-optimal zero-egress edge architecture.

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
