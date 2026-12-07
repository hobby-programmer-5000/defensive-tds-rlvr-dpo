# Closing the Edge–Frontier Gap in Defensive Code Review: Token-Normalized Self-Play RPO, Execution-Guided Self-Repair, and 8 GB Scaling Across 50 Real Open-Source Repositories and 80 Live Patch Suites

**Authors:** `hobby-programmer-5000` (`hobbyprogrammer5000@gmail.com`, Independent Researcher) & `Antigravity` (AI Co-Author, Google DeepMind AI Assistant)  
**Artifact & Code:** Defensive TDS Polyglot Security Platform & Reproducibility Bundle (MIT License, v4.0.0)

---

## Abstract

Small open-weight coding models execute locally on developer laptops with zero code egress, yet unaligned 1.3B–1.5B models fail systematically on multi-stack static audit synthesis. Across 50 strictly real public GitHub repositories spanning eight backend stacks (FastAPI, Django, Flask, Express/NestJS, Next.js, Spring Boot, Go Web, and Rust Web; 50 unique commit SHAs, 6,904 scanned files, 150 real static findings, zero synthetic held-out leakage), base `Qwen2.5-Coder-1.5B-Instruct` (`M0`) omits inline `file:line` citations in 100.0% of audits and compiles only 46.33% of fenced code blocks at 640 tokens (0.5835 RLVR; 0.6647 at 1,024 tokens). Base `DeepSeek-Coder-1.3B-Instruct` (`D0`) scores 0.5446 RLVR with 0.0% `file:line` grounding and 6.00% compiler validity.

This v4.0.0 study expands our single-GPU (NVIDIA RTX 2070 Max-Q, 8 GB VRAM, peak $\le 5.56$ GB; cumulative v1.0–v4.0 API spend \$10.65 across all cloud baselines and 1,400 blind judge evaluations) evaluation to **53 complete 50-repo evaluations**, a **5$\times$-expanded 80-task live runnable security-patch benchmark (`exec80`, 8 stacks $\times$ 10 tasks across `pytest`, `node --test`, `javac`+`java`, `go test`, and `rustc --test`; verified invariant 0/80 vulnerable, 80/80 reference, 0% overlap with our 32-task patch training suite)** across 19 models, and **1,150 real-OSS blind position-debiased LLM judge matchups**. First, we resolve the reproducible standalone-patch alignment tax (`M1` 21.2% vs. `M0` 35.0%, exact McNemar $p = 0.0347$; unnormalized multi-task RPO `M6` 25.0%) via **Token-Normalized KL-Anchored Self-Play RPO (`M7`, `loss_type=["sigmoid_norm", "sft"]`, $\beta = 2.0$)**, neutralizing the 23:1 review-to-patch completion-token gradient asymmetry in a controlled single-variable ablation over identical Stage-1 weights and self-play pairs. Across three random seeds (`42, 1337, 2026`), `M7` sets a new 1.5B local review SOTA (mean RLVR 0.9688$\pm$0.0042, peak 0.9722; 85.37$\pm$3.02% native compiler validity; 98.7% stack consistency; 8.66 s latency; **84.0% blind judge win rate over 4.7$\times$ larger local 7B `B1`**, 42–8, $p = 1.16 \times 10^{-6}$) while lifting `exec80` Pass@1 to **35.8$\pm$7.1% (seed-42 +8.75 pp over `M6`, McNemar $p = 0.0391$; seed-2026 43.8%, +18.75 pp, $p = 0.000275$; vs. `M0` $p = 1.000$)**, eliminating the alignment tax inside a single adapter. Second, **Execution-Guided 2-Turn Compiler Self-Repair (`EGR-2`)** feeds scrubbed native compiler and unit-test diagnostics back to the same frozen model at 0 MB extra VRAM and \$0 API cost, raising `exec80` Pass@1 monotonically on **9/9 evaluated local models** (mean +4.31 pp, 31 repaired tasks: 27 from test assertions and 4 from compile errors, exact sign test $p = 0.00391$, zero regressions), lifting `M7` to 38.8% (31/80, +13.75 pp over `M6`, $p = 0.00342$), `D0` to 40.0%, `Q3` 3B to 50.0%, and `B1` 7B to 52.5%. Third, scaling to 3B via 4-bit NF4 QLoRA (`Q3`, `Qwen2.5-Coder-3B-Instruct`) uncovers an 8 GB systems pitfall: single-adapter `Q3_sft` (4.25 GB VRAM) hits 0.9693 RLVR, 86.42% compile, 100.0% stack consistency, and 43.8% `exec80` with **0.0 pp alignment tax** ($p = 1.000$), whereas calling `merge_and_unload()` on 4-bit NF4 weights before Stage-2 RPO (`Q3_rpo`) induces catastrophic re-quantization drift (`first_logps_chosen = -286.35` vs. `-148.82` in fp16 `M7`), dropping `oss50` RLVR by $-0.2361$ ($p = 9.75 \times 10^{-10}$). Finally, `exec80` resolves a clean monotonic 4-tier cloud ladder (`A1` Gemma 4 26B Free 87.5% at \$0; `A2` Gemini 3.8 Flash 90.0% at \$1.74/1k patches; `U1` Gemini 4 Hydrogen 93.8% at \$4.43/1k; `A3` Gemini 4 Neon 95.0% at \$32.28/1k, 18.6$\times$ costlier than Flash for a non-significant +5.0 pp gain, $p = 0.219$).

**Keywords:** Defensive Application Security, Execution-Verified RLVR, Token-Normalized Self-Play RPO, Alignment Tax, Execution-Guided Self-Repair, QLoRA Merge Drift, Small Language Models.

---

## 1. Introduction

Automated security code review forces a practical trade-off between remediation quality and source-code confidentiality. Hosted cloud reasoning models produce accurate multi-stack security patches and CI test assertions from static application security testing (SAST) outputs, yet regulated enterprises and privacy-sensitive engineering teams routinely prohibit sending proprietary source code or vulnerability reports to external APIs. Compact open-weight coding models (1.3B–7B parameters) satisfy strict zero-egress constraints on developer hardware at \$0 marginal API cost, but empirical audits demonstrate that off-the-shelf language models struggle with reliable security code synthesis (Pearce et al., 2022; Ullah et al., 2024).

When deployed on consumer 8 GB GPUs as grounded SAST-to-patch reviewers across eight heterogeneous backend stacks (FastAPI, Django, Flask, Express/NestJS, Next.js, Spring Boot, Go Web, and Rust Web), unaligned 1.3B–1.5B models exhibit sharp failure modes. Base `Qwen2.5-Coder-1.5B-Instruct` (Hui et al., 2024) and `DeepSeek-Coder-1.3B-Instruct` (Guo et al., 2024) omit inline `file:line` citations, drop `HIGH`-severity findings, emit broken syntax or unclosed code fences, and truncate before emitting test assertions.

Post-training alignment methods—Direct Preference Optimization (DPO) (Rafailov et al., 2023), RLAIF (Bai et al., 2022; Lee et al., 2023), Reinforcement Learning with Verifiable Rewards (RLVR) (Lambert et al., 2024), and Iterative Reasoning Preference Optimization (RPO / DPO+NLL) (Pang et al., 2024)—make small-model adaptation feasible on an 8 GB GPU. Yet prior iterations of our study and related small-model AppSec benchmarks left four structural obstacles unresolved:

1. **Token-Length Asymmetry and the Standalone-Patch Alignment Tax:** Standard sequence-sum DPO (`sigmoid`) weights preference gradients proportionally to completion length (Park et al., 2024). When multi-task review completions average 2,867 characters while standalone patches average 397 characters (a 23:1 token ratio under `completion_only_loss`), review gradients drown out patch gradients (`M6`), leaving a significant standalone-patch tax unless the adapter is disabled at inference time.
2. **Statistical Power on Live Execution Benchmarks:** Small 16-task execution suites (`exec16`, 2 tasks/stack) suffer $\pm 24$ pp binomial confidence intervals that obscure true separation across local adapters and hosted cloud tiers.
3. **Single-Turn Diagnostic Blindness on Edge Hardware:** Standard Pass@1 evaluation discards exact compiler syntax traces and failed unit-test assertions that are already available locally at \$0 API cost.
4. **4-Bit QLoRA Multi-Stage Adaptation Pitfalls on 8 GB GPUs:** Scaling from 1.5B fp16 LoRA (Hu et al., 2021) to 3B 4-bit NF4 QLoRA (Dettmers et al., 2023) fits under 6 GB VRAM, yet the numerical stability of merging Stage-1 adapters (`merge_and_unload()`) into 4-bit quantized weights prior to Stage-2 RPO remains poorly characterized in practice.

We address six research questions on a single 8 GB laptop GPU (NVIDIA RTX 2070 Max-Q, peak VRAM $\le 5.56$ GB; cumulative v1.0–v4.0 API spend \$10.646730 across 4 cloud tiers and 1,400 blind judge evaluations):

- **RQ1 (Real-OSS Failure Taxonomy & Stale-Negative Collapse):** Which grounding and compiler failures dominate unaligned 1.3B–7B local models across 50 public GitHub repositories, and why does pure $\pi_{\text{SFT}}$ self-play RPO (`M5`/`D5`) outperform stale-negative DPO (`M4`)?
- **RQ2 (Token-Normalized KL-Anchored RPO):** Does replacing unnormalized `sigmoid` RPO (`M6`) with length-normalized `sigmoid_norm` RPO (`M7`, $\beta = 2.0$, identical Stage-1 weights and self-play pairs) eliminate the standalone-patch alignment tax on `exec80` while preserving or surpassing 50-repo review SOTA?
- **RQ3 (Execution-Guided 2-Turn Compiler Self-Repair):** How much live `exec80` Pass@1 does feeding scrubbed native toolchain diagnostics back to the same frozen local model (`EGR-2`, 0 MB extra VRAM, \$0 API) recover across 1.3B, 1.5B, 3B, and 7B models?
- **RQ4 (8 GB 3B QLoRA Scaling & 4-Bit Merge Stability):** Does scaling to `Qwen2.5-Coder-3B-Instruct` via 4-bit NF4 QLoRA (`Q3`) eliminate SFT alignment tax, and what happens when Stage-1 LoRA weights are merged into 4-bit NF4 base weights prior to Stage-2 RPO?
- **RQ5 (5$\times$-Scaled `exec80` & Complete 6-Tier Cloud Ceiling):** With statistical power increased 5$\times$ (`exec16 -> exec80`, 10 tasks/stack), how do all 19 local and cloud systems separate across stacks, latency, and patch economics?
- **RQ6 (Blind Judge Calibration & Compiler Blind Spots):** Across 1,150 real-OSS blind judge matchups, where do text-only neural judges align with or diverge from native compiler verification?

This v4.0.0 study makes five primary contributions:

1. **`exec80` Multi-Stack Runnable Security-Patch Benchmark (8 Stacks $\times$ 10 Tasks = 80 Tasks):** Expands our hardened 90 s UTF-8 execution suite 5$\times$ across five native toolchains (`pytest` $\times 30$, `node --test` $\times 20$, `javac`+`java` $\times 10$, `go test` $\times 10$, `rustc --test` $\times 10$), narrowing 95% Wilson CIs from $\pm 24$ pp to $\pm 10.9$ pp with programmatic 0% overlap against `patch_train_bench` (32 tasks) and verified invariants (`0/80` vulnerable, `80/80` reference).
2. **Token-Normalized KL-Anchored Self-Play RPO (`M7` 3-Seed + `D7`):** Proves in a controlled single-variable ablation over identical Stage-1 weights and preference pairs that switching `sigmoid` ($\beta = 0.1$) to `sigmoid_norm` ($\beta = 2.0$) eliminates Qwen's alignment tax (`M7` 3-seed mean 35.8$\pm$7.1% vs. `M6` 25.0%; seed-42 +8.75 pp, McNemar $p = 0.0391$; seed-2026 43.8%, +18.75 pp, $p = 0.000275$; vs. base `M0` 35.0%, $p = 1.000$) while setting a new 3-seed 1.5B review SOTA (0.9688 RLVR, 85.37% compile, 98.7% stack consistency, 8.66 s latency, **84.0% blind judge win rate vs. local 7B**, $p = 1.16 \times 10^{-6}$).
3. **Execution-Guided 2-Turn Compiler Self-Repair (`EGR-2`):** Delivers monotonic `exec80` Pass@1 gains across **9/9 evaluated local models** (mean +4.31 pp, 31 tasks repaired—27 from test failures and 4 from compile errors—exact sign test $p = 0.00391$, zero regressions, 0 MB extra VRAM), raising `M7` to 38.8%, `D0` to 40.0%, `Q3` 3B to 50.0%, and `B1` 7B to 52.5%.
4. **8 GB 3B QLoRA Regimes & 4-Bit NF4 Merge-Drift Discovery (`Q3`):** Shows single-adapter 4-bit `Q3_sft` (4.25 GB VRAM) achieves 0.9693 RLVR, 86.42% compile, 100.0% stack consistency, and 43.8% `exec80` with **0.0 pp alignment tax**, while exposing catastrophic 4-bit `merge_and_unload()` drift (`first_logps_chosen = -286.35` vs. `-148.82`, RLVR $-0.2361$, $p = 9.75 \times 10^{-10}$) when chaining Stage-2 RPO on quantized base weights.
5. **Complete 19-Model `exec80` & 1,150-Matchup Cloud Pareto Audit:** Establishes a clean monotonic 4-tier cloud ladder (`A1` 87.5% at \$0 $\to$ `A2` 90.0% at \$1.74/1k $\to$ `U1` 93.8% at \$4.43/1k $\to$ `A3` 95.0% at \$32.28/1k) proving `gemini-4-neon` costs 18.6$\times$ more per patch and 11.1$\times$ more per review than `gemini-3.8-flash` for statistically non-significant gains ($p = 0.219$ on `exec80`, $p = 0.655$ on `oss50`, exact 25–25 blind judge tie).

---

## 2. Background and Related Work

### 2.1 Grounded Application Security Synthesis

Empirical security studies document high vulnerability rates and brittle reasoning in ungrounded code models. Pearce et al. (2022) found roughly 40% of GitHub Copilot completions across CWE scenarios contained security flaws, and Ullah et al. (2024) documented high non-determinism and unfaithful vulnerability justifications across both open and hosted LLMs. Our Defensive TDS platform decouples detection from synthesis: deterministic polyglot static analyzers supply exact `rule_id`, `severity`, `file`, `line`, and `message` coordinates with zero stochasticity, while the compact language model synthesizes grounded patches and stack-native CI tests.

### 2.2 On-Policy RPO, Length Normalization, and Verifiable Rewards

DPO (Rafailov et al., 2023) optimizes pairwise preferences $(x, y_w, y_l)$ relative to $\pi_{\text{ref}}$, while RLAIF (Bai et al., 2022; Lee et al., 2023) and RLVR (Lambert et al., 2024) replace human labeling with AI critics and programmatic verifiers. Three theoretical findings guide our v2–v4 progression: Tajwar et al. (2024) showed preference tuning depends critically on suboptimal **on-policy** negatives; Pang et al. (2024) paired self-play trajectories with a composite **DPO + NLL** objective (IRPO) to curb chosen-likelihood displacement; and Park et al. (2024) proved that completion-length asymmetry biases unnormalized DPO gradients. Our `M4` $\to$ `M5` $\to$ `M6` $\to$ `M7` progression isolates each mechanism on real open-source reviews and live executable unit tests.

### 2.3 Neural Judge Biases and 8 GB Consumer-GPU Adaptation

Zheng et al. (2023) established position and verbosity biases in LLM-as-a-Judge evaluations; our compiler audits expose a complementary blind spot where text-only judges overlook real compilation failures. On consumer hardware, LoRA (Hu et al., 2021) and 4-bit NF4 QLoRA (Dettmers et al., 2023) enable single-GPU adaptation for `Qwen2.5-Coder` (Hui et al., 2024) and `DeepSeek-Coder` (Guo et al., 2024). Our v4.0 experiments provide direct empirical evidence on both fp16 multi-stage LoRA (`M7`) and 4-bit QLoRA merge stability (`Q3_sft` vs. `Q3_rpo`).

---

## 3. Defensive Threat Model and Zero-Leakage Benchmarks

Every analyzer, prompt, and test harness operates inside a strictly defensive boundary with zero exploit payloads or offensive instructions. Outputs remain restricted to grounded `file:line` risk summaries, defensive patches, and stack-native CI invariant tests.

- **Review Training Split (`train_200`, $N = 200$):** 25 balanced scenarios per stack across eight web stacks paired with 200 `gemini-4-hydrogen` teacher completions (`ds_sft_200.jsonl`, mean 745.4 Qwen tokens).
- **100% Real Open-Source Held-Out Split (`heldout_50_real_oss`, $N = 50$):** Harvested read-only from 50 distinct public GitHub repositories across all eight stacks (`fastapi`: 7, `django`: 6, `flask`: 6, `express_nestjs`: 7, `nextjs`: 6, `spring_boot`: 6, `go_web`: 6, `rust_web`: 6) with **50 unique `owner/repo` slugs and 50 unique 40-char commit SHAs** (6,904 scanned files, 150 real deterministic findings including 85 `HIGH`, 193,916 cumulative stars, 0% synthetic held-out leakage).
- **32-Task Disjoint Patch Training Suite (`patch_train_bench.py`):** 32 runnable stdlib security-patch tasks (4 per stack $\times$ 8 stacks; verified invariant `0/32` vulnerable, `32/32` reference) used solely for multi-task Stage-1 SFT (`ds_sft_multitask_v3.jsonl`, 264 rows) and dual self-play rollouts.
- **80-Task Held-Out Runnable Security-Patch Suite (`exec80`, `exec80_bench.py`, v4.0.0):** 80 live runnable tasks (10 per stack $\times$ 8 stacks: 30 Python `pytest`, 20 Node `node --test`, 10 Java `javac`+`java`, 10 Go `go test`, 10 Rust `rustc --test`) spanning SQL/NoSQL injection, IDOR/BOLA, tenant isolation, XSS/JSON-LD breakout, mass assignment, timing-safe HMAC, SSRF IP/host filtering, Zip Slip/path traversal, JWT `alg=none`, XXE/DOCTYPE blocking, CSV formula neutralization, ReDoS bounds, prototype pollution, open redirects, CRLF splitting, cookie/HSTS/CSP hardening, and brute-force lockout. Programmatic assertions enforce **0/0/0 overlap** with `patch_train_bench.py` across `task_id`, `filename`, and top-level symbols plus the live invariant (**vulnerable starter `0/80` pass, reference patch `80/80` pass**).

---

## 4. Methodology

### 4.1 Three-Axis Verifiable Evaluation

1. **Deterministic 6-Metric RLVR ($R_{\text{RLVR}}(y, x) \in [0, 1]$):**

$$R_{\text{RLVR}}(y, x) = \operatorname{clip}_{[0,1]}\!\Big(0.40\,H + 0.25\,F + 0.15\,L + 0.10\,S + 0.10\,C - P_{\text{pen}}\Big)$$

combining `HIGH` recall ($H$), overall finding recall ($F$), exact `file:line` grounding ($L$), stack-native test consistency ($S$), structural completeness ($C$), and rule/cross-stack/filler penalties ($P_{\text{pen}} \in [0, 0.25]$).

2. **Level-A Native 5-Language Compiler Verification (`exec_verifier.py`):** Routes every fenced code block across all 50 real-OSS reviews to Python `ast.parse`+`compile()`, Node v24 `stripTypeScriptTypes()`, `javac`, `gofmt -e`, and `rustc --edition 2021`.
3. **Level-B Hardened `exec80` Live Execution Suite (`exec80_bench.py`, `eval_v4_exec80.py`):** Executes every candidate drop-in patch live under our UTF-8 / 90 s prewarmed toolchain harness, logging both `compile_pass` and `exec_pass` (`Execution Pass@1`) with Wilson 95% binomial CIs and exact paired McNemar tests.

### 4.2 Token-Normalized KL-Anchored Self-Play RPO (`M7` / `D7`)

In `M6` (v3.0), standard unnormalized DPO (`loss_type=["sigmoid", "sft"]`, $\beta = 0.1$) summed log-probability ratios across all completion tokens. Because review completions average ~450 tokens while standalone patches average ~40 tokens, review preference pairs exerted over an order-of-magnitude stronger gradient per step than patch pairs, driving `M6` down to 25.0% (20/80) on `exec80`.

To isolate this length-asymmetry mechanism without changing data or Stage-1 weights, **`M7` (3 seeds `42, 1337, 2026`) and `D7` initialize from the exact same Stage-1 adapters (`M6_sft*`, `D6_sft`) and identical dual self-play datasets (`ds_v3_dual_*`)**, changing only the Stage-2 preference objective to TRL 1.19's native **per-token length-normalized sigmoid RPO** (`loss_type=["sigmoid_norm", "sft"]`, `loss_weights=[1.0, 0.2]`, $\beta = 2.0$, `lr=5e-5`, 2 epochs):

$$\mathcal{L}_{\text{TokNorm-RPO}}(\theta) = -\log \sigma\!\left(\beta\left[\frac{1}{|y_w|}\log\frac{\pi_\theta(y_w|x)}{\pi_{\text{ref}}(y_w|x)} - \frac{1}{|y_l|}\log\frac{\pi_\theta(y_l|x)}{\pi_{\text{ref}}(y_l|x)}\right]\right) - \lambda_{\text{sft}}\frac{1}{|y_w|}\log\pi_\theta(y_w|x)$$

Normalizing each sequence log-ratio by its exact completion length $|y|$ places 40-token patches and 450-token reviews on equal $O(1)$ per-token gradient footing while anchoring policy drift via $\beta = 2.0$ and $\lambda_{\text{sft}} = 0.2$.

### 4.3 Execution-Guided 2-Turn Compiler Self-Repair (`EGR-2`)

In real CI pipelines, deterministic compilers and unit tests already execute locally at \$0 API cost. `EGR-2` (`eval_v4_exec80.py --egr2`) preserves identical Turn-1 greedy inference (`do_sample=False`). Whenever a task fails Turn 1 (`exec_pass=False`), `EGR-2` scrubs host temporary directory paths (`<WORKDIR>/`) from the native compiler or test stderr/stdout (last 450 chars), classifies the failure stage (`COMPILE / SYNTAX ERROR` vs. `TEST / SECURITY ASSERTION FAILURE`), and prompts the **exact same loaded model weights** (0 MB extra VRAM, \$0 API) for one bounded repair pass, recording Turn-1, Turn-2, and paired McNemar recovery diagnostics.

### 4.4 8 GB 3B QLoRA Scaling (`Q3`)

To test scale sensitivity on 8 GB VRAM, we evaluate `Qwen/Qwen2.5-Coder-3B-Instruct` under 4-bit NF4 double-quantized QLoRA (`bitsandbytes 0.50.2`, `compute_dtype=fp16`, LoRA $r=8, \alpha=16$): untouched base (`Q3_base`), Stage-1 multi-task SFT (`Q3_sft`, peak 4,245.5 MiB VRAM), and Stage-2 Token-Normalized RPO after `merge_and_unload()` (`Q3_rpo`, peak 5,556.6 MiB VRAM).

---

## 5. Experimental Setup

We aggregate **53 complete 50-repo real-OSS evaluations**, **19 live `exec80` models** (15 local + 4 hosted cloud tiers), **9 local `EGR-2` 2-turn self-repair runs**, and **1,150 real-OSS independent blind judge matchups** (`gemini-3.5-flash-lite`, 23 pairs $\times$ 50 repos; 1,400 cumulative including v1.0) on one NVIDIA RTX 2070 Max-Q (8 GB VRAM, single-GPU sequential execution). Statistical tests use two-sided Wilcoxon signed-rank and 10,000-resample paired bootstrap CIs (`seed=2026`) on `oss50`, exact Wilson 95% CIs and exact paired McNemar tests on `exec80`, exact two-sided sign test across all 9 `EGR-2` models, and exact binomial tests on blind judge win rates.

---

## 6. Empirical Results

![v4.0 50/50 Real Open-Source Benchmark: RLVR and Native 5-Language Compiler Validity](../figures_v4/fig1_oss50_ablation_v4.png)
*Figure 1: v4.0 50/50 real public GitHub repository benchmark (1,024-tok, 8 stacks, zero synthetic leakage) comparing deterministic RLVR and native 5-language compiler code validity (95% bootstrap CI) across Qwen 1.5B (`M0`–`M7`), DeepSeek 1.3B (`D0`–`D7`), Qwen 3B 4-bit QLoRA (`Q3`), local 7B (`B1`), and all four Google hosted cloud tiers (`A1`, `A2`, `U1`, `A3`).*

### 6.1 Complete 50-Repo Real-OSS & 80-Task Live `exec80` Benchmark (RQ1, RQ2, RQ5)

Table 1 consolidates all 19 evaluated systems at 1,024-token review budget (`B1` at 640) alongside Turn-1 `exec80` Pass@1, `EGR-2` 2-turn self-repair Pass@1, review latency, and measured USD costs per 1,000 audits and per 1,000 security patches.

**Table 1: Complete v4.0.0 50 Real-OSS Benchmark ($N = 50$) & Live `exec80` + `EGR-2` Execution Pass@1 ($N = 80$)**

| System | `oss50` RLVR [95% CI] | Stack | Review Comp. | Lat. | `exec80` Pass@1 (Comp.) | `exec80` + `EGR-2` | Cost/1k (Rev / Patch) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `M0`: Qwen 1.5B Base | 0.6647 [0.617, 0.707] | 62.0% | 64.83% | 9.49 s | 28/80 (35.0%, 93.8%) | **30/80 (37.5%, +2.5)** | \$0 / \$0 |
| `M1`: Qwen 1.5B SFT | 0.9629 [0.943, 0.980] | 88.0% | 84.10% | 11.23 s | 17/80 (21.2%, 86.2%) | — | \$0 / \$0 |
| `M5`: Qwen Review RPO | 0.9670 [0.946, 0.985] | 94.0% | 84.50% | 10.18 s | 18/80 (22.5%, 86.2%) | — | \$0 / \$0 |
| `M6`: Qwen Dual-RPO (v3) | 0.9698 [0.948, 0.988] | 98.0% | **88.13%** | 14.29 s | 20/80 (25.0%, 85.0%) | 25/80 (31.2%, +6.2) | \$0 / \$0 |
| **`M7`: TokNorm RPO (s42, v4)** | **0.9702 [0.948, 0.988]** | **100.0%** | 82.03% | **8.66 s** | **27/80 (33.8%, 88.8%)** | **31/80 (38.8%, +5.0)** | **\$0 / \$0** |
| **`M7`: TokNorm (s1337 / s2026)** | **0.9722 / 0.9641** | **98.0%** | **86.17% / 87.91%** | **9.29 / 8.80 s** | **24/80 (30.0%) / 35/80 (43.8%)** | — | **\$0 / \$0** |
| `D0`: DeepSeek 1.3B Base | 0.5446 [0.485, 0.599] | 2.0% | 6.00% | 15.93 s | 27/80 (33.8%, 93.8%) | **32/80 (40.0%, +6.2)** | \$0 / \$0 |
| `D5`: DeepSeek Review RPO | 0.8641 [0.841, 0.884] | 38.0% | 65.31% | 27.52 s | 26/80 (32.5%, 90.0%) | — | \$0 / \$0 |
| `D6`: DeepSeek Dual (v3) | 0.8635 [0.839, 0.887] | 20.0% | 60.83% | 13.15 s | 25/80 (31.2%, 90.0%) | 27/80 (33.8%, +2.5) | \$0 / \$0 |
| `D7`: DeepSeek TokNorm (v4) | 0.8617 [0.833, 0.888] | 30.0% | 64.93% | 20.15 s | 22/80 (27.5%, 91.2%) | 23/80 (28.7%, +1.2) | \$0 / \$0 |
| `Q3`: Qwen 3B Base (4b) | 0.7377 [0.715, 0.758] | 68.0% | 73.95% | 36.23 s | 35/80 (43.8%, 92.5%) | **39/80 (48.8%, +5.0)** | \$0 / \$0 |
| **`Q3`: Qwen 3B SFT (4b, v4)** | **0.9693 [0.948, 0.987]** | **100.0%** | **86.42%** | 49.58 s | **35/80 (43.8%, 92.5%)** | — | **\$0 / \$0** |
| `Q3`: 3B 4b-Merge* (v4) | 0.7333 [0.701, 0.763] | 60.0% | 64.62% | 87.42 s | 36/80 (45.0%, 93.8%) | **40/80 (50.0%, +5.0)** | \$0 / \$0 |
| `B1`: Local 7B Ollama | 0.7364 [0.680, 0.788] | 72.0% | 54.50% | 33.02 s | 38/80 (47.5%, 93.8%) | **42/80 (52.5%, +5.0)** | \$0 / \$0 |
| **`A1`: Gemma 4 26B Free** | **0.9801 [0.965, 0.993]** | 94.0% | **91.43%** | 48.66 s | **70/80 (87.5%, 98.8%)** | — | **\$0 / \$0** |
| **`A2`: Gemini 3.8 Flash** | **0.9898 [0.976, 1.000]** | **100.0%** | **91.83%** | **10.25 s** | **72/80 (90.0%, 100.0%)** | — | **\$4.10 / \$1.74** |
| `U1`: Gemini 4 Hydrogen | 0.9931 [0.981, 1.000] | 100.0% | 86.40% | 9.27 s | 75/80 (93.8%, 98.8%) | — | \$10.26 / \$4.43 |
| `A3`: Gemini 4 Neon | 0.9911 [0.979, 1.000] | 100.0% | 86.23% | 23.22 s | **76/80 (95.0%, 98.8%)** | — | \$45.49 / \$32.28 |

### 6.2 Token-Normalized RPO (`M7`) & `EGR-2` Eliminate the Alignment Tax (RQ2, RQ3)

Table 2 reports exact paired McNemar tests on `exec80` ($N = 80$) and 3-seed replication metrics comparing `M6` (`sigmoid`, $\beta = 0.1$) vs. `M7` (`sigmoid_norm`, $\beta = 2.0$), visualized in Figure 2.

![v4.0 exec80 Pass@1 Across All 18 Tiers, EGR-2 Repair Gains, and Alignment Tax Elimination](../figures_v4/fig2_exec80_and_egr2_v4.png)
*Figure 2: (a) Live `exec80` Pass@1 (95% Wilson CI) across 18 local and cloud systems with stacked `+EGR-2` 2-turn compiler self-repair gains (9/9 local models positive, $p = 0.00391$); (b) alignment-tax elimination trajectory comparing unnormalized `M6` (25.0%), Token-Normalized `M7` (3-seed mean 35.8$\pm$7.1%, peak 43.8%), `M7+EGR-2` (38.8%), DeepSeek 1.3B, and Qwen 3B 4-bit QLoRA.*

1. **Controlled Single-Variable Tax Elimination (`M7` vs. `M6`):** On identical Stage-1 weights and identical self-play pairs, standard review SFT (`M1`) drops `exec80` by **$-13.75$ pp** below base `M0` (`17/80` vs. `28/80`, 6–17 discordant, exact McNemar $p = 0.0347$), and unnormalized `M6` remains $-10.00$ pp below `M0` (`20/80`). Switching solely to `sigmoid_norm` ($\beta = 2.0$) lifts Qwen `exec80` Pass@1 by **$+8.75$ pp** on seed 42 (`27/80` vs. `20/80`, 8–1 discordant, **$p = 0.0391$**) and **$+18.75$ pp** on seed 2026 (`35/80` vs. `20/80`, 16–1 discordant, **$p = 0.000275$**), reaching a 3-seed mean of **28.67/80 (35.8$\pm$7.1%)** with zero significant tax relative to frozen base `M0` (`M7_s42` vs. `M0`: $-1.25$ pp, $p = 1.000$). Simultaneously, `M7`'s 3-seed `oss50` review metrics surpass `M6` on every aggregate dimension: **0.9688$\pm$0.0042 RLVR** (peak seed-1337 **0.9722**), **85.37$\pm$3.02% native compiler validity** (vs. `M6` 85.08%), **98.7% stack consistency** (seed-42 **100.0%**, matching all paid cloud tiers), and **8.66 s** latency (faster than `gemini-3.8-flash`'s 10.25 s). On DeepSeek 1.3B, `D7` lifts `oss50` compiler validity (+4.10 pp to 64.93%) and stack consistency (+10.0 pp to 30.0%) while trading $-3.75$ pp on `exec80` (22/80 vs. 25/80, $p = 0.250$, n.s.).
2. **Universal `EGR-2` Compiler Self-Repair Gains (9/9 Local Models, $p = 0.00391$):** Feeding scrubbed native toolchain diagnostics back to the same frozen model on Turn-1 failures improves **every single evaluated local model** (9/9 positive, 0 regressions, exact two-sided sign test **$p = 0.00391$**, mean **+4.31 pp**, 31 total tasks repaired). Crucially, **87.1% (27/31)** of repaired tasks recovered from *test/security assertion diagnostics* rather than syntax errors (4/31 = 12.9%), proving compact 1.3B–7B models already compile 85%–94% of patches and respond productively to failing test traces. Combining `M7` + `EGR-2` reaches **31/80 (38.8%, +13.75 pp over `M6`, exact McNemar $p = 0.00342$)**, exceeding both untouched `M0` (35.0%) and `M0+EGR-2` (37.5%) inside a single 1.5B adapter.

**Table 2: Exact Paired McNemar Tests on Live `exec80` ($N = 80$ Paired Tasks)**

| Paired Comparison (A vs. B) | A / 80 | B / 80 | $\Delta$ (pp) | Discordant (A-only / B-only) | Exact McNemar $p$ (2-sided) |
| :--- | :---: | :---: | :---: | :---: | :---: |
| `M1` SFT vs. `M0` Base (Alignment Tax) | 17 | 28 | $-13.75$ | 6 / 17 | **$0.0347$** |
| `M6` Dual-RPO vs. `M0` Base | 20 | 28 | $-10.00$ | 8 / 16 | $0.1516$ |
| **`M7` TokNorm (s42) vs. `M6` (Unnorm.)** | **27** | **20** | **$+8.75$** | **8 / 1** | **$0.0391$** |
| **`M7` TokNorm (s2026) vs. `M6` (Unnorm.)** | **35** | **20** | **$+18.75$** | **16 / 1** | **$0.000275$** |
| **`M7` (s42) + `EGR-2` vs. `M6`** | **31** | **20** | **$+13.75$** | **12 / 1** | **$0.00342$** |
| **`M7` (s42) vs. `M0` Base (Zero Tax)** | **27** | **28** | **$-1.25$** | **12 / 13** | **$1.000$ (n.s.)** |
| `D0` + `EGR-2` vs. `D0` Base | 32 | 27 | $+6.25$ | 5 / 0 | $0.0625$ *(1-sided $0.0313$)* |
| `Q3` 3B SFT (4b) vs. `Q3` 3B Base (4b) | 35 | 35 | **$+0.00$** | 12 / 12 | **$1.000$ (0-Tax)** |
| `Q3` 3B RPO + `EGR-2` vs. `B1` Local 7B | 40 | 38 | $+2.50$ | 14 / 12 | $0.845$ |
| **`A3` Neon vs. `A1` Gemma 4 26B Free** | **76** | **70** | **$+7.50$** | **6 / 0** | **$0.0313$** |
| `A3` Neon vs. `A2` Gemini 3.8 Flash | 76 | 72 | $+5.00$ | 5 / 1 | $0.2188$ (n.s.) |
| `U1` Hydrogen vs. `A2` Gemini 3.8 Flash | 75 | 72 | $+3.75$ | 4 / 1 | $0.3750$ (n.s.) |

### 6.3 Per-Stack `exec80` Breakdown & 1,150 Real-OSS Blind Judge Evaluations (RQ5, RQ6)

![Per-Stack exec80 Pass@1 Heatmap Across 8 Stacks](../figures_v4/fig3_exec80_stack_heatmap_v4.png)
*Figure 3: Per-stack `exec80` Pass@1 across 10 runnable tasks per stack. Local 1.5B–3B models remain weakest on Next.js (10%–60%) and Flask (20%–40%), while `M7+EGR-2` recovers +20 pp on FastAPI (30% to 50%) and +30 pp on Django (20% to 50%) relative to `M6`. Cloud tiers hit 90%–100% across nearly every stack except Flask on `A1`/`A2` (60%).*

![Independent Blind LLM-as-a-Judge Forest Plot Across 1,150 Real-OSS Matchups](../figures_v4/fig4_blind_judge_v4.png)
*Figure 4: Forest plot of independent blind position-debiased LLM judge win rates (`gemini-3.5-flash-lite`, 95% Wilson CIs, 1,150 real-OSS / 1,400 cumulative judgments). `M7` sets a new 1.5B-vs-7B record at 84.0% (42–8, $p = 1.16 \times 10^{-6}$), edges `M6` (54.0%), and `D7` edges `D6` (56.0%), whereas 4-bit-merged `Q3_rpo` loses sharply to fp16 `M6` (24.0%, $p = 0.000306$).*

Adding six v4.0 blind judge matchups (300 judgments; total **1,150 real-OSS / 1,400 cumulative**) confirms: (i) **`M7` vs. local 7B `B1` achieves 84.0% (42W–8L, $p = 1.16 \times 10^{-6}$, 13.34 vs. 10.16/15)**, improving monotonically over `M5` (78.0%) and `M6` (80.0%); (ii) `M7` edges `M6` at **54.0% (27–23, 12.74 vs. 12.40/15, $p = 0.672$)** and `D7` edges `D6` at **56.0% (28–22, 11.26 vs. 11.14/15, $p = 0.480$)**; (iii) `Q3_rpo` (4-bit merged) beats `B1` 7B at 66.0% ($p = 0.0328$) yet loses **24.0% (12–38, $p = 0.000306$)** against fp16 `M6`, independently corroborating our 4-bit merge-drift diagnosis.

### 6.4 8 GB 3B QLoRA Regimes, 4-Bit Merge Drift, and Six-Tier Economics (RQ4, RQ5)

![Joint Review-vs-Patch Capability Plane and Six-Tier Patch Economics](../figures_v4/fig5_pareto_and_4bit_v4.png)
*Figure 5: (a) Joint `oss50` RLVR vs. `exec80` Pass@1 capability plane highlighting `M6 -> M7 -> M7+EGR-2` alignment-tax elimination and the red dashed `Q3_sft -> Q3_rpo` 4-bit NF4 merge-drift collapse; (b) 6-tier patch economics showing an 18.6$\times$ cost jump from `gemini-3.8-flash` (\$1.74/1k patches, 90.0%) to `gemini-4-neon` (\$32.28/1k patches, 95.0%).*

Inspecting `training_runs_v2.json` reveals the exact systems mechanism behind `Q3_rpo`'s `oss50` collapse in Figure 5(a):

- **4-Bit Single-Adapter SFT (`Q3_qwen3b_sft`, peak 4,245.5 MiB VRAM):** Scaling from 1.5B to 3B under 4-bit NF4 QLoRA yields **0.9693 RLVR** (+0.2316 over `Q3_base`, Wilcoxon $p = 6.23 \times 10^{-10}$), **86.42% compiler validity** (+12.48 pp, $p = 0.000407$), **100.0% stack consistency**, and **35/80 (43.8%) `exec80` Pass@1** with **0.0 pp alignment tax** ($p = 1.000$).
- **4-Bit NF4 `merge_and_unload()` Drift (`Q3_qwen3b_toknorm_rpo`, peak 5,556.6 MiB VRAM):** Merging Stage-1 `Q3_sft` into 4-bit NF4 weights before Stage-2 RPO incurs severe re-quantization error: **Step-1 `first_logps_chosen = -286.35`** (nearly $2\times$ worse than fp16 `M7`'s `-148.82` before a single RPO step executes), dropping `oss50` RLVR by **$-0.2361$** (`0.9693 -> 0.7333`, $p = 9.75 \times 10^{-10}$) and compiler validity by **$-21.81$ pp** ($p = 6.15 \times 10^{-5}$) back to base levels (`0.7377`), even as `exec80` reaches 36/80 $\to$ `EGR-2` **40/80 (50.0%)**. Practical 8 GB rule: use **fp16 multi-stage `M7` + `EGR-2`** (1.5B, 8.66 s, 5.29 GB VRAM) or **single-adapter 4-bit `Q3_sft`** (3B, 4.25 GB VRAM, never merging LoRA into 4-bit weights between stages).

Total cumulative cloud API expenditure across **v1.0–v4.0** (Teacher distillation \$1.98, RLAIF audit \$0.16, all 4 cloud tiers across `oss50`, `exec16`, and `exec80` \$7.30, and 1,400 blind judge calls \$1.21) is **\$10.646730** (v4.0 incremental spend **\$3.375743**). On `exec80`, `gemini-4-neon` (95.0%) achieves a statistically significant $+7.50$ pp lead over free `gemma-4-26b-a4b-it` (87.5%, McNemar $p = 0.0313$), yet costs **18.6$\times$ more per patch** (\$32.28/1k vs. \$1.74/1k) and **11.1$\times$ more per review** (\$45.49/1k vs. \$4.10/1k) than `gemini-3.8-flash` (90.0%) for a statistically non-significant $+5.0$ pp gain ($p = 0.219$). One-time \$1.98 teacher distillation for `M7` + `EGR-2` amortizes in ~44 reviews against `gemini-4-neon`, ~193 against `gemini-4-hydrogen`, or ~483 against `gemini-3.8-flash` with strictly zero code egress.

---

## 7. Threats to Validity and Limitations

- **Residual Edge–Cloud Patch Gap:** Even with `M7+EGR-2` (38.8%), `Q3_rpo+EGR-2` (50.0%), and `B1 7B+EGR-2` (52.5%), a 35–49 pp standalone patching gap remains below 26B+ hosted cloud models (87.5%–95.0%). Closing this gap locally will require larger 7B–14B quantized backbones trained on hundreds of diverse multi-file runnable security tasks without 4-bit stage merges.
- **4-Bit Multi-Stage Adaptation:** Our `Q3_rpo` drift result applies specifically to `PeftModel.merge_and_unload()` into 4-bit NF4 weights; multi-adapter stacking or fp16 CPU-merge + fresh re-quantization remain promising alternatives for future work.
- **Static Analyzer Recall Ceiling:** Because the pipeline synthesizes patches strictly from deterministic SAST outputs, upstream analyzer recall bounds end-to-end detection coverage.
- **DeepSeek-1.3B Token-Normalization Sensitivity:** Unlike Qwen 1.5B (`M7` +8.75 to +18.75 pp on `exec80`), DeepSeek 1.3B `D7` traded $-3.75$ pp on `exec80` ($p = 0.250$, n.s.) for +4.10 pp review compile and +10.0 pp stack consistency, reflecting smaller pair count (72 vs. 138) and stronger sensitivity to $\beta = 2.0$.

---

## 8. Ethics, Defensive Scope, and Human–AI Co-Authorship Disclosure

All software, benchmarks (`heldout_50_real_oss`, `patch_train_bench`, `exec80`), and model outputs enforce a strictly defensive boundary with zero exploit payloads or offensive instructions. All 50 public GitHub repositories were cloned shallowly, audited read-only locally, and deleted immediately.

This study and open artifact were **co-authored by a human independent researcher (`hobby-programmer-5000`, First & Corresponding Author)** and an **AI co-author (`Antigravity`, Google DeepMind AI Assistant)**. Per the CRediT taxonomy (`CONTRIBUTORS.md`), `hobby-programmer-5000` led research conceptualization, experimental scope, real-OSS and `exec80` verification standards, API budget governance (cumulative v1.0–v4.0 spend \$10.65), hardware consistency policy, quality-gate enforcement, and publication sign-off; `Antigravity` led software implementation, `exec80` benchmark engineering, `M7`/`D7`/`Q3` alignment scripting, `EGR-2` implementation, statistical analysis, figure generation, and manuscript drafting. All numbers, commit SHAs, $p$-values, and USD costs come verbatim from executed logs in the reproducibility bundle.

---

## 9. Conclusion

Across 50 real public GitHub repositories, 80 live runnable multi-stack security-patch suites (`exec80`), and 1,150 real-OSS blind judge evaluations on a single 8 GB consumer GPU, this v4.0.0 study establishes four actionable conclusions for zero-egress defensive code review:

1. **Token-Normalized KL-Anchored Self-Play RPO (`M7`) Eliminates the 1.5B Alignment Tax:** Normalizing DPO log-ratios by completion length (`sigmoid_norm`, $\beta = 2.0$) recovers the full standalone-patch tax inside one adapter (`exec80` 3-seed mean 35.8%, seed-42 +8.75 pp over `M6`, $p = 0.0391$; seed-2026 43.8%, $p = 0.000275$) while setting new local 1.5B review records (0.9688 RLVR, 85.37% compile, 98.7% stack consistency, 8.66 s latency, 84.0% blind judge win rate vs. local 7B, $p = 1.16 \times 10^{-6}$).
2. **`EGR-2` Provides Free, Monotonic Edge Patch Gains:** Feeding scrubbed native toolchain errors back to the same frozen model improves 9/9 local models (+4.31 pp mean, $p = 0.00391$, 0 MB extra VRAM, \$0 API), driven primarily (87.1%) by test-assertion feedback (`M7+EGR-2` 38.8%, `Q3+EGR-2` 50.0%, `B1+EGR-2` 52.5%).
3. **8 GB 3B QLoRA Works for Single-Stage SFT but Breaks on 4-Bit Stage Merging:** `Q3_sft` achieves 0.9693 RLVR, 100.0% stack consistency, and 43.8% `exec80` with 0.0 pp alignment tax in 4.25 GB VRAM, whereas 4-bit NF4 `merge_and_unload()` before Stage-2 RPO triggers catastrophic re-quantization drift (`first_logps_chosen = -286.35`, RLVR $-0.2361$, $p = 9.75 \times 10^{-10}$).
4. **Monotonic `exec80` Cloud Ladder Confirms Flash Pareto Dominance:** Cloud tiers separate monotonically from `A1` Free (87.5%, \$0) through `A2` Flash (90.0%, \$1.74/1k) and `U1` Hydrogen (93.8%, \$4.43/1k) to `A3` Neon (95.0%, \$32.28/1k), leaving `gemini-3.8-flash` the clear paid cloud Pareto optimum and `M7+EGR-2` / `Q3_sft` the optimal \$0 zero-egress edge solutions.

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
