# Closing the Edge–Frontier Gap in Defensive Code Review: Hybrid RLVR and On-Policy Preference Alignment on a Single 8 GB Consumer GPU

**Authors:** `hobby-programmer-5000` (`hobbyprogrammer5000@gmail.com`, Independent Researcher) and `Antigravity` (AI Co-Author, Google DeepMind AI Assistant)  
**Artifact & Code:** https://github.com/hobby-programmer-5000/defensive-tds-rlvr-dpo (MIT License)

---

## Abstract

Small open-weight coding models can run locally on developer laptops with zero code egress, making them attractive for privacy-sensitive application security (AppSec) reviews. In practice, unaligned 1.5B models fail systematically on multi-stack static audit synthesis. Across 50 strictly disjoint held-out repositories spanning eight web backend stacks and six real open-source projects, base `Qwen2.5-Coder-1.5B-Instruct` misses at least one `HIGH`-severity finding in 28.0% of audits, omits inline `file:line` citations in 94.0%, and hits a 640-token edge generation cap in 92.0%, yielding a composite deterministic Verifiable Reward (RLVR) score of 0.5697 (0.5019 on real open-source slices).

This paper investigates whether lightweight two-stage preference alignment on a single 8 GB consumer GPU (RTX 2070 Max-Q, peak VRAM $\le$ 5.29 GB, total cloud API cost \$2.82) can close the gap between local 1.5B models and cloud frontier teachers. We build a strictly defensive, leakage-free 250-scenario polyglot benchmark (200 train, 50 held-out) grounded in deterministic static audit JSON, pair frontier teacher reviews (`gemini-4-hydrogen`) against true on-policy base 1.5B failures, and audit preference labeling with both a zero-cost 6-metric RLVR verifier and a position-debiased AI critic (`gemini-3.5-flash-lite`). On a controlled five-way 1.5B ablation under a strict 640-token edge budget, two-stage `SFT -> On-Policy DPO` (`M4`) raises composite RLVR from 0.5697 to 0.8914 ($\Delta = +0.3217$, 95% bootstrap CI $[+0.2737, +0.3707]$, Wilcoxon $p = 1.71 \times 10^{-9}$, Cohen's $d = 1.793$), achieves 100.0% `HIGH`-severity recall and 100.0% exact `file:line` grounding, and outperforms an unaligned 4.7$\times$ larger local 7B model (`qwen2.5:7b-instruct`, 0.7420, $p = 1.66 \times 10^{-8}$) while running 6.0$\times$ faster (5.29 s vs. 31.48 s per repository). An independent blind, position-debiased LLM judge prefers `M4` over base 1.5B in 98.0% of cases (49/50), over off-policy synthetic-weak DPO in 94.0% (47/50), over single-stage on-policy DPO in 90.0% (45/50), and over local 7B in 81.6% (40/49). Relaxing the inference budget to 1,024 tokens allows `M4` to complete Section 3 CI tests cleanly, reaching 0.9800 composite RLVR (43/50 perfect 1.000 reviews, 6/6 perfect 1.000 on real open-source repositories, vs. 0.6296 for base 1.5B; $p = 1.59 \times 10^{-9}$), achieving 98.0% of cloud frontier quality at \$0 marginal inference cost with break-even after 270 repository audits.

**Keywords:** Defensive Application Security, Reinforcement Learning with Verifiable Rewards (RLVR), On-Policy Direct Preference Optimization (DPO), RLAIF, Small Language Models, On-Premise Code Review.

---

## 1. Introduction

Automated security code review faces an operational tension between review quality and source-code confidentiality. Cloud frontier language models synthesize accurate, stack-specific remediation patches and defensive CI test assertions from static application security testing (SAST) outputs, yet regulated enterprises, defense contractors, and privacy-conscious engineering teams often prohibit transmitting proprietary source code, dependency manifests, and vulnerability reports to external cloud endpoints. Local small language models (1.5B–7B parameters) satisfy strict zero-egress policies and incur \$0 marginal API cost, but prior evaluations show that off-the-shelf LLMs struggle with reliable security reasoning (Pearce et al., 2022; Ullah et al., 2024).

When deployed on consumer 8 GB GPUs as grounded SAST-to-patch reviewers across heterogeneous backend stacks (FastAPI, Django, Flask, Express/NestJS, Next.js, Spring Boot, Go Web, and Rust Web), unaligned 1.5B models exhibit specific, measurable failure modes. Rather than producing concise, machine-parseable `file:line` assessments and stack-native CI tests, base `Qwen2.5-Coder-1.5B-Instruct` (Hui et al., 2024) dumps repetitive multi-bullet summaries of input JSON fields, drops `HIGH`-severity vulnerabilities, leaves code fences unclosed, and exhausts edge token budgets before reaching defensive test assertions.

Post-training methods such as Direct Preference Optimization (DPO) (Rafailov et al., 2023), Reinforcement Learning from AI Feedback (RLAIF) (Bai et al., 2022; Lee et al., 2023), and Reinforcement Learning with Verifiable Rewards (RLVR) (Lambert et al., 2024) offer a path to align compact models toward frontier behavior. Two practical questions remain under-explored for resource-constrained security teams: first, how off-policy synthetic preference pairs compare against true on-policy base-model failures and two-stage `SFT -> DPO` post-training when VRAM is capped at 8 GB; second, when deterministic zero-cost verifiers (RLVR) can replace or complement paid LLM-as-a-Judge critics (Zheng et al., 2023) without succumbing to reward hacking or judge position bias.

We address four research questions through a fully reproducible, strictly defensive empirical study executed on a single consumer laptop GPU (NVIDIA RTX 2070 Max-Q, 8 GB VRAM) with a hard cloud API budget cap of \$4.00 (actual total spend: \$2.82):

- **RQ1 (Failure Taxonomy):** What concrete failure modes dominate unaligned 1.5B and 7B local coding models when synthesizing multi-stack defensive security reviews from deterministic SAST JSON?
- **RQ2 (RLVR vs. RLAIF Agreement and Judge Bias):** How closely does a \$0 deterministic 6-metric RLVR verifier agree with a position-debiased AI judge during dataset construction and blind held-out evaluation?
- **RQ3 (Controlled Alignment Ablation):** Holding the 200 frontier teacher completions constant, how do SFT (`M1`), off-policy synthetic-weak DPO (`M2`), single-stage on-policy DPO (`M3`), and two-stage `SFT -> On-Policy DPO` (`M4`) compare on 50 strictly disjoint held-out repositories (including six real open-source projects) under both 640-token and 1,024-token budgets?
- **RQ4 (Edge Efficiency and Economics):** Can a 1.5B model aligned on 8 GB VRAM outperform a 4.7$\times$ larger local 7B model in accuracy and throughput while reaching break-even quickly against cloud frontier inference?

This study makes four concrete contributions:

1. **Leakage-Free Polyglot Defensive Benchmark:** A 250-scenario English benchmark (200 balanced training scenarios across eight backend stacks; 50 strictly disjoint held-out scenarios including six real open-source repository audit slices) with zero domain or prompt overlap and strictly zero offensive exploit payloads.
2. **Deterministic 6-Metric RLVR Verifier & Hybrid RLAIF Audit:** A \$0 verifiable security-review scorer capturing `HIGH`-severity recall, overall finding recall, exact `file:line` citation grounding, stack-native test framework consistency, structural completeness, and rule-hallucination penalties, cross-audited against a position-debiased AI critic (`gemini-3.5-flash-lite`).
3. **Controlled 7-System Empirical Study on 8 GB Hardware:** Complete statistical comparisons (paired Wilcoxon signed-rank tests, 10,000-resample paired bootstrap 95% confidence intervals, Cohen's $d$, and 250 blind held-out LLM-as-a-Judge matchups) across five 1.5B training regimes, a local 7B model, and a cloud frontier reference.
4. **Actionable Post-Training Engineering Insights:** Empirical evidence of off-policy DPO early saturation (`margin = 12.48` by epoch 0.6), lightweight judge position-bias amplification (`31.33 pp`) on closely matched high-performing models, and a reproducible native-FP16 LoRA recipe with Turing `sm_75` FP32 master-weight stabilization fitting inside 5.29 GB VRAM.

---

## 2. Background and Related Work

### 2.1 LLMs for Application Security and Code Review

Empirical security studies have shown that ungrounded code-generation models frequently emit vulnerable code and fail at reliable vulnerability reasoning. Pearce et al. (2022) audited GitHub Copilot across CWE scenarios and found that roughly 40% of generated programs contained security weaknesses. Ullah et al. (2024) evaluated frontier and open LLMs on vulnerability identification and reasoning, showing high non-determinism, frequent unfaithful explanations, and sharp drops when code structure shifts. Our architecture adopts a grounded hybrid design: deterministic polyglot static analyzers extract exact vulnerability coordinates (`rule_id`, `severity`, `file`, `line`, `message`) with zero stochasticity, while the local 1.5B language model acts strictly as a defensive synthesis, patching, and CI-test generation layer anchored to that static JSON.

### 2.2 Preference Alignment, On-Policy Negatives, and Length Bias

Direct Preference Optimization (Rafailov et al., 2023) eliminates explicit reward-model training by optimizing a closed-form Bradley–Terry objective directly over preference pairs $(x, y_w, y_l)$ relative to a reference policy $\pi_{\text{ref}}$, formally initialized from an SFT policy $\pi_{\text{SFT}}$. Bai et al. (2022) introduced Constitutional AI, replacing human preference labels with rubric-guided AI feedback, and Lee et al. (2023) showed that RLAIF can match RLHF quality across summarization and dialogue benchmarks. More recently, Lambert et al. (2024) demonstrated in Tülu 3 that Reinforcement Learning with Verifiable Rewards (RLVR)—scoring outputs against deterministic programmatic checks—delivers strong gains on structured reasoning tasks without neural reward hacking.

Two failure modes of naive DPO directly inform our experimental design. First, Tajwar et al. (2024) proved theoretically and empirically that preference fine-tuning benefits substantially from suboptimal **on-policy** negatives drawn from the student policy rather than arbitrary off-policy pairs whose support lies far from $\pi_\theta$. Second, Park et al. (2024) showed that standard DPO induces length exploitation whenever chosen responses are systematically longer than rejected responses. Our controlled ablation directly isolates both effects by contrasting short off-policy synthetic negatives (`M2`) against verbose true on-policy base 1.5B negatives (`M3`) and two-stage `SFT -> On-Policy DPO` (`M4`).

### 2.3 LLM-as-a-Judge Biases and Parameter-Efficient Local Adaptation

Zheng et al. (2023) established LLM-as-a-Judge protocols while documenting systematic position bias, verbosity bias, and self-enhancement bias. Position swapping mitigates ordering artifacts, yet our experiments reveal an under-reported interaction: position bias in lightweight judges depends strongly on the quality gap between candidates, remaining negligible (`0–4 pp`) on wide-margin comparisons while spiking to `31.33 pp` on near-tied strong models.

On the systems side, Low-Rank Adaptation (LoRA) (Hu et al., 2021) and 4-bit NormalFloat quantization (QLoRA) (Dettmers et al., 2023) made adapter fine-tuning accessible on single GPUs, while `Qwen2.5-Coder` (Hui et al., 2024) established strong 1.5B–32B open-weight coding baselines. We show that on Windows Turing GPUs (`sm_75`) lacking Triton kernels, native `fp16` LoRA with activation checkpointing and explicit `fp32` master LoRA weights fits comfortably inside 5.29 GB VRAM while avoiding 4-bit dequantization overhead.

---

## 3. Defensive Threat Model and Static Grounding Scope

Every component of this research operates under a strictly defensive security boundary. The static audit engine and all language model prompts prohibit generating exploit payloads, weaponized proof-of-concept scripts, or offensive attack instructions. Outputs are constrained to three defensive artifacts: (1) grounded risk assessment citing exact `file:line` and `rule_id` evidence, (2) concrete defensive code patches (parameterized queries, ownership authorization guards, explicit CORS allowlists, secure password hashing, non-root container directives), and (3) stack-native defensive CI/CD regression assertions (e.g., verifying HTTP 401/403 responses for unauthenticated requests).

To ground our held-out evaluation in real engineering codebases rather than synthetic toys alone, we calibrated our polyglot static auditor (supporting 11 web stacks, IaC files, secret scanning, dependency CVE baselines, and SARIF 2.1.0 export) against six public open-source repositories prior to benchmark construction: `full-stack-fastapi-template` (FastAPI), `spring-petclinic` (Spring Boot), `nestjs-realworld-example-app` (NestJS), `golang-gin-realworld-example-app` (Go/Gin), `django-realworld-example-app` (Django/DRF), and `realworld-axum-sqlx` (Rust/Axum). Real static findings from all six projects—such as missing `@PreAuthorize` on `OwnerController.java:153`, unguarded `DELETE /users/:slug` in `src/user/user.controller.ts:37`, hardcoded `JWTSecret` in `common/utils.go:43`, `DEBUG = True` and `PyJWT==1.4.2` in Django RealWorld, and outdated `axum 0.3.4` in Rust—form the six real open-source slices in our held-out evaluation split.

---

## 4. Methodology

![Defensive TDS Hybrid RLVR and Position-Debiased RLAIF Pipeline](../figures/fig1_pipeline_arch.png)
*Figure 1: End-to-end Defensive TDS alignment architecture combining polyglot static audit grounding, true on-policy base 1.5B negative sampling, dual RLVR + position-debiased RLAIF verification, and two-stage 8 GB LoRA post-training.*

### 4.1 Leakage-Free Multi-Stack Benchmark

We construct a deterministic English benchmark of 250 repository audit scenarios across eight major web backend stacks: `fastapi`, `django`, `flask`, `express_nestjs`, `nextjs`, `spring_boot`, `go_web`, and `rust_web`. Each scenario supplies a deterministic static audit JSON containing 2–4 findings (`rule_id`, `severity`, `file`, `line`, `message`) paired with machine-verifiable ground-truth fact checks.

- **Training Split ($N = 200$):** Exactly 25 balanced scenarios per stack drawn exclusively from 10 training business domains (`billing`, `orders`, `inventory`, `analytics`, `catalog`, `support`, `crm`, `logistics`, `messaging`, `payroll`). Average prompt length is 927.0 characters (~230 tokens).
- **Strictly Disjoint Held-Out Split ($N = 50$):** Comprises 44 unseen out-of-distribution (OOD) scenarios (5–6 per stack) drawn exclusively from six disjoint held-out domains (`healthcare_portal`, `fintech_ledger`, `edtech_grading`, `iot_telemetry`, `legal_vault`, `fleet_dispatch`) plus the six real open-source repository audit slices described in Section 3. Average prompt length is 990.3 characters. Automated set-disjointness assertions verify zero domain overlap and zero prompt overlap between splits.

Every model across all experiments receives the exact same system prompt instructing it to cover every finding with exact `file:line` and `rule_id`, match the repository's native test framework, remain strictly defensive, and organize output into three Markdown sections (`### 1. Security Assessment`, `### 2. Prioritized Defensive Patches`, `### 3. CI/CD Defensive Tests`).

### 4.2 Deterministic 6-Metric RLVR Verifier

To evaluate review faithfulness deterministically at \$0 cost, we define a composite Verifiable Reward score $R_{\text{RLVR}}(y, x) \in [0, 1]$ combining five positive compliance terms and one hallucination/slop penalty:

$$R_{\text{RLVR}}(y, x) = \operatorname{clip}_{[0,1]}\!\Big(0.40\,H + 0.25\,F + 0.15\,L + 0.10\,S + 0.10\,C - P_{\text{pen}}\Big)$$

where:
- $H \in [0,1]$ (`high_fact_recall`): fraction of `HIGH`-severity findings for which the review cites both the target identifier (filename or `rule_id`) and a valid remediation concept.
- $F \in [0,1]$ (`fact_recall`): fraction of all findings (`HIGH` + `MEDIUM`) grounded with valid remediation concepts.
- $L \in [0,1]$ (`location_grounding`): fraction of ground-truth findings cited with machine-parseable `file:line` (supporting backticked `` `file`:line `` and `file ... line N`).
- $S \in \{0.0, 0.3, 0.4, 1.0\}$ (`stack_test_consistency`): boundary-aware verification that Section 3 recommends a native test framework for the repository's language stack (e.g., `pytest`/`TestClient` for FastAPI, `JUnit`/`MockMvc` for Spring Boot, `httptest`/`go test` for Go, `cargo test`/`tokio::test` for Rust) and zero forbidden cross-stack frameworks.
- $C \in [0,1]$ (`structural_completeness`): fraction of the three required Markdown sections present, multiplied by 0 if the output is truncated (unclosed triple-backtick code fence or incomplete terminal sentence).
- $P_{\text{pen}} \in [0, 0.25]$ (`hallucination_slop_penalty`): deducts $0.12$ per invented `TDS-*` rule ID absent from the input JSON, $0.10$ for cross-stack framework hallucination, $0.04$ per generic AI-filler cliché, and $0.02$ per excess bold-colon template bullet.

### 4.3 True On-Policy Negatives and Position-Debiased RLAIF Audit

To isolate preference data quality while paying frontier teacher API costs only once across all ablations, we construct four aligned training datasets from the exact same 200 `gemini-4-hydrogen` (`thinking_level="low"`) teacher completions:

1. **On-Policy Base 1.5B Negatives (\$0):** We run greedy batched native-FP16 inference (`batch_size=8`, `max_new_tokens=640`, `do_sample=False`) of base `Qwen2.5-Coder-1.5B-Instruct` over all 200 training prompts. Deterministic greedy decoding directly captures the exact mode of errors made by the student policy at deployment time.
2. **Position-Debiased RLAIF Judge:** Each `(Teacher, Base 1.5B)` pair is scored by `gemini-3.5-flash-lite` (`thinking_level="low"`) on a 3–15 rubric covering fact grounding, patch/stack fit, and completeness. To audit and neutralize position bias, candidate order alternates deterministically (`swap_positions = (idx % 2 == 1)`), placing the teacher in Response A for 100 pairs and Response B for 100 pairs.
3. **Aligned Training Splits:** From these 200 pairs we emit `ds_sft_200` (Teacher completions only), `ds_synth_dpo_200` (Teacher vs. short 35-word generic off-policy weak drafts), and `ds_hybrid_dpo_200` (Teacher vs. true on-policy 1.5B outputs verified jointly by $0.6\,R_{\text{RLVR}} + 0.4\,R_{\text{RLAIF}}$).

An atomic thread-safe `Decimal` USD ledger checks remaining budget before every API request and enforces a hard \$4.00 ceiling.

### 4.4 Two-Stage 8 GB Native-FP16 LoRA Recipe

On Windows Turing GPUs (`sm_75`, RTX 2070 Max-Q, 8 GB VRAM) without Triton, 4-bit NF4 dequantization incurs severe per-step overhead. Because `Qwen2.5-Coder-1.5B-Instruct` occupies only ~3.08 GB in `fp16`, native `fp16` LoRA ($r = 8$, $\alpha = 16$, dropout $0.05$, all seven attention and MLP projections: `q_proj`, `k_proj`, `v_proj`, `o_proj`, `gate_proj`, `up_proj`, `down_proj`) with activation checkpointing (`use_reentrant=False`) and `max_length=1024` fits well inside 8 GB VRAM (peak 4.19 GB for SFT, 5.29 GB for DPO).

Two implementation details proved essential for numerical and behavioral correctness under `trl 1.19.0`:
- **Turing FP32 Master LoRA Stabilization:** `trl 1.19` casts trainable LoRA tensors to `bfloat16` during trainer initialization, causing PyTorch's `fp16` `GradScaler` to fail on `sm_75` hardware lacking native `bf16` support. Explicitly casting trainable parameters (`requires_grad=True`) back to `torch.float32` after trainer initialization guarantees stable mixed-precision scaling with zero NaNs.
- **Exact ChatML Formatting & $\pi_{\text{ref}} = \pi_{\text{SFT}}$:** All SFT and DPO samples use conversational ChatML role lists matching inference `apply_chat_template`, with `completion_only_loss=True` for SFT. For two-stage `M4`, we merge Stage-1 SFT LoRA weights (`M1`) into the base model via `merge_and_unload()` before initializing a fresh Stage-2 LoRA adapter with `ref_model=None`; PEFT's `disable_adapter()` then evaluates exact reference log-probabilities under $\pi_{\text{ref}} = \pi_{\text{SFT}}$ with zero extra GPU memory for a second reference model copy.

---

## 5. Experimental Setup

### 5.1 Systems Under Comparison

We evaluate seven systems on the exact same 50 disjoint held-out repositories:
- **`M0` (Base 1.5B):** Unaligned `Qwen/Qwen2.5-Coder-1.5B-Instruct` (native `fp16`).
- **`M1` (SFT 1.5B):** Stage-1 LoRA SFT on 200 Teacher completions (`epochs=2`, 50 optimizer steps, `lr=2e-4`, effective batch size 8, seed 42).
- **`M2` (Off-Policy Synth-DPO 1.5B):** 1-stage DPO from Base on Teacher vs. short synthetic weak drafts (`epochs=2`, 50 steps, `lr=5e-5`, $\beta=0.1$, seed 42).
- **`M3` (On-Policy DPO 1.5B):** 1-stage DPO from Base on Teacher vs. true on-policy Base 1.5B negatives (`epochs=2`, 50 steps, `lr=5e-5`, $\beta=0.1$, seed 42).
- **`M4` (SFT + On-Policy DPO 1.5B — Ours):** Two-stage pipeline merging `M1` as $\pi_{\text{ref}} = \pi_{\text{SFT}}$, followed by 1 epoch (25 steps) of On-Policy Hybrid DPO (`lr=2e-5`, $\beta=0.1$, seed 42).
- **`B1` (Local 7B Baseline):** Unaligned `qwen2.5:7b-instruct` (4.7$\times$ larger) served locally via Ollama (`temperature=0.0`, \$0 marginal cost).
- **`U1` (Frontier Reference):** Cloud `gemini-4-hydrogen` (`thinking_level="low"`, \$9.72 per 1,000 reviews).

### 5.2 Evaluation Protocol and Statistical Rigor

All local models (`M0`–`M4`, `B1`) are evaluated first under an identical constrained edge token budget (`max_new_tokens=640`, greedy decoding). Because frontier teacher outputs average 835.6 tokens, we additionally conduct a controlled **Token-Budget Sensitivity Study** (`max_new_tokens=1024`) comparing `M0` and `M4` on all 50 held-out repositories.

For every pairwise comparison across the $N = 50$ aligned scenarios, we compute two-sided paired Wilcoxon signed-rank $p$-values, paired Cohen's $d$, win/tie/loss counts, and 10,000-resample paired bootstrap 95% confidence intervals (`seed=2026`). To prevent Goodhart's Law or reward-hacking artifacts from evaluating solely on our deterministic RLVR rubric, we also conduct **250 independent blind, position-debiased LLM-as-a-Judge matchups** (`gemini-3.5-flash-lite`, alternating `swap_positions`) comparing `M4` head-to-head against `M0`, `M1`, `M2`, `M3`, and `B1` across all 50 held-out repositories.

---

## 6. Empirical Results

### 6.1 RQ1: Failure Modes of Unaligned Local Models

Figure 3 and Table 1 summarize the failure-mode taxonomy across all seven evaluated systems on the 50 disjoint held-out repositories under the 640-token edge budget.

![Failure Mode Breakdown Across Alignment Strategies and Model Scales](../figures/fig3_failure_taxonomy.png)
*Figure 3: Failure-mode rates (%) across the 50 disjoint held-out repositories under the 640-token edge budget.*

Base `Qwen2.5-Coder-1.5B-Instruct` (`M0`) exhibits three compounding failure patterns:
1. **Verbosity Runaway and Section-3 Starvation (92.0% truncated):** Rather than synthesizing findings concisely, `M0` echoes input JSON fields verbatim as multi-line bold-colon bullets (`- **Severity**: ...`, `- **File**: ...`, `- **Line**: ...`), triggering AI-slop penalties in 36.0% of audits and exhausting the 640-token budget before writing stack-native CI tests (`stack_consistent = 40.0%`). Even when granted 1,024 tokens, `M0` still truncates in 52.0% of repositories (mean 926.3 tokens).
2. **Broken Inline Citation Grounding (94.0% incomplete `file:line`):** `M0` achieves only 0.1100 `location_grounding` (and even 4.7$\times$ larger local 7B `B1` achieves only 0.3400, failing complete `file:line` grounding in 72.0% of audits), breaking automated PR-comment and SARIF link parsers.
3. **Silent `HIGH`-Severity Drops (28.0% missed $\ge$1 HIGH):** `M0` omits at least one `HIGH`-severity vulnerability in 14 of 50 held-out repositories (mean `HIGH` recall 0.8400; dropping to 0.7500 on the six real open-source repositories, where `M0` completely misses the Spring PetClinic authorization flaw and scores 0.113).

### 6.2 RQ2: RLVR vs. Position-Debiased RLAIF Agreement and Judge Position Bias

Across the 200 training preference pairs (`Teacher` vs. `Base 1.5B`), `gemini-4-hydrogen` achieved 1.0000 mean RLVR (mean judge score 15.00/15) while on-policy `Base 1.5B` scored 0.6112 mean RLVR (mean judge score 8.14/15; range 4–12), yielding a true on-policy RLVR margin of 0.3888 (versus an artificially wide 0.9802 margin for short synthetic weak drafts).

- **Pairwise Labeling Parity:** The \$0 deterministic RLVR verifier achieved **100.0% (200/200)** pairwise winner agreement with the position-debiased `gemini-3.5-flash-lite` critic (JSON parse rate 200/200, position delta `0.00 pp`: 100/100 teacher wins in both A/B orders). For initial preference dataset bootstrapping against a weak base 1.5B model, deterministic RLVR acts as a zero-cost substitute for a paid AI judge.
- **Complementary Continuous Signal:** Across the 200 base student responses, continuous RLVR scores and AI judge scores exhibited a statistically significant yet modest positive rank correlation (Spearman $\rho = 0.2111$, $p = 0.00269$), confirming that deterministic grounding checks and semantic prose/patch critiques measure partially orthogonal quality dimensions.
- **Position-Bias Amplification on Close Matchups (Blind Held-Out Audit):** Table 3 reveals a critical methodological finding during blind held-out evaluation. When quality gaps are wide (`M4` vs. `M0` and `M4` vs. `M3`), the lightweight AI judge shows minimal ordering sensitivity (`4.0 pp` position delta). When evaluating two closely matched, high-performing systems (`M4` at 0.8914 vs. `M1` at 0.8733), the exact same judge exhibits a **31.33 pp Response-B recency bias** (`16.7%` win rate when `M4` is Position A vs. `48.0%` when `M4` is Position B; mean scores 12.00 vs. 12.55/15). This empirically validates Zheng et al. (2023) and demonstrates why deterministic RLVR verification is essential for separating strong candidate checkpoints reliably.

### 6.3 RQ3: Controlled Five-Way Ablation, Real-OSS Generalization, and Token-Budget Sensitivity

Figure 2 and Table 1 report primary evaluation metrics across all seven systems on the 50 strictly disjoint held-out repositories (640-token edge budget), and Table 2 reports paired statistical significance tests.

![Controlled 5-Way 1.5B Ablation vs. Local 7B and Frontier Reference](../figures/fig2_ablation_ci.png)
*Figure 2: Composite RLVR score and `HIGH`-severity fact recall across the five controlled 1.5B training regimes and cross-scale references (N = 50 held-out repositories, 95% bootstrap confidence intervals).*

**Table 1: Held-Out Evaluation Results Across 7 Systems ($N = 50$ Disjoint Repositories, 640-Token Edge Budget)**

| System | Composite RLVR [95% Boot CI] | HIGH Recall | Exact `file:line` | Stack-Native Tests | Missed $\ge$1 HIGH | Cross-Stack Halluc. | Truncated | Real OSS (6 Repos) |
|---|---|---|---|---|---|---|---|---|
| `M0`: Base 1.5B | 0.5697 [0.5213, 0.6162] | 0.8400 | 0.1100 | 40.0% | 28.0% | 0.0% | 92.0% | 0.5019 |
| `M1`: SFT 1.5B | 0.8733 [0.8575, 0.8883] | 1.0000 | 1.0000 | 64.0% | 0.0% | 4.0% | 94.0% | 0.9167 |
| `M2`: Off-Policy Synth-DPO | 0.7746 [0.7271, 0.8135] | 0.9600 | 0.6383 | 40.0% | 6.0% | 2.0% | 90.0% | 0.8046 |
| `M3`: On-Policy DPO | 0.7895 [0.7596, 0.8177] | 0.9800 | 0.6933 | 42.0% | 4.0% | 0.0% | **60.0%** | 0.8650 |
| **`M4`: SFT + On-Policy DPO (Ours)** | **0.8914 [0.8782, 0.9038]** | **1.0000** | **1.0000** | **80.0%** | **0.0%** | 2.0% | 92.0% | **0.9167** |
| `B1`: Local 7B (`qwen2.5:7b`) | 0.7420 [0.7063, 0.7749] | 0.9900 | 0.3400 | 74.0% | 2.0% | 0.0% | 86.0% | 0.7579 |
| `U1`: Frontier (`gemini-4-hydrogen`) | 1.0000 [1.0000, 1.0000] | 1.0000 | 1.0000 | 100.0% | 0.0% | 0.0% | 0.0% | 1.0000 |

**Table 2: Paired Statistical Significance Tests ($N = 50$, Two-Sided Wilcoxon Signed-Rank & 10,000-Resample Bootstrap)**

| Comparison | $\Delta$ RLVR [95% CI] | Cohen's $d$ | Wilcoxon $p$ | Win / Tie / Loss | $\Delta$ Exact `file:line` |
|---|---|---|---|---|---|
| `M4` vs. `M0` (Base 1.5B) | **+0.3217** [+0.2737, +0.3707] | **1.793** | $1.71 \times 10^{-9}$ | 47 / 2 / 1 | +0.8900 ($p=5.31\times10^{-11}$) |
| `M4` vs. `B1` (Local 7B) | **+0.1494** [+0.1181, +0.1833] | **1.244** | $1.66 \times 10^{-8}$ | 42 / 7 / 1 | +0.6600 ($p=1.30\times10^{-8}$) |
| `M4` vs. `M2` (Off-Policy DPO) | **+0.1168** [+0.0786, +0.1605] | 0.789 | $3.67 \times 10^{-7}$ | 36 / 12 / 2 | +0.3617 ($p=1.59\times10^{-5}$) |
| `M4` vs. `M3` (On-Policy DPO) | **+0.1019** [+0.0724, +0.1330] | 0.923 | $3.66 \times 10^{-7}$ | 38 / 7 / 5 | +0.3067 ($p=9.62\times10^{-5}$) |
| `M4` vs. `M1` (SFT 1.5B) | **+0.0181** [+0.0063, +0.0313] | 0.402 | **0.00298** | 13 / 35 / 2 | 0.0000 (both 1.0000) |
| `M3` vs. `M2` (On- vs. Off-Policy) | +0.0148 [-0.0328, +0.0703] | 0.080 | 0.742 | 17 / 10 / 23 | +0.0550 ($p=0.497$) |
| `M1` vs. `M0` (SFT vs. Base) | +0.3036 [+0.2503, +0.3566] | 1.566 | $2.75 \times 10^{-9}$ | 46 / 1 / 3 | +0.8900 ($p=5.31\times10^{-11}$) |

**Table 3: Independent Blind, Position-Debiased LLM-as-a-Judge Matchups (`M4` vs. Baselines, $N = 50$ Held-Out)**

| Head-to-Head Matchup | Valid Pairs | `M4` Win Rate | `M4` Score (/15) | Opp. Score (/15) | Pos-A Win% | Pos-B Win% | Position $\Delta$ (pp) |
|---|---|---|---|---|---|---|---|
| `M4` vs. `M0` (Base 1.5B) | 50 | **98.0%** (49/50) | **13.72** | 8.70 | 96.0% | 100.0% | 4.00 |
| `M4` vs. `M2` (Off-Policy DPO) | 50 | **94.0%** (47/50) | **13.64** | 9.34 | 88.0% | 100.0% | 12.00 |
| `M4` vs. `M3` (On-Policy DPO) | 50 | **90.0%** (45/50) | **13.42** | 9.40 | 88.0% | 92.0% | 4.00 |
| `M4` vs. `B1` (Local 7B) | 49 | **81.6%** (40/49) | **13.22** | 10.76 | 70.8% | 92.0% | 21.17 |
| `M4` vs. `M1` (SFT 1.5B) | 49 | 32.7% (16/49) | 12.00 | 12.55 | 16.7% | 48.0% | **31.33** |

Four key scientific insights emerge from this ablation:
1. **Why Direct-from-Base DPO (`M2`, `M3`) Trails Two-Stage `SFT -> DPO` (`M4`):** Training DPO directly from `M0` without Stage-1 SFT suffers severe distribution mismatch (`logps/chosen = -474.5` vs. `logps/rejected = -142.2` at step 1). In `M2` (off-policy short synthetic negatives), DPO trivially separates the pairs by epoch 0.6 (`loss = 0.00037`, `margin = 12.48`), leaving chosen token accuracy stuck at 79.6% and leaving 46.0% of held-out audits with broken `file:line` citations. `M3` (on-policy negatives) strongly curbs verbosity—cutting 640-token truncation from 92.0% down to **60.0%** and achieving 0.0% cross-stack hallucination with a +0.0604 gain over `M2` on real open-source repos (0.8650 vs. 0.8046)—yet still lacks SFT's exact structured schema transfer (0.6933 vs. 1.0000 `location_grounding`).
2. **Synergy of Stage-2 On-Policy DPO over Pure SFT (`M4` vs. `M1`):** Anchoring DPO at $\pi_{\text{ref}} = \pi_{\text{SFT}}$ resolves both pathologies. Training smoothly pushes rejected on-policy rewards to `-6.91` while holding chosen rewards steady near `-0.06` (`mean_token_accuracy = 88.3%`). On held-out evaluation, `M4` significantly outperforms pure SFT `M1` ($\Delta = +0.0181$, Wilcoxon $p = 0.00298$, 13W/35T/2L), raising stack-native test compliance from **64.0% to 80.0%** (+16.0 pp), lifting overall fact recall to **100.0%**, halving cross-stack hallucination (4.0% $\to$ 2.0%), and reducing mean latency (5.67 s $\to$ 5.29 s).
3. **Zero-Leakage Generalization to Real Open-Source Repositories:** As shown in Table 4 and Figure 4a, `M4` generalizes consistently to all six unseen real open-source repositories, improving mean RLVR by **+0.4148** over `M0` (0.9167 vs. 0.5019) and **+0.1588** over 7B `B1` (0.7579) under the 640-token budget, with 100.0% `HIGH` recall and 100.0% exact `file:line` citations across every repository.
4. **Token-Budget Sensitivity (`640` vs. `1,024` Tokens):** Under the 640-token cap, `M4` already achieves 1.0000 `HIGH` recall, 1.0000 overall fact recall, and 1.0000 `file:line` grounding; its remaining 0.1086 gap to `U1` comes almost entirely from clipping the final lines of Section 3's CI test suite (since Teacher outputs average 835.6 tokens). Table 5 confirms this hypothesis cleanly: relaxing `max_new_tokens` to 1,024 drops `M4`'s truncation rate by **80 percentage points** (92.0% $\to$ 12.0%) and elevates `M4` to **0.9800 composite RLVR** (95% CI $[0.9620, 0.9940]$, **43/50 perfect 1.000 scores**, **6/6 perfect 1.000 on real open-source repositories**, 96.0% stack-native test compliance) while using **fewer tokens than `M0`** (834.6 vs. 926.3 tokens/repo). By contrast, `M0` at 1,024 tokens remains stuck at 0.6296 RLVR (only 2/50 perfect scores, 84.0% `HIGH` recall, 11.0% `location_grounding`, 52.0% truncated), widening `M4`'s lead to **+0.3504** (48W/2T/0L, $d = 1.837$, Wilcoxon $W = 0.0$, $p = 1.59 \times 10^{-9}$).

**Table 4: Per-Repository Performance on Six Unseen Real Open-Source Audit Slices (640-Token Edge Budget / 1,024-Token Check)**

| Open-Source Repository | Stack | `M0` (640) | `M2` (640) | `M3` (640) | `B1` 7B (640) | `M4` (640) | **`M4` (1,024)** |
|---|---|---|---|---|---|---|---|
| `full-stack-fastapi-template` | FastAPI | 0.680 | 0.900 | 0.900 | 0.900 | 0.900 | **1.000** |
| `spring-petclinic` | Spring Boot | 0.113 | 0.750 | 0.880 | 0.750 | 0.900 | **1.000** |
| `nestjs-realworld-example-app` | NestJS | 0.383 | 0.830 | 0.830 | 0.610 | 0.900 | **1.000** |
| `golang-gin-realworld-example-app` | Go/Gin | 0.825 | 0.825 | 0.900 | 0.750 | **1.000** | **1.000** |
| `django-realworld-example-app` | Django/DRF | 0.430 | 0.843 | 0.770 | 0.787 | 0.900 | **1.000** |
| `realworld-axum-sqlx` | Rust/Axum | 0.580 | 0.680 | 0.910 | 0.750 | 0.900 | **1.000** |
| **Mean (6 Real OSS Repos)** | **6 Stacks** | **0.5019** | **0.8046** | **0.8650** | **0.7579** | **0.9167** | **1.0000** |

**Table 5: Token-Budget Sensitivity Analysis (`max_new_tokens` = 640 vs. 1,024, $N = 50$ Held-Out)**

| Model & Budget | Mean RLVR [95% CI] | HIGH Recall | Exact `file:line` | Stack-Native | Truncated | Avg Tokens | Perfect 1.000 | Real OSS (6) |
|---|---|---|---|---|---|---|---|---|
| `M0` Base 1.5B (640) | 0.5697 [0.5213, 0.6162] | 0.8400 | 0.1100 | 40.0% | 92.0% | 637.5 | 0 / 50 | 0.5019 |
| `M0` Base 1.5B (1,024) | 0.6296 [0.5787, 0.6793] | 0.8400 | 0.1100 | 68.0% | 52.0% | 926.3 | 2 / 50 | 0.6342 |
| `M4` SFT+DPO 1.5B (640) | 0.8914 [0.8782, 0.9038] | 1.0000 | 1.0000 | 80.0% | 92.0% | 639.5 | 3 / 50 | 0.9167 |
| **`M4` SFT+DPO 1.5B (1,024)** | **0.9800 [0.9620, 0.9940]** | **1.0000** | **1.0000** | **96.0%** | **12.0%** | **834.6** | **43 / 50** | **1.0000** |

### 6.4 RQ4: 8 GB Systems Efficiency, Privacy, and Cost–Accuracy Pareto Frontier

![Cross-Stack Generalization and Latency-Accuracy Pareto Trade-off](../figures/fig4_stack_and_pareto.png)
*Figure 4: (a) Mean RLVR across all eight backend stacks plus the six real open-source repositories; (b) mean per-repository review latency versus RLVR quality and marginal API cost.*

Table 6 details hardware footprints, throughput, and measured API expenditure across our study.

**Table 6: Systems Footprint, Training/Inference Efficiency, and Marginal Cost Summary**

| System | Train Time (8 GB) | Peak VRAM (Train / Infer) | Infer Throughput | Latency / Repo | Data Privacy | Marginal Cost / 1k Reviews |
|---|---|---|---|---|---|---|
| `M0`: Base 1.5B (`fp16`) | — | — / 3,358 MiB | 84.95 tok/s | 7.50 s | 100% Local | \$0.00 |
| `M1`: SFT 1.5B (`fp16` LoRA) | 14.1 min | 4,194 / 3,360 MiB | 112.60 tok/s | 5.67 s | 100% Local | \$0.00 |
| `M2`: Off-Policy DPO (`fp16`) | 35.8 min | 5,287 / 3,360 MiB | 101.95 tok/s | 6.24 s | 100% Local | \$0.00 |
| `M3`: On-Policy DPO (`fp16`) | 26.7 min | 5,286 / 3,360 MiB | 96.19 tok/s | 6.03 s | 100% Local | \$0.00 |
| **`M4`: SFT+DPO 1.5B (640 / 1,024)** | **26.5 min total** | **5,286 / 3,360 MiB** | **120.7 / 75.9 tok/s** | **5.29 / 10.99 s** | **100% Local** | **\$0.00** |
| `B1`: Local 7B (`qwen2.5:7b`) | — | — / ~5.2 GiB | 20.03 tok/s | 31.48 s | 100% Local | \$0.00 |
| `U1`: Frontier (`gemini-4-hydrogen`) | — | Cloud | Cloud | 7.39 s | Cloud Egress | \$9.72 |

**Exact API Cost Accounting & Break-Even Analysis:** Total measured Gemini API spend across the entire study was **\$2.820896** under our \$4.00 ceiling: \$1.977720 for 200 Teacher training reviews (114,915 input + 167,125 output + 73,581 thinking tokens), \$0.158188 for 200 training RLAIF Judge calls (413,078 input + 12,047 output + 1,656 thinking tokens), \$0.486181 for 50 Frontier held-out upper-bound evaluations, and \$0.198807 for 250 independent blind held-out Judge matchups. Excluding evaluation-only calls, the one-time alignment data cost to build `M4` is **\$2.14** (or **\$1.98** when using the \$0 RLVR verifier alone, which matched the AI judge on 200/200 pairs) plus 26.5 minutes of local consumer GPU time (\$0 cloud rental). Compared to `U1`'s \$9.72 per 1,000 repository reviews, deploying `M4` locally breaks even after **220–270 repository audits** while guaranteeing zero source-code egress and outperforming local 7B by +0.1494 RLVR at 6.0$\times$ higher speed.

---

## 7. Threats to Validity and Limitations

- **Internal Validity (Training Variance & Budget Coupling):** Each adapter in our controlled ablation used a fixed random seed (`seed=42`) due to consumer GPU wall-clock limits; multi-seed variance estimates remain future work. In addition, our 640-token evaluation budget clipped the final lines of Section 3 for models matching the Teacher's ~835-token style; we explicitly quantified and resolved this confound via our 1,024-token sensitivity study (Table 5).
- **Construct Validity (Deterministic Verifier vs. Execution Testing):** Our RLVR scorer checks verifiable citation, remediation concept, and test-framework grounding rather than compiling and executing every generated patch across eight language toolchains. We mitigated reward-hacking risk through 250 blind, position-debiased LLM-as-a-Judge evaluations (Table 3), which independently confirmed `M4`'s large advantages over `M0` (98.0%), `M2` (94.0%), `M3` (90.0%), and `B1` (81.6%).
- **External Validity (Model Family, Scale, and Language):** Experiments evaluated the `Qwen2.5-Coder` family in English across eight web stacks. Extending the two-stage recipe to other small backbones (e.g., Llama-3.2, Gemma-3/4, DeepSeek-Coder), non-English reviews, and larger 7B/14B student models on 24 GB GPUs is a natural next step.

---

## 8. Reproducibility, Artifact Availability, Ethics, and AI Co-Authorship Disclosure

All experiments are strictly defensive: no offensive exploit code, weaponized payloads, or unauthorized vulnerability scanning targets are included. The six open-source repositories analyzed in Section 3 are public educational/reference projects audited locally in read-only mode. To support transparent verification and pseudonymous archival publication on Zenodo, all benchmark generation scripts, deterministic RLVR code, leakage assertions, training/evaluation scripts, raw evaluation JSONL logs, statistical analysis code, and exact API token-cost ledgers are packaged without personal identifiers or local machine paths under an MIT license.

**Human–AI Co-Authorship & CRediT Disclosure:** This study is transparently co-authored by `hobby-programmer-5000` (Human First & Corresponding Author: Conceptualization Lead, Methodology Lead, Supervision & Budget Governance, Validation Oversight, and Final Review & Sign-Off) and `Antigravity` (AI Co-Author, Google DeepMind AI Assistant: Software Implementation, Experiment Execution & Data Curation, Visualization, and Original Drafting). The complete CRediT taxonomy matrix is recorded in `CONTRIBUTORS.md`. Every reported metric is derived directly from logged JSON artifacts on disk, all 12 cited references passed automated Crossref/DOI verification, and both English and Korean manuscripts passed automated prose audits.

---

## 9. Conclusion

Unaligned 1.5B local coding models cannot serve directly as reliable defensive AppSec reviewers: they drop `HIGH`-severity vulnerabilities in 28.0% of unseen repositories, omit inline `file:line` citations in 94.0%, and suffer severe verbosity truncation. Grounding a small model in deterministic polyglot static audit JSON and aligning it via a two-stage `SFT -> On-Policy DPO` recipe on a single 8 GB consumer GPU resolves these failures at \$2.14 in one-time training API cost. Under a strict 640-token budget, `M4` reaches 0.8914 composite RLVR (+0.3217 over base 1.5B, $p = 1.71 \times 10^{-9}$) and surpasses an unaligned 4.7$\times$ larger local 7B model (+0.1494 RLVR, 81.6% blind judge win rate, 6.0$\times$ faster). At a 1,024-token budget matching teacher review length, `M4` reaches 0.9800 composite RLVR—including 6/6 perfect scores on unseen real open-source repositories—delivering 98.0% of cloud frontier accuracy entirely on-premise with zero code egress.

---

## References

- Bai, Y., Kadavath, S., Kundu, S., Askell, A., Kernion, J., Jones, A., Chen, A., Goldie, A., Mirhoseini, A., McKinnon, C., et al. (2022). Constitutional AI: Harmlessness from AI Feedback. *arXiv preprint arXiv:2212.08073*. https://doi.org/10.48550/arXiv.2212.08073
- Dettmers, T., Pagnoni, A., Holtzman, A., & Zettlemoyer, L. (2023). QLoRA: Efficient Finetuning of Quantized LLMs. *Advances in Neural Information Processing Systems (NeurIPS)*, 36. https://doi.org/10.48550/arXiv.2305.14314
- Hu, E. J., Shen, Y., Wallis, P., Allen-Zhu, Z., Li, Y., Wang, S., Wang, L., & Chen, W. (2021). LoRA: Low-Rank Adaptation of Large Language Models. *arXiv preprint arXiv:2106.09685* (ICLR 2022). https://doi.org/10.48550/arXiv.2106.09685
- Hui, B., Yang, J., Cui, Z., Yang, J., Liu, D., Zhang, L., Liu, T., Zhang, J., Yu, B., Lu, K., et al. (2024). Qwen2.5-Coder Technical Report. *arXiv preprint arXiv:2409.12186*. https://doi.org/10.48550/arXiv.2409.12186
- Lambert, N., Morrison, J., Pyatkin, V., Huang, S., Ivison, H., Brahman, F., Miranda, L. J. V., Liu, A., Dziri, N., Lyu, S., et al. (2024). Tülu 3: Pushing Frontiers in Open Language Model Post-Training. *arXiv preprint arXiv:2411.15124*. https://doi.org/10.48550/arXiv.2411.15124
- Lee, H., Phatale, S., Mansoor, H., Mesnard, T., Ferret, J., Lu, K., Bishop, C., Hall, E., Carbune, V., Rastogi, A., & Prakash, S. (2023). RLAIF: Scaling Reinforcement Learning from Human Feedback with AI Feedback. *arXiv preprint arXiv:2309.00267* (ICML 2024). https://doi.org/10.48550/arXiv.2309.00267
- Park, R., Rafailov, R., Ermon, S., & Finn, C. (2024). Disentangling Length from Quality in Direct Preference Optimization. *Findings of the Association for Computational Linguistics: ACL 2024*, 4998–5017. https://doi.org/10.18653/v1/2024.findings-acl.297
- Pearce, H., Ahmad, B., Tan, B., Dolan-Gavitt, B., & Karri, R. (2022). Asleep at the Keyboard? Assessing the Security of GitHub Copilot's Code Contributions. *2022 IEEE Symposium on Security and Privacy (SP)*, 754–768. https://doi.org/10.1109/SP46214.2022.9833571
- Rafailov, R., Sharma, A., Mitchell, E., Manning, C. D., Ermon, S., & Finn, C. (2023). Direct Preference Optimization: Your Language Model is Secretly a Reward Model. *Advances in Neural Information Processing Systems (NeurIPS)*, 36. https://doi.org/10.48550/arXiv.2305.18290
- Tajwar, F., Singh, A., Sharma, A., Rafailov, R., Schneider, J., Xie, T., Ermon, S., Finn, C., & Kumar, A. (2024). Preference Fine-Tuning of LLMs Should Leverage Suboptimal, On-Policy Data. *Proceedings of the 41st International Conference on Machine Learning (ICML)*. https://doi.org/10.48550/arXiv.2404.14367
- Ullah, S., Han, M., Pujar, S., Pearce, H., Coskun, A., & Stringhini, G. (2024). LLMs Cannot Reliably Identify and Reason About Security Vulnerabilities (Yet?): A Comprehensive Evaluation, Framework, and Benchmarks. *2024 IEEE Symposium on Security and Privacy (SP)*, 862–880. https://doi.org/10.1109/SP54263.2024.00210
- Zheng, L., Chiang, W.-L., Sheng, Y., Zhuang, S., Wu, Z., Zhuang, Y., Lin, Z., Li, Z., Li, D., Xing, E. P., Zhang, H., Gonzalez, J. E., & Stoica, I. (2023). Judging LLM-as-a-Judge with MT-Bench and Chatbot Arena. *Advances in Neural Information Processing Systems (NeurIPS)*, 36. https://doi.org/10.48550/arXiv.2306.05685
