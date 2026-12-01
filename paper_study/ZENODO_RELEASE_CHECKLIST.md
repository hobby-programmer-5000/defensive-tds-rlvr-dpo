# Pseudonymous GitHub + Zenodo Release Checklist (`HobbyProgrammer5000`)

## 1. Pre-Upload Anonymization & Hygiene Checklist
- [x] Author listed exclusively as `HobbyProgrammer5000` (`hobbyprogrammer5000@gmail.com`, Independent Researcher).
- [x] Zero local OS usernames, absolute home-directory paths, or machine hostnames in `paper.tex`, `paper.md`, `references.bib`, `defensive_tds_rlaif_paper.pdf`, `summary_ko.md`, and `.zenodo.json`.
- [x] Zero API keys or `.env` secrets committed (`tds gate --with-secrets` = 0 findings).
- [x] Strictly defensive scope only (zero exploit payloads or offensive scripts).
- [x] All 12 DOIs verified via Crossref / DOI Handle API (`ref-fact-checker` Tier 1 `PASS`).
- [x] English manuscript and Korean executive summary verified via `anti-slop-editor`.

## 2. Recommended Public Repository Layout (for `hobbyprogrammer5000@gmail.com` GitHub)
1. Create a clean public repository on GitHub under the `hobbyprogrammer5000@gmail.com` account (e.g., `defensive-tds-rlvr-dpo`).
2. Copy `.zenodo.json` to the repository root so Zenodo auto-populates title, pseudonymous creator, keywords, and MIT license on release.
3. Configure git author locally inside the release clone BEFORE making the initial commit so your personal git email is never leaked in commit history:
   ```bash
   git config user.name "HobbyProgrammer5000"
   git config user.email "hobbyprogrammer5000@gmail.com"
   ```
4. Exclude large binary checkpoints (`paper_study/models/`) if exceeding GitHub's 100 MB limit (or attach the lightweight ~37 MB LoRA `adapter_model.safetensors` of `M4_sft_dpo_15b` directly to the GitHub Release assets / Zenodo record!). Include:
   - `paper_study/paper/defensive_tds_rlaif_paper.pdf`
   - `paper_study/paper/paper.tex`, `paper_study/paper/references.bib`, `paper_study/paper/paper.md`, `paper_study/paper/summary_ko.md`
   - `paper_study/figures/fig1_pipeline_arch.png` .. `fig4_stack_and_pareto.png`
   - `paper_study/data/train_200.json`, `heldout_50.json`, `dataset_build_summary.json`, `api_cost_ledger.json`
   - `paper_study/results/study_statistics.json`, `blind_judge_summary.json`, `sensitivity_1024_stats.json`, `training_runs.json`
   - All Python scripts (`rlvr_en.py`, `benchmark_generator.py`, `sample_onpolicy_15b.py`, `build_study_datasets.py`, `run_ablation_train.py`, `eval_all_models.py`, `eval_budget_sensitivity.py`, `blind_judge_eval.py`, `analyze_and_plot.py`) and core `defensive-tds-mvp` static auditors.

## 3. Minting the Permanent Zenodo DOI
1. Sign in to [Zenodo](https://zenodo.org) using your `hobbyprogrammer5000@gmail.com` GitHub account.
2. Open **GitHub Settings** in Zenodo and toggle **ON** for the new repository.
3. On GitHub, publish release tag `v1.0.0` (e.g., `v1.0.0 — Preprint & Reproducibility Artifact`), optionally attaching `defensive_tds_rlaif_paper.pdf` and `M4_sft_dpo_15b` LoRA weights (`adapter_model.safetensors` + `adapter_config.json`).
4. Zenodo automatically snapshots the release, mints a permanent citable DOI (`10.5281/zenodo.xxxxxxx`), and indexes the preprint on OpenAIRE / Google Scholar.
5. (Optional) Upload `defensive_tds_rlaif_paper.pdf` as the primary preview file on the Zenodo record edit page so readers see the rendered two-column PDF directly in-browser.
