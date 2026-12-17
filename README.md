# MLNN 2026A – Diabetes Outcome Classification

**Student:** Sairam Bonda  
**Student ID:** 25035563  
**GitHub:** https://github.com/SairamBonda2/MLNN-Random-Forest-XGBoost-Assignment

This repository contains the original assignment analyses and a reproducible primary experiment comparing Random Forest and XGBoost on the supplied diabetes-outcome dataset. The three tracks remain separate because their cleaning choices, tuning objectives and validation procedures differ.

## Repository layout

- `src/primary_experiment_train.py` – primary Random Forest/XGBoost comparison, plus a deduplicated sensitivity run.
- `src/chatgpt_mlnn_analysis.py` – ChatGPT-attributed analysis script with robust input/output paths and a practical randomized-search execution profile.
- `src/claude_diabetes_mlnn_analysis.py` – Claude-attributed analysis script with robust paths, out-of-fold threshold selection and optional permutation importance.
- `data/` – original workbook and the cleaned dataset used by the primary run.
- `outputs/primary_experiment/` – original supplied primary outputs.
- `outputs/primary_experiment/generated/deduplicated_primary/` – corrected primary run after removing 8 exact duplicate rows (768 remain).
- `outputs/primary_experiment/generated/all_rows_sensitivity/` – duplicate-retention sensitivity run on all 776 rows.
- `outputs/chatgpt_submission/` and `outputs/claude_submission/` – outputs supplied in the original archive.
- `outputs/chatgpt_submission_rerun/` and `outputs/claude_submission_rerun/` – fresh executions of the corrected scripts.
- `prompts/` – supplied ChatGPT and Claude conversation PDFs.
- `docs/` – five-page report (within the six-page limit), appendices, methodology notes and checklist.

## Environment setup

Python 3.10+ is recommended. From the repository root:

```bash
python -m venv .venv
# macOS/Linux
source .venv/bin/activate
# Windows PowerShell: .venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
pip install -r requirements.txt
```

The environment used for the validation run is recorded in `docs/environment_versions.txt`. Validation status and limitations are recorded in `docs/validation_summary.md`.

## Reproduce the primary experiment

```bash
python src/primary_experiment_train.py
python src/primary_experiment_train.py --keep-duplicates
```

The default command removes 8 exact duplicate records before splitting and runs the primary analysis on 768 unique rows. The deduplicated target contains 500 negative (65.1%) and 268 positive (34.9%) observations. The `--keep-duplicates` command retains all 776 rows as a sensitivity analysis. Both runs use stratified 80:20 and 70:30 holdouts, three-fold stratified cross-validation, and 8 randomized hyperparameter configurations per model and split. Outputs are saved under `outputs/primary_experiment/generated/deduplicated_primary/` and `outputs/primary_experiment/generated/all_rows_sensitivity/`, respectively.

Use `--n-iter N` to change the randomized search budget. The reported primary results use `--n-iter 8`.

## Run the ChatGPT-attributed script

```bash
python src/chatgpt_mlnn_analysis.py
```

By default, the script reads `data/MLNN_assignment_data_2026A_original.xlsx` and writes to `outputs/chatgpt_submission_rerun/`. To choose another workbook or output folder:

```bash
python src/chatgpt_mlnn_analysis.py path/to/workbook.xlsx --output path/to/results --search-iterations 6 --cv-folds 3
```

The corrected execution profile uses randomized hyperparameter search (6 configurations by default) and three-fold stratified CV to keep execution practical. A reduced validation run with one configuration and two folds completed successfully and generated metrics and plots in `outputs/chatgpt_submission_smoke/`. The supplied rerun outputs are retained, but run the full default script in the final submission environment and confirm a clean exit before submission. This smoke test is not a replacement for the originally supplied ChatGPT result set. The original supplied outputs remain under `outputs/chatgpt_submission/`.

## Run the Claude-attributed script

```bash
python src/claude_diabetes_mlnn_analysis.py
```

By default, it reads the original workbook and writes to `outputs/claude_submission_rerun/`. The practical default is four randomized configurations per model and three-fold CV. A reduced validation attempt with one configuration and two folds generated cleaning and EDA outputs but did not complete model evaluation within the available execution window; therefore, the Claude script is syntax-checked but not certified as a completed end-to-end run. For example:

```bash
python src/claude_diabetes_mlnn_analysis.py data/MLNN_assignment_data_2026A_original.xlsx --n_iter 4 --cv_folds 3
```

Permutation importance is an optional, slower diagnostic and is disabled by default. Enable it with `--permutation_repeats 5`. The supplied original Claude outputs remain under `outputs/claude_submission/`. The earlier validation recorded that the rerun wrote outputs but did not return before the execution time limit; confirm a clean exit in your submission environment.

## Primary results and interpretation

The corrected deduplicated primary run produced the following metrics:

| Split | Model | Accuracy | Precision | Recall | F1 | ROC-AUC |
|---|---|---:|---:|---:|---:|---:|
| 80:20 | Random Forest | 0.7208 | 0.5797 | 0.7407 | 0.6504 | 0.8022 |
| 80:20 | XGBoost | 0.7468 | 0.6415 | 0.6296 | 0.6355 | 0.8157 |
| 70:30 | Random Forest | 0.7446 | 0.6170 | 0.7160 | 0.6629 | 0.8260 |
| 70:30 | XGBoost | 0.7316 | 0.6338 | 0.5556 | 0.5921 | 0.8263 |

Random Forest has higher F1 and recall in both deduplicated holdouts; XGBoost has slightly higher ROC-AUC in both splits and higher precision. The duplicate-retention sensitivity results (776 rows) are:

| Split | Model | F1 | ROC-AUC |
|---|---|---:|---:|
| 80:20 | Random Forest | 0.6774 | 0.8184 |
| 80:20 | XGBoost | 0.6226 | 0.8261 |
| 70:30 | Random Forest | 0.6509 | 0.8154 |
| 70:30 | XGBoost | 0.5793 | 0.8133 |

These sensitivity metrics must not be mixed with the deduplicated primary metrics above. This is a small tabular dataset and the results are exploratory, not clinical validation.

## Important methodological notes

- The target is `Outcome` (0/1); positive class is `Outcome=1`.
- Zero values in Glucose, BloodPressure, SkinThickness, Insulin and BMI are treated as missing in the primary cleaning approach; zero Pregnancies is retained.
- Median imputation is inside each model pipeline to avoid fitting imputation statistics on held-out data.
- The primary analysis removes 8 exact duplicate rows before splitting. A separate 776-row duplicate-retention sensitivity run is retained; never mix its metrics with the 768-row primary results.
- ChatGPT and Claude outputs are not a controlled head-to-head benchmark because their preprocessing, split evaluation, tuning budgets and scoring objectives differ.
- The AI-generated source analyses and prompt PDFs are retained as separate evidence. Any execution-path or runtime adjustments are documented above.

## Academic integrity and GenAI evidence

The assignment permits GenAI use but requires evidence of the student's own prompts and outputs. Review both PDFs in `prompts/` and ensure they are complete conversation exports, including report-writing prompts if AI helped create the report. Explain and critically evaluate any AI-generated code changes in the submitted work. The student remains responsible for validating all claims and results.

## GitHub

Repository: https://github.com/SairamBonda2/MLNN-Random-Forest-XGBoost-Assignment

Upload the complete repository contents and confirm the repository is accessible to the examiner before submission.
