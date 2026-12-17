# Validation summary

Validation date: 17 December 2026

## Static checks

- `python -m compileall -q src` completed successfully for all three Python scripts.
- The original workbook, cleaned dataset, separate code tracks and both prompt PDFs are included.
- The cleaned modelling table contains 776 rows; eight exact duplicate records are removed before the primary split, leaving 768 unique observations. The deduplicated target distribution is 500 negative (65.10%) and 268 positive (34.90%).
- The revised report PDF was regenerated from the editable DOCX. It is five pages, uses 12pt Arial body text, includes three EDA plots (class distribution, feature distributions and correlation matrix), model comparison plots and primary 80:20 confusion matrices.

## Executed primary experiments

Both full primary runs completed with eight randomized configurations per model/split, three-fold stratified cross-validation and seed 42:

| Track | Command | Dataset | Status |
|---|---|---:|---|
| Primary | `python src/primary_experiment_train.py --n-iter 8` | 768 unique rows | Completed |
| Duplicate-retention sensitivity | `python src/primary_experiment_train.py --keep-duplicates --n-iter 8` | 776 rows | Completed |

The generated `model_comparison.csv` files and plots are stored under `outputs/primary_experiment/generated/deduplicated_primary/` and `outputs/primary_experiment/generated/all_rows_sensitivity/`.

## GenAI-specific script checks

- ChatGPT-attributed script: syntax compilation passed. A reduced smoke run (`--search-iterations 1 --cv-folds 2`) completed and generated metrics and plots under `outputs/chatgpt_submission_smoke/`. This confirms the reduced run path, not the full default search.
- Claude-attributed script: syntax compilation passed. A reduced smoke attempt (`--n_iter 1 --cv_folds 2`) generated the cleaning log, cleaned data and EDA figures, but exceeded the available execution window before producing a complete model-metrics file. It is therefore not marked as a successful end-to-end execution. Run it in the submission environment and confirm clean completion before claiming it was fully validated.

## GenAI conversation evidence

The supplied ChatGPT and Claude prompt PDFs are included (7 pages and 6 pages respectively, with extractable text). Page counts and extractable text alone cannot establish that they contain every genuine prompt and response. The student must open both PDFs and confirm they are complete, unaltered exports of the actual conversations. Do not reconstruct or edit prompt evidence.

## Interpretation and reproducibility

The ChatGPT and Claude tracks differ in data cleaning, duplicate policy, scoring, tuning budgets and diagnostic methods. Their numerical metrics are not a controlled head-to-head comparison. The report therefore compares observable implementation characteristics and does not declare a numerical GenAI winner. See the README for the exact reproduction commands and primary/sensitivity result tables.
