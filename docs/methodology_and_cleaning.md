# Methodology and cleaning notes

## Primary experiment

The supplied cleaned table contains 776 rows, eight predictors and binary `Outcome`. It includes eight exact duplicate records. The corrected primary analysis removes exact duplicates before any train/test split, leaving 768 unique rows. The 776-row run is retained only as a sensitivity analysis.

The primary pipeline uses median imputation inside a scikit-learn `Pipeline`, so imputation statistics are fitted within each training fold. `Outcome=1` is the positive class. Zero values in Glucose, BloodPressure, SkinThickness, Insulin and BMI are treated as missing; zero Pregnancies is valid and retained. The split seed is 42, with stratified 80:20 and 70:30 holdouts and three-fold stratified CV. RandomizedSearchCV selects by F1 with eight configurations per model/split.

## Corrected primary results (768 unique rows)

| Split | Model | Accuracy | Precision | Recall | F1 | ROC-AUC |
|---|---|---:|---:|---:|---:|---:|
| 80:20 | Random Forest | 0.7208 | 0.5797 | 0.7407 | 0.6504 | 0.8022 |
| 80:20 | XGBoost | 0.7468 | 0.6415 | 0.6296 | 0.6355 | 0.8157 |
| 70:30 | Random Forest | 0.7446 | 0.6170 | 0.7160 | 0.6629 | 0.8260 |
| 70:30 | XGBoost | 0.7316 | 0.6338 | 0.5556 | 0.5921 | 0.8263 |

Random Forest has higher F1 and recall at both splits. XGBoost has higher precision and marginally higher ROC-AUC. The 70:30 split gives RF its highest F1 (0.6629); the difference between split results illustrates sensitivity to the holdout composition.

## Duplicate-retention sensitivity (776 rows)

| Split | Random Forest F1 | XGBoost F1 |
|---|---:|---:|
| 80:20 | 0.6774 | 0.6226 |
| 70:30 | 0.6509 | 0.5793 |

The original 80:20 RF F1 falls from 0.6774 with duplicate retention to 0.6504 after deduplication. The duplicate handling therefore materially affects the estimate.

## Separate GenAI tracks

The ChatGPT- and Claude-attributed scripts are preserved separately. They differ in preprocessing, duplicate handling, hyperparameter search, scoring objectives and diagnostic procedures. Their original output metrics are not a controlled head-to-head model comparison. The report compares observable implementation characteristics and explicitly treats model-performance superiority between tools as inconclusive.
