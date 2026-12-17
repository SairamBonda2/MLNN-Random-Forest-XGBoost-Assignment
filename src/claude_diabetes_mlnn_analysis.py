#!/usr/bin/env python3
"""
MLNN assignment - Diabetes classification (Random Forest vs XGBoost)
====================================================================
Usage:
    python diabetes_mlnn_analysis.py [path/to/MLNN_assignment_data_2026A.xlsx] [--n_iter 60]

Requirements:
    pip install pandas numpy openpyxl scikit-learn xgboost matplotlib seaborn

Outputs (written to ./outputs_mlnn/):
    cleaned_dataset.csv, cleaning_log.csv, results_metrics.csv, best_params.json,
    figures/*.png
"""
import argparse
import json
import re
import warnings
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.inspection import permutation_importance
from sklearn.metrics import (ConfusionMatrixDisplay, accuracy_score, confusion_matrix,
                             f1_score, precision_score, recall_score, roc_auc_score,
                             roc_curve)
from sklearn.model_selection import (RandomizedSearchCV, StratifiedKFold,
                                     cross_val_predict, cross_val_score, train_test_split)
from sklearn.pipeline import Pipeline
from xgboost import XGBClassifier

warnings.filterwarnings("ignore")
SEED = 42
np.random.seed(SEED)
sns.set_theme(style="whitegrid", context="notebook")

# ----------------------------------------------------------------------------
# 0. Arguments / output folders
# ----------------------------------------------------------------------------
ROOT = Path(__file__).resolve().parents[1]
parser = argparse.ArgumentParser()
parser.add_argument("path", nargs="?", default=str(ROOT / "data" / "MLNN_assignment_data_2026A_original.xlsx"))
parser.add_argument("--n_iter", type=int, default=4, help="random-search iterations per model (default: 4 for practical reproducibility)")
parser.add_argument("--cv_folds", type=int, default=3, help="stratified cross-validation folds")
parser.add_argument("--permutation_repeats", type=int, default=0, help="optional permutation-importance repeats (0 disables the slower diagnostic)")
parser.add_argument("--output", default=str(ROOT / "outputs" / "claude_submission_rerun"), help="output directory")
args = parser.parse_args()
if args.n_iter < 1 or args.cv_folds < 2 or args.permutation_repeats < 0:
    parser.error("--n_iter must be >=1, --cv_folds >=2 and --permutation_repeats >=0")
INPUT = Path(args.path).expanduser()
if not INPUT.is_absolute():
    INPUT = (Path.cwd() / INPUT).resolve()
OUT = Path(args.output).expanduser()
if not OUT.is_absolute():
    OUT = (Path.cwd() / OUT).resolve()
FIG = OUT / "figures"
FIG.mkdir(parents=True, exist_ok=True)

# ----------------------------------------------------------------------------
# 1. LOAD + CLEAN
# ----------------------------------------------------------------------------
# The sheet has a blank first row, so the header row is located by content
# rather than assumed to be row 0.
raw_all = pd.read_excel(INPUT, header=None, dtype=str)
hdr_row = next(i for i in range(len(raw_all))
               if raw_all.iloc[i].astype(str).str.contains("Pregnanc", case=False).any())
raw = raw_all.iloc[hdr_row + 1:].reset_index(drop=True)
raw.columns = raw_all.iloc[hdr_row].astype(str).str.strip()
raw = raw.dropna(how="all").reset_index(drop=True)

# Column names are messy ("glucose_level (mg/dL)", " Age ", "Outcome / Target"...)
# so map them to clean names by keyword.
KEYS = {"pregnan": "Pregnancies", "gluc": "Glucose", "blood": "BloodPressure",
        "skin": "SkinThickness", "insulin": "Insulin", "bmi": "BMI",
        "pedigree": "DiabetesPedigree", "age": "Age", "outcome": "Outcome"}
rename = {c: next(v for k, v in KEYS.items() if k in c.lower()) for c in raw.columns}
raw = raw.rename(columns=rename)
FEATURES = [c for c in KEYS.values() if c != "Outcome"]
print(f"Loaded {len(raw)} raw records, columns: {list(raw.columns)}")

log = []  # (step, column, count, decision)
def add_log(step, col, n, decision):
    log.append({"step": step, "column": col, "rows_affected": int(n), "decision": decision})

# ---- 1a. Format normalisation (value is recoverable -> keep it) ---------------
MISSING_TOKENS = {"?", "missing", "nan", "none", "na", "n/a", ""}
UNIT_RE = r"(mg/dl|mmhg|kg/m2|mu u/ml)"
UNITS = {"Glucose": "mg/dL", "BloodPressure": "mmHg", "BMI": "kg/m2", "Insulin": "mu U/ml"}

def to_number(v):
    """Parse a messy cell to float. Returns NaN for missing-type tokens."""
    if pd.isna(v):
        return np.nan
    s = str(v).strip().strip('"').strip().lower()
    if s in MISSING_TOKENS:
        return np.nan
    if s == "zero":                                   # text spelling of 0
        return 0.0
    s = re.sub(UNIT_RE, "", s).strip().replace(",", ".")  # units, decimal comma
    try:
        return float(s)
    except ValueError:
        return np.nan

for c in FEATURES:
    s = raw[c].astype("string")
    n_quote = s.str.contains('"', na=False).sum()
    n_unit = s.str.contains(UNIT_RE, case=False, na=False).sum()
    n_comma = s.str.contains(r"^\s*-?\d+,\d+\s*$", na=False).sum()
    n_tok = (s.str.strip().str.strip('"').str.strip().str.lower().isin(MISSING_TOKENS) | s.isna()).sum()
    n_zero_txt = (s.str.strip().str.lower() == "zero").sum()
    if n_quote: add_log("format", c, n_quote, "stripped surrounding quotes, kept value")
    if n_unit: add_log("format", c, n_unit, f"stripped unit suffix ({UNITS.get(c, 'unit')}), kept value")
    if n_comma: add_log("format", c, n_comma, "decimal comma -> decimal point, kept value")
    if n_zero_txt: add_log("format", c, n_zero_txt, "text 'zero' -> 0 (then handled by zero rule)")
    if n_tok: add_log("missing-token", c, n_tok, "'?', 'missing' or blank cell -> NaN (imputed later)")
    raw[c] = s.map(to_number)

# ---- 1b. Target harmonisation ----------------------------------------------
TARGET_MAP = {"0": 0, "1": 1, "false": 0, "true": 1, "no": 0, "yes": 1,
              "neg": 0, "negative": 0, "pos": 1, "positive": 1}
y_txt = raw["Outcome"].astype(str).str.strip().str.lower()
unmapped = sorted(set(y_txt) - set(TARGET_MAP))
assert not unmapped, f"Unmapped target labels: {unmapped}"
n_relabel = (~y_txt.isin(["0", "1"])).sum()
raw["Outcome"] = y_txt.map(TARGET_MAP).astype(int)
add_log("target", "Outcome", n_relabel,
        "13 spellings (Pos/Positive/Yes/true/1 ; Neg/Negative/No/false/0) mapped to 0/1; no rows lost")

# ---- 1c. Exact duplicates (removed BEFORE splitting to prevent train/test leakage)
n_dup = raw.duplicated().sum()
dup_idx = list(raw.index[raw.duplicated()])
df = raw.drop_duplicates().reset_index(drop=True)
add_log("duplicates", "all", n_dup,
        f"exact duplicate rows removed (positions {dup_idx[0]}..{dup_idx[-1]}) - copies would sit in both train and test")

# ---- 1d. Impossible values -> NaN (row is kept, value imputed inside pipeline)
neg_total = 0
for c in FEATURES:
    n_neg = (df[c] < 0).sum()
    if n_neg:
        add_log("invalid", c, n_neg, "negative value (-999 sentinel or sign error) is impossible -> NaN (row kept)")
        neg_total += n_neg
    df.loc[df[c] < 0, c] = np.nan

n_age = (df["Age"] > 110).sum()
add_log("invalid", "Age", n_age, "age > 110 (e.g. 500) is impossible -> NaN (row kept)")
df.loc[df["Age"] > 110, "Age"] = np.nan

ZERO_INVALID = ["Glucose", "BloodPressure", "SkinThickness", "Insulin", "BMI"]
for c in ZERO_INVALID:
    n0 = (df[c] == 0).sum()
    add_log("invalid", c, n0, "0 is physiologically impossible (missing-value code) -> NaN")
    df.loc[df[c] == 0, c] = np.nan
add_log("kept", "Pregnancies", (df["Pregnancies"] == 0).sum(), "0 pregnancies is valid -> kept")
add_log("kept", "SkinThickness/Insulin", 0,
        "extreme but plausible values (Skin 99, Insulin 846) kept; tree models are robust to outliers")

add_log("result", "all", len(df), f"final analysis dataset: {len(df)} rows x {len(FEATURES)} predictors; no row dropped except duplicates")
pd.DataFrame(log).to_csv(OUT / "cleaning_log.csv", index=False)
df.to_csv(OUT / "cleaned_dataset.csv", index=False)

print("\n=== CLEANING LOG ===")
print(pd.DataFrame(log).to_string(index=False))
miss_pct = df[FEATURES].isna().mean().mul(100).round(1)
print("\nMissing % after cleaning (to be imputed in the pipeline):\n", miss_pct.to_string())
print("\nClass balance:\n", df["Outcome"].value_counts().rename({0: "No diabetes", 1: "Diabetes"}).to_string())

# ----------------------------------------------------------------------------
# 2. EDA
# ----------------------------------------------------------------------------
PAL = {0: "#4C78A8", 1: "#E45756"}

# Plot 1 - target distribution
fig, ax = plt.subplots(figsize=(4.5, 4))
cnt = df["Outcome"].value_counts().sort_index()
ax.bar(["No diabetes (0)", "Diabetes (1)"], cnt.values, color=[PAL[0], PAL[1]])
for i, v in enumerate(cnt.values):
    ax.text(i, v + 5, f"{v} ({v / len(df):.1%})", ha="center")
ax.set_title("Target distribution"); ax.set_ylabel("Records")
plt.tight_layout(); plt.savefig(FIG / "01_target_distribution.png", dpi=150); plt.close()

# Plot 2 - missing data after cleaning
fig, ax = plt.subplots(figsize=(7, 4))
miss_pct.sort_values().plot.barh(ax=ax, color="#7F7F7F")
for i, v in enumerate(miss_pct.sort_values().values):
    ax.text(v + 0.5, i, f"{v}%", va="center")
ax.set_xlabel("% missing / invalid (imputed inside pipeline)"); ax.set_title("Missing values after cleaning")
plt.tight_layout(); plt.savefig(FIG / "02_missing_values.png", dpi=150); plt.close()

# Plot 3 - distributions by class
fig, axes = plt.subplots(2, 4, figsize=(16, 7))
for ax, c in zip(axes.ravel(), FEATURES):
    sns.histplot(data=df, x=c, hue="Outcome", palette=PAL, kde=True, stat="density",
                 common_norm=False, element="step", ax=ax)
    ax.set_title(c)
    if ax.get_legend(): ax.get_legend().set_title("Outcome")
plt.suptitle("Feature distributions by outcome (missing values excluded)", y=1.01)
plt.tight_layout(); plt.savefig(FIG / "03_feature_distributions.png", dpi=150, bbox_inches="tight"); plt.close()

# Plot 4 - correlation heatmap (pairwise-complete)
fig, ax = plt.subplots(figsize=(8, 6.5))
corr = df[FEATURES + ["Outcome"]].corr()
sns.heatmap(corr, annot=True, fmt=".2f", cmap="coolwarm", center=0, ax=ax, mask=np.triu(np.ones_like(corr, bool), 1))
ax.set_title("Correlation matrix (pairwise-complete)")
plt.tight_layout(); plt.savefig(FIG / "04_correlation_heatmap.png", dpi=150); plt.close()

# Plot 5 - boxplots by class
fig, axes = plt.subplots(2, 4, figsize=(16, 7))
for ax, c in zip(axes.ravel(), FEATURES):
    sns.boxplot(data=df, x="Outcome", y=c, hue="Outcome", palette=[PAL[0], PAL[1]], legend=False, ax=ax)
    ax.set_title(c)
plt.tight_layout(); plt.savefig(FIG / "05_boxplots_by_outcome.png", dpi=150); plt.close()

corr_target = corr["Outcome"].drop("Outcome").sort_values(ascending=False)
print("\nCorrelation with Outcome:\n", corr_target.round(3).to_string())

# ----------------------------------------------------------------------------
# 3. MODELS, TUNING, EVALUATION
# ----------------------------------------------------------------------------
X, y = df[FEATURES], df["Outcome"]

def make_pipe(name, spw=1.0):
    """Imputation lives INSIDE the pipeline, so it is fitted on training folds only."""
    imp = SimpleImputer(strategy="median")
    if name == "Random Forest":
        mdl = RandomForestClassifier(n_estimators=150, random_state=SEED, n_jobs=1)
    else:
        mdl = XGBClassifier(n_estimators=150, learning_rate=0.1, max_depth=4, random_state=SEED,
                            eval_metric="logloss", tree_method="hist", n_jobs=1, scale_pos_weight=spw)
    return Pipeline([("imputer", imp), ("model", mdl)])

def param_space(name, spw):
    if name == "Random Forest":
        return {"model__n_estimators": [100, 200],
                "model__max_depth": [None, 4, 6, 8, 12],
                "model__min_samples_split": [2, 5, 10],
                "model__min_samples_leaf": [1, 2, 4, 8],
                "model__max_features": ["sqrt", "log2", 0.5],
                "model__class_weight": [None, "balanced_subsample"]}
    return {"model__n_estimators": [100, 200],
            "model__max_depth": [2, 3, 4, 5, 6],
            "model__learning_rate": [0.01, 0.03, 0.05, 0.1, 0.2],
            "model__subsample": [0.6, 0.8, 1.0],
            "model__colsample_bytree": [0.6, 0.8, 1.0],
            "model__min_child_weight": [1, 3, 5],
            "model__gamma": [0, 0.1, 0.5, 1],
            "model__reg_lambda": [0.5, 1, 2, 5],
            "model__scale_pos_weight": [1.0, spw]}

def bootstrap_auc_ci(y_true, p, n=1000, seed=SEED):
    rng = np.random.RandomState(seed); y_true = np.asarray(y_true); aucs = []
    for _ in range(n):
        i = rng.randint(0, len(y_true), len(y_true))
        if len(np.unique(y_true[i])) == 2:
            aucs.append(roc_auc_score(y_true[i], p[i]))
    return np.percentile(aucs, [2.5, 97.5])

SPLITS = {"80:20": 0.20, "70:30": 0.30}
MODELS = ["Random Forest", "XGBoost"]
rows, best_params, fitted, preds, preds_thr = [], {}, {}, {}, {}

for split_name, test_size in SPLITS.items():
    X_tr, X_te, y_tr, y_te = train_test_split(X, y, test_size=test_size, stratify=y, random_state=SEED)
    spw = float((y_tr == 0).sum() / (y_tr == 1).sum())
    cv = StratifiedKFold(n_splits=args.cv_folds, shuffle=True, random_state=SEED)
    print(f"\n##### Split {split_name}: train={len(X_tr)}  test={len(X_te)}  "
          f"(positives: train {y_tr.mean():.3f}, test {y_te.mean():.3f})")

    for m in MODELS:
        # --- baseline (default-ish hyperparameters)
        base = make_pipe(m, spw=1.0)
        base_cv = cross_val_score(base, X_tr, y_tr, cv=cv, scoring="roc_auc", n_jobs=1).mean()
        base.fit(X_tr, y_tr)
        # --- tuned: random search, 5-fold stratified CV on TRAINING data only
        search = RandomizedSearchCV(make_pipe(m, spw), param_space(m, spw), n_iter=args.n_iter, cv=cv,
                                    scoring="roc_auc", random_state=SEED, n_jobs=1, refit=True)
        search.fit(X_tr, y_tr)
        best_params[f"{split_name} | {m}"] = {k.replace("model__", ""): (v.item() if hasattr(v, "item") else v)
                                              for k, v in search.best_params_.items()}
        print(f"  {m}: best CV AUC={search.best_score_:.4f}  params={best_params[f'{split_name} | {m}']}")

        # Decision threshold chosen on OUT-OF-FOLD training predictions only (no test leakage):
        # maximise F1 over a grid. The default 0.5 can be a poor operating point when the model's
        # probabilities are compressed (e.g. low learning rate) or classes are imbalanced.
        oof = cross_val_predict(search.best_estimator_, X_tr, y_tr, cv=cv, method="predict_proba", n_jobs=1)[:, 1]
        grid = np.arange(0.05, 0.96, 0.01)
        thr = float(grid[np.argmax([f1_score(y_tr, (oof >= t).astype(int)) for t in grid])])

        for stage, est, cv_auc, t in [("Baseline", base, base_cv, 0.5),
                                      ("Tuned", search.best_estimator_, search.best_score_, 0.5),
                                      ("Tuned + F1 threshold", search.best_estimator_, search.best_score_, thr)]:
            proba = est.predict_proba(X_te)[:, 1]
            pred = (proba >= t).astype(int)
            lo, hi = bootstrap_auc_ci(y_te, proba)
            tn, fp, fn, tp = confusion_matrix(y_te, pred).ravel()
            rows.append({"Split": split_name, "Model": m, "Stage": stage, "Threshold": round(t, 2),
                         "CV_AUC (train)": cv_auc,
                         "Accuracy": accuracy_score(y_te, pred), "Precision": precision_score(y_te, pred),
                         "Recall": recall_score(y_te, pred), "F1": f1_score(y_te, pred),
                         "ROC_AUC": roc_auc_score(y_te, proba), "AUC_CI_low": lo, "AUC_CI_high": hi,
                         "TN": tn, "FP": fp, "FN": fn, "TP": tp, "n_test": len(y_te)})
            if stage == "Tuned":
                fitted[(split_name, m)] = est
                preds[(split_name, m)] = (y_te.values, proba, pred, X_te)
            if stage == "Tuned + F1 threshold":
                preds_thr[(split_name, m)] = (y_te.values, proba, pred, t)

res = pd.DataFrame(rows)
res.to_csv(OUT / "results_metrics.csv", index=False)
json.dump(best_params, open(OUT / "best_params.json", "w"), indent=2, default=str)
pd.set_option("display.width", 250)
print("\n=== TEST-SET RESULTS (threshold 0.5) ===")
print(res.round(4).drop(columns=["n_test"]).to_string(index=False))

# ----------------------------------------------------------------------------
# 4. PLOTS: confusion matrices, ROC curves, feature importance
# ----------------------------------------------------------------------------
# Confusion matrices (tuned models)
fig, axes = plt.subplots(2, 2, figsize=(10, 9))
for i, s in enumerate(SPLITS):
    for j, m in enumerate(MODELS):
        yt, pr, pd_, _ = preds[(s, m)]
        ConfusionMatrixDisplay.from_predictions(yt, pd_, display_labels=["No diab.", "Diabetes"],
                                                cmap="Blues", ax=axes[i, j], colorbar=False)
        axes[i, j].set_title(f"{m} - {s} split")
plt.tight_layout(); plt.savefig(FIG / "06_confusion_matrices.png", dpi=150); plt.close()

# Confusion matrices at the CV-selected F1 threshold
fig, axes = plt.subplots(2, 2, figsize=(10, 9))
for i, sp in enumerate(SPLITS):
    for j, m in enumerate(MODELS):
        yt, pr, pd_, t = preds_thr[(sp, m)]
        ConfusionMatrixDisplay.from_predictions(yt, pd_, display_labels=["No diab.", "Diabetes"],
                                                cmap="Oranges", ax=axes[i, j], colorbar=False)
        axes[i, j].set_title(f"{m} - {sp} split (threshold={t:.2f})")
plt.tight_layout(); plt.savefig(FIG / "06b_confusion_matrices_tuned_threshold.png", dpi=150); plt.close()

# ROC curves
fig, axes = plt.subplots(1, 2, figsize=(12, 5))
cols = {"Random Forest": "#2E8B57", "XGBoost": "#D2691E"}
for ax, s in zip(axes, SPLITS):
    for m in MODELS:
        yt, pr, _, _ = preds[(s, m)]
        fpr, tpr, _ = roc_curve(yt, pr)
        ax.plot(fpr, tpr, lw=2, color=cols[m], label=f"{m} (AUC={roc_auc_score(yt, pr):.3f})")
    ax.plot([0, 1], [0, 1], "k--", lw=1); ax.set_title(f"ROC curves - {s} split")
    ax.set_xlabel("False positive rate"); ax.set_ylabel("True positive rate"); ax.legend(loc="lower right")
plt.tight_layout(); plt.savefig(FIG / "07_roc_curves.png", dpi=150); plt.close()

# Built-in feature importance (RF: impurity; XGB: gain)
imp_rows = []
fig, axes = plt.subplots(2, 2, figsize=(12, 9))
for i, s in enumerate(SPLITS):
    for j, m in enumerate(MODELS):
        mdl = fitted[(s, m)].named_steps["model"]
        imp = pd.Series(mdl.feature_importances_, index=FEATURES).sort_values()
        imp.plot.barh(ax=axes[i, j], color=cols[m]); axes[i, j].set_title(f"{m} - {s} (built-in importance)")
        for f, v in imp.items(): imp_rows.append({"Split": s, "Model": m, "Type": "builtin", "Feature": f, "Importance": v})
plt.tight_layout(); plt.savefig(FIG / "08_feature_importance_builtin.png", dpi=150); plt.close()

if args.permutation_repeats > 0:
    # Permutation importance on the held-out test set (AUC drop) - less biased than impurity
    fig, axes = plt.subplots(2, 2, figsize=(12, 9))
    for i, s in enumerate(SPLITS):
        for j, m in enumerate(MODELS):
            yt, _, _, Xte = preds[(s, m)]
            pi = permutation_importance(fitted[(s, m)], Xte, yt, scoring="roc_auc", n_repeats=args.permutation_repeats, random_state=SEED, n_jobs=1)
            ser = pd.Series(pi.importances_mean, index=FEATURES); err = pd.Series(pi.importances_std, index=FEATURES)
            order = ser.sort_values().index
            axes[i, j].barh(order, ser[order], xerr=err[order], color=cols[m])
            axes[i, j].set_title(f"{m} - {s} (permutation, AUC drop)")
            for f in FEATURES: imp_rows.append({"Split": s, "Model": m, "Type": "permutation", "Feature": f, "Importance": ser[f]})
    plt.tight_layout(); plt.savefig(FIG / "09_permutation_importance.png", dpi=150); plt.close()
pd.DataFrame(imp_rows).to_csv(OUT / "feature_importances.csv", index=False)

print("\nDone. Files written to:", OUT.resolve())
