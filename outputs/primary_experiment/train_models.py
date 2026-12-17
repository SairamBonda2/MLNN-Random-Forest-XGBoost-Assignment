"""
MLNN 2026A: Random Forest vs XGBoost
Reproducible binary-classification experiment.
Run: python train_models.py
Dependencies: pandas, numpy, scikit-learn, xgboost, scipy, matplotlib, joblib
"""
import os, json
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split, RandomizedSearchCV, StratifiedKFold
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (accuracy_score, precision_score, recall_score,
                             f1_score, roc_auc_score, confusion_matrix)
from xgboost import XGBClassifier
import joblib

RANDOM_STATE = 42
DATA_PATH = "MLNN_cleaned_dataset.csv"
OUT_DIR = "model_outputs"
os.makedirs(OUT_DIR, exist_ok=True)

df = pd.read_csv(DATA_PATH)
feature_cols = [c for c in df.columns if c not in ["Outcome", "Outcome_Label"]]
X = df[feature_cols].apply(pd.to_numeric, errors="coerce")
y = pd.to_numeric(df["Outcome"], errors="coerce").astype(int)

cv = StratifiedKFold(n_splits=3, shuffle=True, random_state=RANDOM_STATE)
models = {
    "Random Forest": (
        Pipeline([("imputer", SimpleImputer(strategy="median")),
                  ("model", RandomForestClassifier(random_state=RANDOM_STATE,
                                                   class_weight="balanced", n_jobs=-1))]),
        {"model__n_estimators": [200, 300, 500],
         "model__max_depth": [None, 4, 6, 10, 14],
         "model__min_samples_split": [2, 5, 10],
         "model__min_samples_leaf": [1, 2, 4],
         "model__max_features": ["sqrt", 0.7]}
    ),
    "XGBoost": (
        Pipeline([("imputer", SimpleImputer(strategy="median")),
                  ("model", XGBClassifier(objective="binary:logistic",
                                          eval_metric="logloss", random_state=RANDOM_STATE,
                                          n_jobs=-1, tree_method="hist"))]),
        {"model__n_estimators": [150, 250, 400],
         "model__max_depth": [2, 3, 4, 5],
         "model__learning_rate": [0.02, 0.05, 0.1],
         "model__subsample": [0.75, 0.9, 1.0],
         "model__colsample_bytree": [0.75, 0.9, 1.0],
         "model__min_child_weight": [1, 3, 5],
         "model__reg_lambda": [1, 3, 5]}
    )
}

rows = []
for split, test_size in [("80:20", 0.20), ("70:30", 0.30)]:
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=test_size, stratify=y, random_state=RANDOM_STATE)
    for name, (pipeline, params) in models.items():
        search = RandomizedSearchCV(
            pipeline, params, n_iter=8, scoring="f1", cv=cv,
            random_state=RANDOM_STATE, n_jobs=-1, refit=True)
        search.fit(X_train, y_train)
        best = search.best_estimator_
        pred = best.predict(X_test)
        prob = best.predict_proba(X_test)[:, 1]
        cm = confusion_matrix(y_test, pred, labels=[0, 1])
        rows.append({
            "Split": split, "Model": name,
            "Accuracy": accuracy_score(y_test, pred),
            "Precision": precision_score(y_test, pred, zero_division=0),
            "Recall": recall_score(y_test, pred, zero_division=0),
            "F1": f1_score(y_test, pred, zero_division=0),
            "ROC_AUC": roc_auc_score(y_test, prob),
            "CV_Best_F1": search.best_score_,
            "Best_Parameters": json.dumps(search.best_params_, sort_keys=True)
        })
        fig, ax = plt.subplots(figsize=(5, 4))
        im = ax.imshow(cm)
        ax.set_title(f"{name} — {split}")
        ax.set_xlabel("Predicted"); ax.set_ylabel("Actual")
        ax.set_xticks([0,1], ["Negative","Positive"])
        ax.set_yticks([0,1], ["Negative","Positive"])
        for i in range(2):
            for j in range(2): ax.text(j, i, str(cm[i,j]), ha="center", va="center")
        fig.colorbar(im, ax=ax)
        fig.tight_layout()
        fig.savefig(os.path.join(OUT_DIR, f"cm_{name.lower().replace(' ','_')}_{split}.png"))
        plt.close(fig)
        joblib.dump(best, os.path.join(OUT_DIR, f"{name.lower().replace(' ','_')}_{split}.joblib"))

    pd.DataFrame(rows).to_csv(os.path.join(OUT_DIR, "model_comparison.csv"), index=False)
print(pd.DataFrame(rows).to_string(index=False))
