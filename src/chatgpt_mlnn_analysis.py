#!/usr/bin/env python
"""
University of Hertfordshire MLNN assignment: diabetes Outcome classification.
Run:
    python mlnn_analysis.py "MLNN_assignment_data_2026A.xlsx" --output results
Dependencies:
    pandas, numpy, openpyxl, scikit-learn, xgboost, matplotlib
The script uses the first non-empty row as headers, cleans mixed numeric/target
formats, retains all records, and median-imputes inside CV-fitted pipelines.
"""
import argparse, re, json
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split, StratifiedKFold, RandomizedSearchCV
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (accuracy_score, precision_score, recall_score,
                             f1_score, roc_auc_score, confusion_matrix,
                             ConfusionMatrixDisplay, RocCurveDisplay)

FEATURES = ['Pregnancies', 'Glucose', 'BloodPressure', 'SkinThickness',
            'Insulin', 'BMI', 'DiabetesPedigreeFunction', 'Age']
ZERO_IS_MISSING = ['Glucose', 'BloodPressure', 'SkinThickness', 'Insulin', 'BMI']
POSITIVE = {'1', '1.0', 'yes', 'y', 'true', 'positive', 'pos'}
NEGATIVE = {'0', '0.0', 'no', 'n', 'false', 'negative', 'neg'}

def parse_number(value):
    """Parse numeric strings, decimal commas and units; return NaN if invalid."""
    if pd.isna(value):
        return np.nan
    s = str(value).strip().strip('"').strip("'").lower()
    if s in {'', '?', 'missing', 'na', 'n/a', 'nan', 'none', 'null'}:
        return np.nan
    if s == 'zero':
        return 0.0
    s = s.replace(',', '.')
    match = re.search(r'[-+]?\d*\.?\d+(?:[eE][-+]?\d+)?', s)
    return float(match.group()) if match else np.nan

def load_and_clean(path):
    # This workbook has a blank first row and the actual column names on row 2.
    raw = pd.read_excel(path, header=None, dtype=object)
    nonempty_rows = raw.dropna(how='all')
    headers = nonempty_rows.iloc[0].tolist()
    frame = nonempty_rows.iloc[1:].copy()
    frame.columns = [str(c).strip() for c in headers]
    if frame.shape[1] != 9:
        raise ValueError(f'Expected 8 predictors + target (9 columns); got {frame.shape[1]}')
    X_raw = frame.iloc[:, :8].copy()
    X_raw.columns = FEATURES
    X = pd.DataFrame({c: X_raw[c].map(parse_number) for c in FEATURES})
    # Zero is a valid value for pregnancies, but physiologically implausible
    # for these five clinical measurements; treat it as missing for imputation.
    for c in ZERO_IS_MISSING:
        X.loc[X[c] == 0, c] = np.nan
    target_raw = frame.iloc[:, 8].astype(str).str.strip().str.lower()
    y = target_raw.map(lambda v: 1 if v in POSITIVE else (0 if v in NEGATIVE else np.nan))
    if y.isna().any():
        bad = sorted(target_raw[y.isna()].unique().tolist())
        raise ValueError(f'Unmapped target labels: {bad}')
    y = y.astype(int)
    return frame, X, y

def main():
    parser = argparse.ArgumentParser()
    root = Path(__file__).resolve().parents[1]
    parser.add_argument('workbook', nargs='?', default=str(root / 'data' / 'MLNN_assignment_data_2026A_original.xlsx'))
    parser.add_argument('--output', default=str(root / 'outputs' / 'chatgpt_submission_rerun'))
    parser.add_argument('--search-iterations', type=int, default=6, help='Randomised hyperparameter configurations per model/split')
    parser.add_argument('--cv-folds', type=int, default=3, help='Stratified CV folds')
    args = parser.parse_args()
    if args.search_iterations < 1 or args.cv_folds < 2:
        parser.error('--search-iterations must be >=1 and --cv-folds must be >=2')
    workbook = Path(args.workbook).expanduser()
    if not workbook.is_absolute():
        workbook = (Path.cwd() / workbook).resolve()
    out = Path(args.output).expanduser()
    if not out.is_absolute():
        out = (Path.cwd() / out).resolve()
    out.mkdir(parents=True, exist_ok=True)
    original, X, y = load_and_clean(workbook)
    pd.concat([X, y.rename('Outcome')], axis=1).to_csv(out/'cleaned_dataset.csv', index=False)

    # EDA plots
    counts = y.value_counts().sort_index()
    fig, ax = plt.subplots(figsize=(6,4))
    ax.bar(['Negative (0)', 'Positive (1)'], [counts.get(0,0), counts.get(1,0)])
    ax.set(title='Outcome class distribution', ylabel='Records')
    fig.tight_layout(); fig.savefig(out/'eda_outcome_distribution.png', dpi=180); plt.close(fig)

    fig, axes = plt.subplots(2,4,figsize=(14,7))
    for ax, col in zip(axes.flat, FEATURES):
        ax.hist(X[col].dropna(), bins=25, edgecolor='black')
        ax.set_title(col); ax.set_ylabel('Count')
    fig.tight_layout(); fig.savefig(out/'eda_feature_distributions.png', dpi=180); plt.close(fig)

    corr = pd.concat([X, y.rename('Outcome')], axis=1).corr()
    fig, ax = plt.subplots(figsize=(9,7))
    im = ax.imshow(corr, cmap='coolwarm', vmin=-1, vmax=1)
    ax.set_xticks(range(len(corr.columns)), corr.columns, rotation=45, ha='right')
    ax.set_yticks(range(len(corr.columns)), corr.columns)
    for i in range(len(corr)):
        for j in range(len(corr)):
            ax.text(j,i,f'{corr.iloc[i,j]:.2f}',ha='center',va='center',fontsize=7)
    fig.colorbar(im, ax=ax); ax.set_title('Correlation matrix (before imputation)')
    fig.tight_layout(); fig.savefig(out/'eda_correlation_matrix.png', dpi=180); plt.close(fig)

    fig, ax = plt.subplots(figsize=(7,5))
    for cls, label in [(0,'Negative'),(1,'Positive')]:
        mask = y == cls
        ax.scatter(X.loc[mask,'Glucose'], X.loc[mask,'BMI'], alpha=.55, s=22, label=label)
    ax.set(xlabel='Glucose (mg/dL)', ylabel='BMI', title='Glucose vs BMI by Outcome')
    ax.legend(); fig.tight_layout()
    fig.savefig(out/'eda_glucose_bmi_scatter.png', dpi=180); plt.close(fig)

    grids = {
      'Random Forest': {
        'model__n_estimators':[200,400], 'model__max_depth':[None,10],
        'model__min_samples_leaf':[1,3], 'model__max_features':['sqrt']},
      'XGBoost': {
        'model__n_estimators':[150,300], 'model__max_depth':[2,3],
        'model__learning_rate':[0.05,0.1], 'model__subsample':[0.8],
        'model__colsample_bytree':[0.8]}
    }
    def pipeline(name):
        if name == 'Random Forest':
            model = RandomForestClassifier(random_state=42, class_weight='balanced', n_jobs=1)
        else:
            from xgboost import XGBClassifier
            model = XGBClassifier(random_state=42, eval_metric='logloss', n_jobs=1,
                                  scale_pos_weight=1, tree_method='hist')
        return Pipeline([('imputer', SimpleImputer(strategy='median')), ('model', model)])

    rows = []
    fitted = {}
    for split, test_size in [('80:20',.20),('70:30',.30)]:
        X_train, X_test, y_train, y_test = train_test_split(
            X, y, test_size=test_size, random_state=42, stratify=y)
        for name in ['Random Forest','XGBoost']:
            cv = StratifiedKFold(n_splits=args.cv_folds, shuffle=True, random_state=42)
            search = RandomizedSearchCV(pipeline(name), grids[name], n_iter=args.search_iterations,
                                        scoring='roc_auc', cv=cv, n_jobs=1,
                                        random_state=42, refit=True)
            search.fit(X_train, y_train)
            pred = search.predict(X_test)
            prob = search.predict_proba(X_test)[:,1]
            cm = confusion_matrix(y_test, pred)
            rows.append({
              'Split':split, 'Model':name, 'Accuracy':accuracy_score(y_test,pred),
              'Precision':precision_score(y_test,pred,zero_division=0),
              'Recall':recall_score(y_test,pred,zero_division=0),
              'F1':f1_score(y_test,pred,zero_division=0),
              'ROC-AUC':roc_auc_score(y_test,prob),
              'Best CV ROC-AUC':search.best_score_,
              'Best parameters':json.dumps(search.best_params_),
              'TN':int(cm[0,0]),'FP':int(cm[0,1]),'FN':int(cm[1,0]),'TP':int(cm[1,1])})
            fitted[(split,name)] = (search,X_test,y_test,pred,prob)

    result = pd.DataFrame(rows)
    result.to_csv(out/'model_comparison_results.csv', index=False)
    for split in ['80:20','70:30']:
        fig, ax = plt.subplots(figsize=(6,5))
        for name in ['Random Forest','XGBoost']:
            search, xt, yt, pred, prob = fitted[(split,name)]
            RocCurveDisplay.from_predictions(yt,prob,name=name,ax=ax)
        ax.plot([0,1],[0,1],'k--',lw=1); ax.set_title(f'ROC curves — {split}')
        fig.tight_layout(); fig.savefig(out/f'roc_{split.replace(':','-')}.png',dpi=180); plt.close(fig)
        for name in ['Random Forest','XGBoost']:
            search, xt, yt, pred, prob = fitted[(split,name)]
            suffix = name.lower().replace(' ','_')
            fig, ax = plt.subplots(figsize=(5,4))
            ConfusionMatrixDisplay.from_predictions(
                yt,pred,display_labels=['Negative','Positive'],cmap='Blues',ax=ax,colorbar=False)
            ax.set_title(f'{name} — {split}')
            fig.tight_layout()
            fig.savefig(out/f'confusion_{split.replace(':','-')}_{suffix}.png',dpi=180); plt.close(fig)
            imp = search.best_estimator_.named_steps['model'].feature_importances_
            order = np.argsort(imp)
            fig, ax = plt.subplots(figsize=(7,4.5))
            ax.barh(np.array(FEATURES)[order],np.array(imp)[order])
            ax.set_xlabel('Feature importance'); ax.set_title(f'{name} importance — {split}')
            fig.tight_layout()
            fig.savefig(out/f'importance_{split.replace(':','-')}_{suffix}.png',dpi=180); plt.close(fig)

    print('Rows retained:', len(X))
    print('Outcome counts:', y.value_counts().sort_index().to_dict())
    print('Missing after cleaning:', X.isna().sum().to_dict())
    print(result.to_string(index=False))

if __name__ == "__main__":
    main()
