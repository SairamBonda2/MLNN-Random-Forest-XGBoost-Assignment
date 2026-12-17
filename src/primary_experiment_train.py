"""Primary MLNN experiment: Random Forest vs XGBoost.
Run from repository root: python src/primary_experiment_train.py
Input: data/MLNN_cleaned_dataset.csv
Outputs: outputs/primary_experiment/generated/
"""
from pathlib import Path
import json, joblib, argparse
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split, RandomizedSearchCV, StratifiedKFold
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (accuracy_score, precision_score, recall_score,
                             f1_score, roc_auc_score, confusion_matrix,
                             classification_report)
from xgboost import XGBClassifier

ROOT=Path(__file__).resolve().parents[1]
DATA=ROOT/"data"/"MLNN_cleaned_dataset.csv"
OUT=ROOT/"outputs"/"primary_experiment"/"generated"
OUT.mkdir(parents=True,exist_ok=True)
SEED=42
parser=argparse.ArgumentParser(description="Reproduce the primary Random Forest/XGBoost experiment.")
parser.add_argument("--keep-duplicates", action="store_true", help="Retain exact duplicates for a sensitivity analysis; default is to deduplicate before splitting.")
parser.add_argument("--n-iter", type=int, default=8, help="RandomizedSearchCV configurations per model/split (default: 8).")
args=parser.parse_args()
df=pd.read_csv(DATA)
before=len(df)
if not args.keep_duplicates:
    df=df.drop_duplicates().reset_index(drop=True)
    print(f"Primary analysis: removed {before-len(df)} exact duplicate rows; {len(df)} remain.")
else:
    print(f"Duplicate-retention sensitivity run: retaining {len(df)} rows, including {df.duplicated().sum()} exact duplicates.")
if args.n_iter < 1:
    parser.error("--n-iter must be at least 1")
OUT=OUT/("all_rows_sensitivity" if args.keep_duplicates else "deduplicated_primary")
OUT.mkdir(parents=True,exist_ok=True)
feature_cols=[c for c in df.columns if c not in ["Outcome","Outcome_Label"]]
X=df[feature_cols].apply(pd.to_numeric,errors="coerce")
y=pd.to_numeric(df["Outcome"],errors="coerce").astype(int)

cv=StratifiedKFold(n_splits=3,shuffle=True,random_state=SEED)
models={
 "Random Forest":(
  Pipeline([("imputer",SimpleImputer(strategy="median")),
            ("model",RandomForestClassifier(random_state=SEED,class_weight="balanced",n_jobs=-1))]),
  {"model__n_estimators":[200,300,500],"model__max_depth":[None,4,6,10,14],
   "model__min_samples_split":[2,5,10],"model__min_samples_leaf":[1,2,4],
   "model__max_features":["sqrt",0.7]}),
 "XGBoost":(
  Pipeline([("imputer",SimpleImputer(strategy="median")),
            ("model",XGBClassifier(objective="binary:logistic",eval_metric="logloss",
                                   random_state=SEED,n_jobs=-1,tree_method="hist"))]),
  {"model__n_estimators":[150,250,400],"model__max_depth":[2,3,4,5],
   "model__learning_rate":[0.02,0.05,0.1],"model__subsample":[0.75,0.9,1.0],
   "model__colsample_bytree":[0.75,0.9,1.0],"model__min_child_weight":[1,3,5],
   "model__reg_lambda":[1,3,5]})
}
# EDA is generated from the same analysis table used for model training.
counts=y.value_counts().sort_index()
fig,ax=plt.subplots(figsize=(5,4)); ax.bar(["Negative (0)","Positive (1)"],[counts.get(0,0),counts.get(1,0)])
ax.set(title="Outcome class distribution",ylabel="Records"); fig.tight_layout()
fig.savefig(OUT/"eda_class_distribution.png",dpi=160); plt.close(fig)
fig,axes=plt.subplots(2,4,figsize=(13,7))
for ax,col in zip(axes.flat,feature_cols):
 ax.hist(X[col].dropna(),bins=25,edgecolor="black"); ax.set_title(col); ax.set_ylabel("Count")
fig.tight_layout(); fig.savefig(OUT/"eda_feature_distributions.png",dpi=160); plt.close(fig)
corr=pd.concat([X,y.rename("Outcome")],axis=1).corr()
fig,ax=plt.subplots(figsize=(8,6)); im=ax.imshow(corr,vmin=-1,vmax=1,cmap="coolwarm")
ax.set_xticks(range(len(corr.columns)),corr.columns,rotation=45,ha="right"); ax.set_yticks(range(len(corr.columns)),corr.columns)
for i in range(len(corr)):
 for j in range(len(corr)): ax.text(j,i,f"{corr.iloc[i,j]:.2f}",ha="center",va="center",fontsize=7)
fig.colorbar(im,ax=ax); ax.set_title("Feature correlation matrix"); fig.tight_layout()
fig.savefig(OUT/"eda_correlation_matrix.png",dpi=160); plt.close(fig)
rows=[]
roc_curves={}
for split,test_size in [("80:20",.20),("70:30",.30)]:
 Xtr,Xte,ytr,yte=train_test_split(X,y,test_size=test_size,stratify=y,random_state=SEED)
 for name,(pipe,space) in models.items():
  search=RandomizedSearchCV(pipe,space,n_iter=args.n_iter,scoring="f1",cv=cv,
                            random_state=SEED,n_jobs=-1,refit=True)
  search.fit(Xtr,ytr); best=search.best_estimator_
  pred=best.predict(Xte); prob=best.predict_proba(Xte)[:,1]
  tn,fp,fn,tp=confusion_matrix(yte,pred,labels=[0,1]).ravel()
  rows.append({"Split":split,"Model":name,
   "Accuracy":accuracy_score(yte,pred),
   "Precision":precision_score(yte,pred,zero_division=0),
   "Recall":recall_score(yte,pred,zero_division=0),
   "F1":f1_score(yte,pred,zero_division=0),
   "ROC_AUC":roc_auc_score(yte,prob),
   "CV_Best_F1":search.best_score_,
   "TN":tn,"FP":fp,"FN":fn,"TP":tp,
   "Best_Parameters":json.dumps(search.best_params_,sort_keys=True)})
  joblib.dump(best,OUT/f"{name.lower().replace(' ','_')}_{split.replace(':','-')}.joblib")
  roc_curves[(split,name)]=(yte,prob)
  imp=best.named_steps["model"].feature_importances_
  order=np.argsort(imp)
  fig,ax=plt.subplots(figsize=(6,4)); ax.barh(np.array(feature_cols)[order],imp[order])
  ax.set_xlabel("Feature importance"); ax.set_title(f"{name} feature importance – {split}")
  fig.tight_layout(); fig.savefig(OUT/f"importance_{name.lower().replace(' ','_')}_{split}.png",dpi=160); plt.close(fig)
  cm=np.array([[tn,fp],[fn,tp]])
  fig,ax=plt.subplots(figsize=(5,4)); im=ax.imshow(cm)
  ax.set_title(f"{name} – {split}"); ax.set_xlabel("Predicted"); ax.set_ylabel("Actual")
  ax.set_xticks([0,1],["Negative","Positive"]); ax.set_yticks([0,1],["Negative","Positive"])
  for i in range(2):
   for j in range(2): ax.text(j,i,str(cm[i,j]),ha="center",va="center")
  fig.colorbar(im,ax=ax); fig.tight_layout()
  fig.savefig(OUT/f"cm_{name.lower().replace(' ','_')}_{split}.png",dpi=160); plt.close(fig)
pd.DataFrame(rows).to_csv(OUT/"model_comparison.csv",index=False)
for split in ["80:20","70:30"]:
 fig,ax=plt.subplots(figsize=(6,5))
 from sklearn.metrics import RocCurveDisplay
 for name in models:
  yt,pr=roc_curves[(split,name)]; RocCurveDisplay.from_predictions(yt,pr,name=name,ax=ax)
 ax.plot([0,1],[0,1],"k--",lw=1); ax.set_title(f"ROC curves – {split}")
 fig.tight_layout(); fig.savefig(OUT/f"roc_{split.replace(':','-')}.png",dpi=160); plt.close(fig)
print(pd.DataFrame(rows).to_string(index=False))
