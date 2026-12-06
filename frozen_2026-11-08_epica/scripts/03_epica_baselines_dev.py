"""Step 20c: the supervised models of Mei et al. (2025) on the development runs of experiment 2 (EPIC A). Each of the
N_FOLDS dev folds is held out once; hyperparameters are chosen on the other folds' runs only (inner GroupKFold, same grids
and f1_macro objective as Mei et al.), the scaler is fitted on training rows. Final runs are not touched."""
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import GridSearchCV, GroupKFold
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.tree import DecisionTreeClassifier

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from epica import FEATURES, N_FOLDS, OUT, load, scores  # noqa: E402

MODELS = {
    "DT": (lambda: DecisionTreeClassifier(random_state=0),
           {"criterion": ["gini", "entropy"], "max_depth": [3, 5, 10, None], "min_samples_split": [2, 5, 10]}),
    "LR": (lambda: LogisticRegression(max_iter=1000),
           {"solver": ["liblinear", "lbfgs"], "C": [0.01, 0.1, 1, 10], "penalty": ["l2"]}),
    "KNN": (lambda: KNeighborsClassifier(),
            {"n_neighbors": [3, 5, 7, 9], "weights": ["uniform", "distance"],
             "metric": ["euclidean", "manhattan", "minkowski"]}),
    "RF": (lambda: RandomForestClassifier(random_state=0, n_jobs=-1),
           {"n_estimators": [50, 100, 200], "max_depth": [None, 10, 20], "min_samples_split": [2, 5, 10],
            "min_samples_leaf": [1, 2, 4]}),
}

df = load()
dev = df[df["role"] == "dev"]
X, y, runs, fold = dev[FEATURES], dev["status"], dev["run"], dev["fold"].to_numpy()

rows, preds = [], pd.DataFrame(index=dev.index)
for name, (make, grid) in MODELS.items():
    t = time.time()
    pred = pd.Series(index=dev.index, dtype=object)
    fold_f1 = []
    for k in range(N_FOLDS):
        tr, te = fold != k, fold == k
        pipe = Pipeline([("scale", StandardScaler()), ("model", make())])
        gs = GridSearchCV(pipe, {f"model__{p}": v for p, v in grid.items()}, cv=GroupKFold(N_FOLDS - 1),
                          scoring="f1_macro", n_jobs=-1).fit(X[tr], y[tr], groups=runs[tr])
        pred[te] = gs.predict(X[te])
        fold_f1.append(scores(y[te], pred[te])["macro_F1"])
    preds[name] = pred
    rows.append({"model": name, **scores(y, pred), "macro_F1_folds": f"{min(fold_f1):.2f}-{max(fold_f1):.2f}",
                 "sec": round(time.time() - t)})
    print(name, "done", flush=True)

pd.set_option("display.width", 250)
table = pd.DataFrame(rows).set_index("model")
cols = ["macro_F1", "macro_F1_folds", "F1_Normal", "F1_FDIA", "F1_TDA", "R_FDIA", "R_TDA", "P_FDIA", "P_TDA", "sec"]
print("\ndev runs, pooled over the held-out folds:")
print(table[cols].round(3).to_string())

print("\nattack-class F1 per attack type (pooled over that type's dev runs):")
per_type = {}
for name in MODELS:
    per_type[name] = {a: scores(g["status"], preds.loc[g.index, name])[f"F1_{a[:-1] if a.startswith('FDIA') else 'TDA'}"]
                      for a, g in dev.groupby("attack")}
print(pd.DataFrame(per_type).round(2).to_string())

table.to_csv(OUT / "epica_dev_baselines.csv")
preds.join(dev[["run", "attack", "fold", "status"]]).to_csv(OUT / "epica_dev_baseline_preds.csv")
