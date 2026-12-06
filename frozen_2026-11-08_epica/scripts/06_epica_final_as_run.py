# -*- coding: utf-8 -*-
"""
Created on Sun Nov  8 18:25:48 2026

@author: yigit
"""

import sys
from pathlib import Path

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
from epica import FEATURES, N_FOLDS, OUT, load, powerbert_view, scores
from epica_method import Guard, build

DRY_RUN = "--dry-run" in sys.argv
TAG = "_dryrun" if DRY_RUN else ""
BASELINES = {
    "DT": (lambda: DecisionTreeClassifier(random_state=0),
           {"criterion": ["gini", "entropy"], "max_depth": [3,5,10, None], "min_samples_split": [2, 5, 10]}),
    "LR": (lambda: LogisticRegression(max_iter=1000),
           {"solver": ["liblinear", "lbfgs"], "C": [0.01, 0.1, 1, 10], "penalty": ["l2"]}),
    "KNN": (lambda: KNeighborsClassifier(),
            {"n_neighbors": [3, 5, 7, 9], "weights": ["uniform", "distance"],
             "metric": ["euclidean", "manhattan", "minkowski"]}),
    "RF": (lambda: RandomForestClassifier(random_state=0, n_jobs=-1),
           {"n_estimators": [50, 100, 200], "max_depth": [None, 10, 20], "min_samples_split": [2, 5, 10],
            "min_samples_leaf": [1, 2, 4]}),
}
# PowerBERT, as printed in Tan et al.'s notebook (FDIA/TDA labels): attack-class precision, recall and their 'f1' = (P+R)/2
POWERBERT = {"FDIA1": (0.862, 0.540), "FDIA2": (1.000, 0.110), "TDA1": (1.000, 0.981), "FDIA3": (1.000, 0.973),
             "FDIA4": (1.000, 0.966), "TDA2": (0.966, 0.570)}
df = load()
if DRY_RUN:
    df = df[df["role"] == "dev"].copy()
    df["role"] = df["fold"].map(lambda f: "final" if f == 0 else "dev")
train, test = df["role"] == "dev", df["role"] == "final"
y, runs = df["status"], df["run"]
print("train rows:", int(train.sum()), "| final rows:", int(test.sum()), "| final runs:", sorted(df.loc[test, "run"].unique()))
preds = pd.DataFrame(index=df.index[test])
for name, (make, grid) in BASELINES.items():
    pipe = Pipeline([("scale", StandardScaler()), ("model", make())])
    gs = GridSearchCV(pipe, {f"model__{p}": v for p, v in grid.items()}, cv=GroupKFold(N_FOLDS), scoring="f1_macro",
                      n_jobs=-1).fit(df.loc[train, FEATURES], y[train], groups=runs[train])
    preds[name] = gs.predict(df.loc[test, FEATURES])
    print(name, "done:", gs.best_params_, flush=True)
raw, ctx, ev = build(df)
both = pd.concat([raw, ctx], axis=1)
X = pd.concat([raw, ctx, ev], axis=1)
guard_cols = ["TotW", "TotVar", "A.phsA", "Phv.neut.ang"] + [c for c in ctx.columns if c.startswith(("TotW_", "Phv"))]
guard = Guard(guard_cols).fit(both[train & (y == "Normal")])
X["guard"] = guard.score(both)
ours = RandomForestClassifier(n_estimators=200, min_samples_leaf=2, random_state=0, n_jobs=-1).fit(X[train], y[train])
preds["ours"] = ours.predict(X[test])
print("ours done", flush=True)
models = list(BASELINES) + ["ours"]
pd.set_option("display.width", 250)
overall = pd.DataFrame({m: scores(y[test], preds[m]) for m in models}).T
print("\nFINAL, all final rows (true F1):")
print(overall[["macro_F1", "F1_Normal", "F1_FDIA", "F1_TDA", "P_FDIA", "R_FDIA", "P_TDA", "R_TDA"]].round(3).to_string())
rows = []
fin = df[test]
for attack, g in fin.groupby("attack"):
    cls = "FDIA" if attack.startswith("FDIA") else "TDA"
    for m in models:
        s = scores(g["status"], preds.loc[g.index, m])
        pb = powerbert_view(g["status"], preds.loc[g.index, m], cls)
        rows.append({"attack": attack, "model": m, "F1_attack": s[f"F1_{cls}"], "P_attack": s[f"P_{cls}"],
                     "R_attack": s[f"R_{cls}"], **pb})
    if attack in POWERBERT:
        p, r = POWERBERT[attack]
        rows.append({"attack": attack, "model": "PowerBERT (reported)", "pb_P": p, "pb_R": r, "pb_f1": (p + r) / 2,
                     "pb_true_F1": 2 * p * r / (p + r)})
per_attack = pd.DataFrame(rows)
print("\nFINAL per attack type: true F1 on the real time order, and PowerBERT's view (their 'f1' and the true F1):")
print(per_attack.pivot(index="model", columns="attack", values="F1_attack").round(2).to_string())
print(per_attack.pivot(index="model", columns="attack", values="pb_f1").round(2).to_string())
print(per_attack.pivot(index="model", columns="attack", values="pb_true_F1").round(2).to_string())
overall.to_csv(OUT / f"epica_final_overall{TAG}.csv")
per_attack.to_csv(OUT / f"epica_final_per_attack{TAG}.csv", index=False)
preds.join(fin[["run", "attack", "status"]]).to_csv(OUT / f"epica_final_preds{TAG}.csv")