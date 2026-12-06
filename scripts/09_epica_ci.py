# -*- coding: utf-8 -*-
"""
Created on Mon Nov  9 11:20:54 2026

@author: yigit
"""

import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from epica import CLASSES, OUT, scores

N_BOOT = 2000
BLOCKS = [25, 50, 100]
SEED = 2031
MODELS = ["ours", "DT", "RF", "KNN", "LR"]
FDIA = CLASSES.index("FDIA")

preds = pd.read_csv(OUT / "epica_final_preds.csv", index_col = 0)
code = {c: i for i, c in enumerate(CLASSES)}
y = preds["status"].map(code).to_numpy()
P = {m: preds[m].map(code).to_numpy() for m in MODELS}
run_rows = [np.flatnonzero(preds["run"].to_numpy() == r) for r in preds["run"].unique()]

def f1_per_class(t, p):
    cm = np.bincount(t * len(CLASSES) + p, minlength = len(CLASSES) ** 2).reshape(len(CLASSES), -1)
    tp = np.diag(cm)
    denom = cm.sum(axis = 0) + cm.sum(axis = 1)
    return np.divide(2 * tp, denom, out = np.zeros(len(CLASSES)), where = denom > 0)

def resample(rng, block):
    idx = []
    for rows in run_rows:
        n = len(rows)
        starts = rng.integers(0, max(1, n-block + 1), size = int(np.ceil(n/block)))
        idx.append(np.concatenate([rows[s:s + block] for s in starts])[:n])
    return np.concatenate(idx)

for m in MODELS:
    assert np.isclose(f1_per_class(y, P[m]).mean(), scores(preds["status"], preds[m])["macro_F1"])
    
rows = []
for block in BLOCKS:
    rng = np.random.default_rng(SEED)
    boot = {m: np.empty((N_BOOT, len(CLASSES))) for m in MODELS}
    for b in range(N_BOOT):
        i = resample(rng, block)
        for m in MODELS:
            boot[m][b] = f1_per_class(y[i], P[m][i])
    for m in MODELS:
        macro, fdia = boot[m].mean(axis=1), boot[m][:, FDIA]
        point = f1_per_class(y, P[m])
        row = {"block": block, "model": m, "macro_F1": point.mean(), "lo": np.percentile(macro, 2.5),
               "hi": np.percentile(macro, 97.5), "F1_FDIA": point[FDIA], "FDIA_lo": np.percentile(fdia, 2.5),
               "FDIA_hi": np.percentile(fdia, 97.5)}
        if m != "ours":
            d = boot["ours"].mean(axis=1) - macro
            row.update({"diff_ours_minus": f1_per_class(y, P["ours"]).mean() - point.mean(),
                        "diff_lo": np.percentile(d, 2.5), "diff_hi": np.percentile(d, 97.5),
                        "share_ours_better": (d > 0).mean()})
        rows.append(row)
        

pd.set_option("display.width", 250)
table = pd.DataFrame(rows)
print("95% intervals, moving-block bootstrap inside each final run (2000 resamples):")
print(table.round(3).to_string(index=False))
loo = {}
for r in preds["run"].unique():
    keep = preds["run"].to_numpy() != r
    loo[f"without {r}"] = {m: f1_per_class(y[keep], P[m][keep]).mean() for m in MODELS}
print("\nmacro F1 with one final run left out:")
print(pd.DataFrame(loo).T.round(3).to_string())
table.to_csv(OUT / "epica_final_ci.csv", index=False)
pd.DataFrame(loo).T.to_csv(OUT / "epica_final_leave_one_run_out.csv")