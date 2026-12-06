"""Step 04: our method on the dev folds of the EPIC A study, built up layer by layer (raw -> + context -> + evidence ->
+ guard score). Same RF recipe for every layer, so the gain comes from the features; final runs are not touched."""
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from epica import N_FOLDS, OUT, load, scores  # noqa: E402
from epica_method import Guard, build  # noqa: E402

df = load()
dev = df[df["role"] == "dev"]
raw, ctx, ev = build(dev)
y, fold = dev["status"], dev["fold"].to_numpy()
guard_cols = ["TotW", "TotVar", "A.phsA", "Phv.neut.ang"] + [c for c in ctx.columns if c.startswith(("TotW_", "Phv"))]


def layer(name):
    parts = {"raw": [raw], "+context": [raw, ctx], "+evidence": [raw, ctx, ev], "+guard": [raw, ctx, ev]}[name]
    return pd.concat(parts, axis=1)


rows, preds = [], pd.DataFrame(index=dev.index)
for name in ["raw", "+context", "+evidence", "+guard"]:
    X = layer(name)
    t = time.time()
    pred = pd.Series(index=dev.index, dtype=object)
    fold_f1 = []
    for k in range(N_FOLDS):
        tr, te = fold != k, fold == k
        Xtr, Xte = X[tr].copy(), X[te].copy()
        if name == "+guard":
            both = pd.concat([raw, ctx], axis=1)
            g = Guard(guard_cols).fit(both[tr][y[tr] == "Normal"])
            Xtr["guard"], Xte["guard"] = g.score(both[tr]), g.score(both[te])
        clf = RandomForestClassifier(n_estimators=200, min_samples_leaf=2, random_state=0, n_jobs=-1).fit(Xtr, y[tr])
        pred[te] = clf.predict(Xte)
        fold_f1.append(scores(y[te], pred[te])["macro_F1"])
    preds[name] = pred
    rows.append({"layer": name, "n_features": X.shape[1] + (name == "+guard"), **scores(y, pred),
                 "macro_F1_folds": f"{min(fold_f1):.2f}-{max(fold_f1):.2f}", "sec": round(time.time() - t)})
    print(name, "done", flush=True)

pd.set_option("display.width", 250)
table = pd.DataFrame(rows).set_index("layer")
print(table[["n_features", "macro_F1", "macro_F1_folds", "F1_Normal", "F1_FDIA", "F1_TDA", "R_FDIA", "R_TDA"]]
      .round(3).to_string())
print("\nattack-class F1 per attack type:")
print(pd.DataFrame({n: {a: scores(g["status"], preds.loc[g.index, n])["F1_FDIA" if a.startswith("FDIA") else "F1_TDA"]
                        for a, g in dev.groupby("attack")} for n in preds}).round(2).to_string())
table.to_csv(OUT / "epica_dev_method_layers.csv")
