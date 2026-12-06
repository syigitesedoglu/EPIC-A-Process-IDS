"""Step 20e: last dev round for our method. (1) slow context (100 rows) for FDIA1-like attacks, (2) control-room
persistence: decide on the mean probability of the last k rows. Chosen on the dev folds only."""
import sys
import time
from pathlib import Path

import pandas as pd
from sklearn.ensemble import RandomForestClassifier

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from epica import CLASSES, N_FOLDS, OUT, load, scores  # noqa: E402
from epica_method import Guard, build, slow_context, smooth  # noqa: E402

K_GRID = [1, 3, 5, 10, 20]

df = load()
dev = df[df["role"] == "dev"]
raw, ctx, ev = build(dev)
slow = slow_context(dev)
y, fold, run = dev["status"], dev["fold"].to_numpy(), dev["run"]
guard_cols = ["TotW", "TotVar", "A.phsA", "Phv.neut.ang"] + [c for c in ctx.columns if c.startswith(("TotW_", "Phv"))]
both = pd.concat([raw, ctx], axis=1)

rows, per_type = [], {}
for name, parts in {"full (20d)": [raw, ctx, ev], "full + slow": [raw, ctx, ev, slow]}.items():
    X = pd.concat(parts, axis=1)
    proba = pd.DataFrame(index=dev.index, columns=CLASSES, dtype=float)
    t = time.time()
    for k in range(N_FOLDS):
        tr, te = fold != k, fold == k
        Xtr, Xte = X[tr].copy(), X[te].copy()
        g = Guard(guard_cols).fit(both[tr][y[tr] == "Normal"])
        Xtr["guard"], Xte["guard"] = g.score(both[tr]), g.score(both[te])
        clf = RandomForestClassifier(n_estimators=200, min_samples_leaf=2, random_state=0, n_jobs=-1).fit(Xtr, y[tr])
        proba.loc[te] = pd.DataFrame(clf.predict_proba(Xte), index=Xte.index, columns=clf.classes_)[CLASSES].to_numpy()
    for kk in K_GRID:
        pred = smooth(proba, run, kk).idxmax(axis=1)
        f = [scores(y[fold == i], pred[fold == i])["macro_F1"] for i in range(N_FOLDS)]
        rows.append({"features": name, "k": kk, **scores(y, pred), "macro_F1_folds": f"{min(f):.2f}-{max(f):.2f}"})
        per_type[(name, kk)] = {a: scores(gr["status"], pred[gr.index])["F1_FDIA" if a.startswith("FDIA") else "F1_TDA"]
                                for a, gr in dev.groupby("attack")}
    print(name, "done", round(time.time() - t), "s", flush=True)

pd.set_option("display.width", 250)
table = pd.DataFrame(rows)
print(table[["features", "k", "macro_F1", "macro_F1_folds", "F1_Normal", "F1_FDIA", "F1_TDA"]].round(3).to_string(index=False))
print("\nattack-class F1 per attack type:")
print(pd.DataFrame(per_type).round(2).to_string())
table.to_csv(OUT / "epica_dev_method_tune.csv", index=False)
