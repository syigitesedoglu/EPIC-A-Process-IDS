"""Step 20h (POST-HOC diagnosis, after the locked final): does our method lean on (a) absolute power level, which shifts
with the operating point, or (b) 'rows since a flag changed' counters, which can encode the experiment's script timing
instead of physics? Each feature group is removed in turn; dev folds as before, final runs only as a diagnostic.
Nothing here replaces the reported final results."""
import sys
from pathlib import Path

import pandas as pd
from sklearn.ensemble import RandomForestClassifier

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from epica import N_FOLDS, OUT, load, scores  # noqa: E402
from epica_method import Guard, build  # noqa: E402

df = load()
raw, ctx, ev = build(df)
both = pd.concat([raw, ctx], axis=1)
X_all = pd.concat([raw, ctx, ev], axis=1)
guard_cols = ["TotW", "TotVar", "A.phsA", "Phv.neut.ang"] + [c for c in ctx.columns if c.startswith(("TotW_", "Phv"))]
y, role, fold = df["status"], df["role"], df["fold"].to_numpy()
LEVEL = ["TotW", "TotVar", "A.phsA", "TotW_mean10", "TotW_mean30", "guard"]
COUNTERS = [c for c in X_all.columns if c.startswith("since_change_")]
VARIANTS = {"frozen method": [], "- power level": LEVEL, "- flag counters": COUNTERS, "- both": LEVEL + COUNTERS}


def fit_predict(cols_out, tr, te):
    X = X_all.copy()
    X["guard"] = Guard(guard_cols).fit(both[tr & (y == "Normal")]).score(both)
    X = X.drop(columns=cols_out)
    clf = RandomForestClassifier(n_estimators=200, min_samples_leaf=2, random_state=0, n_jobs=-1).fit(X[tr], y[tr])
    return pd.Series(clf.predict(X[te]), index=X.index[te])


rows = []
dev = role == "dev"
for name, out in VARIANTS.items():
    pred = pd.concat([fit_predict(out, dev & (fold != k), dev & (fold == k)) for k in range(N_FOLDS)])
    d = df.loc[pred.index]
    per = {a: scores(g["status"], pred[g.index])["F1_FDIA" if a.startswith("FDIA") else "F1_TDA"]
           for a, g in d.groupby("attack")}
    fin = fit_predict(out, dev, role == "final")
    t = df.loc[fin.index]
    rows.append({"variant": name, "dev_macro_F1": scores(d["status"], pred)["macro_F1"], **{f"dev_{a}": v for a, v in per.items()},
                 "final_macro_F1": scores(t["status"], fin)["macro_F1"],
                 "final_TDA2_4_F1": scores(t[t["run"] == "TDA2_4"]["status"], fin[t["run"] == "TDA2_4"])["F1_TDA"]})
    print(name, "done", flush=True)

pd.set_option("display.width", 250)
table = pd.DataFrame(rows).set_index("variant")
print("\nPOST-HOC diagnosis (not a reported result):")
print(table.round(2).to_string())
table.to_csv(OUT / "epica_posthoc_shortcuts.csv")
