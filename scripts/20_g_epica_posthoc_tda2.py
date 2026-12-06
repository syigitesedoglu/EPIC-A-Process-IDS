"""Step 20g (POST-HOC, after the locked final): why did our method miss the TDA2 attack in the final run TDA2_4 while
the decision tree caught it? Reads the final predictions; nothing here changes the reported final results."""
import sys
from pathlib import Path

import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.tree import DecisionTreeClassifier, export_text

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from epica import FEATURES, OUT, load  # noqa: E402
from epica_method import Guard, build  # noqa: E402

pd.set_option("display.width", 250)
pd.set_option("display.max_columns", 40)
df = load()
preds = pd.read_csv(OUT / "epica_final_preds.csv", index_col=0)

# 1) what were the TDA2_4 rows predicted as?
t = preds[preds["run"] == "TDA2_4"]
print("TDA2_4: true label (rows) vs prediction (columns)")
for m in ["ours", "DT", "RF"]:
    print(f"\n{m}:\n", pd.crosstab(t["status"], t[m]).to_string())

# 2) how different is TDA2_4 from the dev TDA2 runs?
tda2 = df[df["attack"] == "TDA2"]
print("\nTDA2 runs, mean per run and label:")
print(tda2.groupby(["run", "status"])[FEATURES].mean().round(1).to_string())
print("\nTDA2 runs, share of rows per gen1_p_negative / q2c_in_sync value:")
print(tda2.groupby(["run", "status"])[["gen1_p_negative", "q2c_in_sync", "scada_q2c_sync_activated"]].mean().round(2).to_string())

# 3) the decision tree the final chose (entropy, depth 5, min split 10), refitted the same way on all dev rows
dev = df[df["role"] == "dev"]
dt = Pipeline([("scale", StandardScaler()), ("model", DecisionTreeClassifier(criterion="entropy", max_depth=5,
                                                                            min_samples_split=10, random_state=0))])
dt.fit(dev[FEATURES], dev["status"])
sc = dt.named_steps["scale"]
print("\nDT feature importances:", dict(zip(FEATURES, dt.named_steps["model"].feature_importances_.round(2))))
print("(thresholds below are on the scaled features; mean / scale per feature:",
      {f: (round(m, 1), round(s, 1)) for f, m, s in zip(FEATURES, sc.mean_, sc.scale_)}, ")")
print(export_text(dt.named_steps["model"], feature_names=FEATURES, max_depth=5))

# 4) our model's view of TDA2_4: top features and where TDA2_4 attack rows sit compared with dev TDA2 attack rows
raw, ctx, ev = build(df)
both = pd.concat([raw, ctx], axis=1)
X = pd.concat([raw, ctx, ev], axis=1)
guard_cols = ["TotW", "TotVar", "A.phsA", "Phv.neut.ang"] + [c for c in ctx.columns if c.startswith(("TotW_", "Phv"))]
train = df["role"] == "dev"
X["guard"] = Guard(guard_cols).fit(both[train & (df["status"] == "Normal")]).score(both)
rf = RandomForestClassifier(n_estimators=200, min_samples_leaf=2, random_state=0, n_jobs=-1).fit(X[train], df.loc[train, "status"])
imp = pd.Series(rf.feature_importances_, index=X.columns).sort_values(ascending=False)
print("\nour model, top 12 features:", imp.head(12).round(3).to_dict())
top = imp.head(12).index
a_dev = X[(df["attack"] == "TDA2") & train & (df["status"] == "TDA")]
a_fin = X[(df["run"] == "TDA2_4") & (df["status"] == "TDA")]
n_dev = X[train & (df["status"] == "Normal")]
print("\nmedian of the top features: dev TDA2 attack rows | final TDA2_4 attack rows | all dev normal rows")
print(pd.DataFrame({"dev_TDA2_attack": a_dev[top].median(), "final_TDA2_4_attack": a_fin[top].median(),
                    "dev_normal": n_dev[top].median()}).round(2).to_string())
