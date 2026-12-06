"""Step 02: show the frozen split of the EPIC A study (final runs and the dev folds) before anything is trained."""
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from epica import load  # noqa: E402

df = load()
runs = df.groupby("run", sort=False).agg(attack=("attack", "first"), role=("role", "first"), fold=("fold", "first"),
                                         rows=("status", "size"), attack_rows=("status", lambda s: int((s != "Normal").sum())))
pd.set_option("display.width", 200)
print(runs.to_string())
print("\nrows per role:", df["role"].value_counts().to_dict())
print("\ndev runs per fold and attack type:")
print(pd.crosstab(runs.loc[runs["role"] == "dev", "attack"], runs.loc[runs["role"] == "dev", "fold"]).to_string())
print("\nlabels per role:")
print(pd.crosstab(df["role"], df["status"]).to_string())
