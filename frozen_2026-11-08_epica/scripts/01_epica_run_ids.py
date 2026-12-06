"""Step 20a: which run does every row of dataset_EPICA_raw.csv come from? Each run file of EPICA_Dataset is found inside
the raw file by an exact match of its measurements; the rows no run file covers form unnamed runs, named after the
neighbouring run whose attack kind (FDIA / TDA) matches their labels."""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from epica import MEASURES, OUT, RAW, RUN_FILES  # noqa: E402

raw = pd.read_csv(RAW)
values = raw[MEASURES].to_numpy()
run_id = np.full(len(raw), "", dtype=object)
not_in_raw = []
for f in sorted(RUN_FILES.glob("*.csv")):
    name = f.stem.replace("_custom_labelled_complete", "")
    run = pd.read_csv(f)[MEASURES].to_numpy()
    first = int(np.flatnonzero(run[:, 0] != 0)[0])
    for hit in np.flatnonzero(np.isclose(values, run[first], atol=1e-3).all(axis=1)):
        start = hit - first
        block = values[start:start + len(run)]
        if start >= 0 and len(block) == len(run) and np.isclose(block, run, atol=1e-3).all():
            run_id[start:start + len(run)] = name
            break
    else:
        not_in_raw.append(name)

missing = np.flatnonzero(run_id == "")
starts = missing[np.r_[True, np.diff(missing) > 1]]
ends = missing[np.r_[np.diff(missing) > 1, True]]
for s, e in zip(starts, ends):
    kind = raw["status"].iloc[s:e + 1].loc[lambda x: x != "Normal"].mode().iloc[0]
    neighbour = next(run_id[i] for i in (s - 1, e + 1) if 0 <= i < len(raw) and run_id[i].startswith(kind))
    run_id[s:e + 1] = f"{neighbour.split('_')[0]}_x{s}"

ids = pd.DataFrame({"run": run_id, "attack": [r.split("_")[0] for r in run_id]})
ids.to_csv(OUT / "epica_run_ids.csv", index_label="row")
summary = raw.join(ids).groupby("run", sort=False).agg(
    attack=("attack", "first"), rows=("status", "size"), attack_rows=("status", lambda s: int((s != "Normal").sum())),
    empty_rows=("TotW", lambda s: int(s.isna().sum())))
print(summary.to_string())
print("\nrun files not in the raw file:", not_in_raw)
