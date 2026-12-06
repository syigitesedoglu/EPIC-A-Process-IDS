"""EPIC A (Tan et al. 2024): data paths, frozen protocol constants and metrics.

Rows come from dataset_EPICA_raw.csv (rows with missing measurements dropped);
every row is tagged with its run id.
"""
import os
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import f1_score, precision_recall_fscore_support

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "outputs"


def resolve_external() -> Path:
    """Locate the EPIC Attack Datasets folder (raw CSV under dataset_raw/)."""
    candidates = []
    if os.environ.get("EPIC_A_DATA"):
        candidates.append(Path(os.environ["EPIC_A_DATA"]))
    candidates.append(ROOT / "data" / "EPIC_Attack_Datasets")
    candidates.append(ROOT.parent / "external" / "EPIC_Attack_Datasets")
    for p in candidates:
        if (p / "dataset_raw" / "dataset_EPICA_raw.csv").exists():
            return p
    raise FileNotFoundError(
        "EPIC A raw data not found. Place the public EPIC Attack Datasets tree at "
        "data/EPIC_Attack_Datasets/ (with dataset_raw/dataset_EPICA_raw.csv), "
        "or set EPIC_A_DATA to that folder."
    )


def raw_csv_path() -> Path:
    return resolve_external() / "dataset_raw" / "dataset_EPICA_raw.csv"


def __getattr__(name: str):
    """Lazy path aliases for scripts that import RAW / RUN_FILES / EXTERNAL."""
    if name == "RAW":
        return raw_csv_path()
    if name == "RUN_FILES":
        return resolve_external() / "EPICA_Dataset"
    if name == "EXTERNAL":
        return resolve_external()
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")

CLASSES = ["Normal", "FDIA", "TDA"]
MEASURES = ["TotW", "TotVar", "A.phsA", "Phv.neut.ang"]
FEATURES = MEASURES + ["modbus_speed", "scada_q2c_sync_activated", "q2c_in_sync", "gen1_p_negative", "gen2_p_negative"]
# locked final runs (aligned with the publicly reported PowerBERT-style test runs); FDIA2_4 stands in for FDIA2_5, which is not in the raw file
FINAL_RUNS = ["FDIA1_4", "FDIA2_4", "TDA1_5", "FDIA3_5", "FDIA4_x17524", "FDIA4_5", "TDA2_4"]
N_FOLDS = 4
FOLD_SEED = 2030
PB_WINDOW = 10  # PowerBERT test windows
PB_BIN, PB_THRES = 15, 3  # PowerBERT binned score


def load():
    """Raw rows with run, attack type, role (dev / final) and dev fold (-1 for final rows)."""
    df = pd.read_csv(raw_csv_path()).drop(columns=["Unnamed: 0.1", "Unnamed: 0"])
    df = df.join(pd.read_csv(OUT / "epica_run_ids.csv", index_col="row")).dropna(subset=MEASURES)
    df["role"] = np.where(df["run"].isin(FINAL_RUNS), "final", "dev")
    rng = np.random.default_rng(FOLD_SEED)
    fold_of, counter = {}, 0
    for attack in sorted(df["attack"].unique()):
        runs = sorted(df.loc[(df["attack"] == attack) & (df["role"] == "dev"), "run"].unique())
        for run in rng.permutation(runs):
            fold_of[run] = counter % N_FOLDS
            counter += 1
    df["fold"] = df["run"].map(fold_of).fillna(-1).astype(int)
    return df


def scores(y_true, y_pred):
    """True (harmonic) precision / recall / F1 per class and macro F1."""
    p, r, f, _ = precision_recall_fscore_support(y_true, y_pred, labels=CLASSES, zero_division=0)
    out = {"macro_F1": f1_score(y_true, y_pred, labels=CLASSES, average="macro", zero_division=0)}
    for c, pc, rc, fc in zip(CLASSES, p, r, f):
        out.update({f"P_{c}": pc, f"R_{c}": rc, f"F1_{c}": fc})
    return out


def powerbert_view(y_true, y_pred, attack):
    """PowerBERT's test construction on one run: normal rows and attack rows are taken apart, each group is cut into
    PB_WINDOW-row sliding windows (normal windows first), and a window's prediction is that of its last row.
    Their 'f1' is (precision + recall) / 2; the binned score votes over PB_BIN windows (>= PB_THRES)."""
    y_true, y_pred = np.asarray(y_true), np.asarray(y_pred)
    yt, yp = [], []
    for c in ["Normal", attack]:
        idx = np.flatnonzero(y_true == c)
        ends = idx[PB_WINDOW - 1:len(idx) - 1]
        yt += [c] * len(ends)
        yp += list(y_pred[ends])
    yt, yp = np.array(yt), np.array(yp)

    def pr(t, p):
        tp, fp, fn = ((t == attack) & (p == attack)).sum(), ((t != attack) & (p == attack)).sum(), \
            ((t == attack) & (p != attack)).sum()
        prec = tp / (tp + fp) if tp + fp else 0.0
        rec = tp / (tp + fn) if tp + fn else 0.0
        return prec, rec

    def binned(v):
        out = []
        for i in range(0, len(v), PB_BIN):
            b = v[i:i + PB_BIN]
            out.append("FDIA" if (b == "FDIA").sum() >= PB_THRES else "TDA" if (b == "TDA").sum() >= PB_THRES
                       else "Normal")
        return np.array(out)

    p, r = pr(yt, yp)
    bp, br = pr(binned(yt), binned(yp))
    return {"pb_P": p, "pb_R": r, "pb_f1": (p + r) / 2, "pb_true_F1": 2 * p * r / (p + r) if p + r else 0.0,
            "pb_bin_P": bp, "pb_bin_R": br, "pb_bin_f1": (bp + br) / 2}
