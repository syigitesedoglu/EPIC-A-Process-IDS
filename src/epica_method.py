"""Experiment 2, our method: causal context and consistency evidence for every row (only the row itself and earlier rows
of the same run are used), plus a guard score (PCA rebuild error, fitted on normal training rows)."""
import numpy as np
import pandas as pd
from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler

from epica import FEATURES

WINDOWS = [10, 30]
LONG_WINDOW = 100  # slow context: how long has the generator been without power / the angle been sweeping?
FLAGS = ["scada_q2c_sync_activated", "q2c_in_sync", "gen1_p_negative", "gen2_p_negative"]
GUARD_VAR_KEEP = 0.95


def rows_since_change(s, run):
    """How many rows ago did this column last change value (inside the run)?"""
    changed = s.ne(s.groupby(run).shift()).astype(int)
    block = changed.groupby(run).cumsum()
    return s.groupby([run, block]).cumcount()


def context(df):
    """Rolling statistics over the last w rows of the same run."""
    run = df["run"]
    out = {}
    for w in WINDOWS:
        g = lambda col: df[col].groupby(run).rolling(w, min_periods=1)  # noqa: E731
        for col in ["TotW", "Phv.neut.ang"]:
            out[f"{col}_mean{w}"] = g(col).mean().droplevel(0)
            out[f"{col}_std{w}"] = g(col).std().droplevel(0).fillna(0)
            out[f"{col}_delta{w}"] = df[col] - df[col].groupby(run).shift(w - 1).fillna(df[col].groupby(run).transform("first"))
        out[f"abs_angle_mean{w}"] = df["Phv.neut.ang"].abs().groupby(run).rolling(w, min_periods=1).mean().droplevel(0)
        out[f"zero_power_share{w}"] = (df["TotW"] == 0).groupby(run).rolling(w, min_periods=1).mean().droplevel(0)
        out[f"neg_power_share{w}"] = (df["TotW"] < 0).groupby(run).rolling(w, min_periods=1).mean().droplevel(0)
    for col in ["modbus_speed"] + FLAGS:
        out[f"since_change_{col}"] = rows_since_change(df[col], run)
    return pd.DataFrame(out, index=df.index)


def slow_context(df):
    """Long-memory context for attacks that look like a normal waiting phase (e.g. a blocked sync command)."""
    run, w = df["run"], LONG_WINDOW
    zero = (df["TotW"] == 0).astype(int)
    return pd.DataFrame({
        f"zero_power_share{w}": zero.groupby(run).rolling(w, min_periods=1).mean().droplevel(0),
        f"angle_std{w}": df["Phv.neut.ang"].groupby(run).rolling(w, min_periods=1).std().droplevel(0).fillna(0),
        "zero_power_rows": zero.groupby([run, (zero == 0).groupby(run).cumsum()]).cumsum(),
        "sync_off_rows": (df["scada_q2c_sync_activated"] == 0).astype(int).groupby(
            [run, (df["scada_q2c_sync_activated"] != 0).groupby(run).cumsum()]).cumsum(),
    }, index=df.index)


def smooth(proba, run, k):
    """Control-room persistence: decide on the mean class probability of the last k rows of the run (causal)."""
    if k <= 1:
        return proba
    return proba.groupby(run).rolling(k, min_periods=1).mean().droplevel(0).reindex(proba.index)


def evidence(df, ctx):
    """Consistency checks between commands / flags and the measured physics (0..1 or counts)."""
    sync, insync = df["scada_q2c_sync_activated"] == 1, df["q2c_in_sync"] == 1
    no_power = ctx["zero_power_share10"]
    swinging = ctx["Phv.neut.ang_std10"]
    neg = ctx["neg_power_share10"]
    return pd.DataFrame({
        "ev_sync_but_no_power": sync * no_power,  # sync asked, generator still gives nothing
        "ev_insync_but_no_power": insync * no_power,  # "in sync" reported, yet no power
        "ev_nosync_but_swinging": (~sync) * swinging,  # sync flag off, angle still sweeping
        "ev_neg_power_flag_off": neg * (df["gen2_p_negative"] == 0),  # reverse power, flag does not say so
        "ev_flag_on_power_ok": (1 - neg) * (df["gen2_p_negative"] == 1),  # flag says reverse power, power is fine
        "ev_gen1_flag_on": (df["gen1_p_negative"] == 1) * (1 - neg),
        "ev_speed_change_no_response": (ctx["since_change_modbus_speed"] < 10) * (ctx["TotW_delta10"].abs() < 1),
        "ev_power_falling_flag_on": (df["gen1_p_negative"] == 1) * (-ctx["TotW_delta30"]).clip(lower=0),
    }, index=df.index).astype(float)


class Guard:
    """PCA on scaled measurements and their context, fitted on normal rows; score = mean squared rebuild error."""

    def __init__(self, cols):
        self.cols = cols

    def fit(self, x):
        self.scaler = StandardScaler().fit(x[self.cols])
        self.scaler.scale_ = np.maximum(self.scaler.scale_, 1e-3)
        self.pca = PCA(n_components=GUARD_VAR_KEEP, svd_solver="full").fit(self.scaler.transform(x[self.cols]))
        return self

    def score(self, x):
        z = self.scaler.transform(x[self.cols])
        return ((z - self.pca.inverse_transform(self.pca.transform(z))) ** 2).mean(axis=1)


def build(df):
    """All feature groups for every row: raw, context, evidence."""
    ctx = context(df)
    return df[FEATURES], ctx, evidence(df, ctx)
