"""Figures for the experiment 2 report (EPIC A final); not part of the pipeline."""
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "outputs"
FIG = Path(__file__).resolve().parent / "figures"
FIG.mkdir(exist_ok=True)
plt.rcParams.update({"font.size": 9, "axes.grid": True, "grid.alpha": 0.3, "figure.dpi": 150})
ATTACKS = ["FDIA1", "FDIA2", "FDIA3", "FDIA4", "TDA1", "TDA2"]
COLORS = {"ours": "#1f5f99", "DT": "#9bb7d4", "RF": "#e07b39", "KNN": "#2a9d8f", "LR": "#c9c9c9",
          "PowerBERT (reported)": "#7b4f9e"}
NAMES = {"ours": "Bizim yöntem", "PowerBERT (reported)": "PowerBERT (raporlanan)"}

pa = pd.read_csv(OUT / "epica_final_per_attack.csv")

# 1) true F1 per attack type, real time order
models = ["ours", "DT", "RF", "KNN", "LR"]
fig, ax = plt.subplots(figsize=(10, 3.0))
x, w = np.arange(len(ATTACKS)), 0.16
for k, m in enumerate(models):
    vals = pa[pa["model"] == m].set_index("attack")["F1_attack"].reindex(ATTACKS)
    bars = ax.bar(x + (k - 2) * w, vals, w, color=COLORS[m], label=NAMES.get(m, m))
    if m == "ours":
        ax.bar_label(bars, fmt="%.2f", fontsize=7)
ax.set_xticks(x, ATTACKS)
ax.set_ylim(0, 1.12)
ax.set_ylabel("Saldırı sınıfı F1 (gerçek)")
ax.legend(fontsize=7.5, ncol=5, loc="upper center", bbox_to_anchor=(0.5, -0.12))
fig.tight_layout()
fig.savefig(FIG / "epica_final_per_attack.png")
plt.close(fig)

# 2) PowerBERT's own view: their 'f1' = (P+R)/2 and the true F1, ours vs PowerBERT
fig, axes = plt.subplots(1, 2, figsize=(10, 2.9), sharey=True)
for ax, col, title in [(axes[0], "pb_f1", "PowerBERT'in formülü: (P + R) / 2"),
                       (axes[1], "pb_true_F1", "Aynı kurgu, gerçek F1")]:
    for k, m in enumerate(["ours", "PowerBERT (reported)"]):
        vals = pa[pa["model"] == m].set_index("attack")[col].reindex(ATTACKS)
        bars = ax.bar(x + (k - 0.5) * 0.36, vals, 0.36, color=COLORS[m], label=NAMES[m])
        ax.bar_label(bars, fmt="%.2f", fontsize=6.5)
    ax.set_xticks(x, ATTACKS)
    ax.set_title(title, fontsize=9)
    ax.set_ylim(0, 1.15)
handles, labels = axes[0].get_legend_handles_labels()
fig.legend(handles, labels, fontsize=7.5, ncol=2, loc="lower center")
fig.tight_layout(rect=(0, 0.08, 1, 1))
fig.savefig(FIG / "epica_powerbert.png")
plt.close(fig)
print("written", FIG / "epica_final_per_attack.png", FIG / "epica_powerbert.png")
