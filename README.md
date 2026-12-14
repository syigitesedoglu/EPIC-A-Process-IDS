# Process-Level Intrusion Detection on EPIC A

**PROCESS-LEVEL INTRUSION DETECTION ON EPIC A:
TEMPORAL CONTEXT, CONSISTENCY EVIDENCE, AND A LOCKED
EVALUATION**

Replication code and paper materials for the EPIC A study presented at **MEETCON-X** (5th International Scientific Research Congress, 2–4 December 2026, Ankara).

> **Publication status.** The full text is published in the **ISBN-listed MEETCON-X proceedings booklet** (**ISBN 979-8-89695-647-1**, pp. **815–821**). PDF: [MEETCON-X Congress Book](https://415bec9c-ba1a-490e-bde8-58595d6b5ae4.filesusr.com/ugd/614b1f_9f6d10d1b6554f529fa79ee74e7e861c.pdf). Please cite the proceedings version below (and this repository for the code).

## Why this repository exists

EPIC A is a public, labeled process dataset (Tan et al., SmartGridComm 2024). Separately, public notebook baselines such as [Mei et al. (2025)](https://github.com/Yutian2024/Machine-Learning-for-Power-Grid-Intrusion-Detection) classical models and reported [PowerBERT](https://doi.org/10.1109/SmartGridComm52983.2022.9961017)-style scores (Zeng et al., SmartGridComm 2022) already give helpful starting points. Different studies may use different splits or score definitions, so it can be hard to compare results side by side.

This repository adds one more open reference under a single **run-aware, locked** protocol with **true macro F1**:

- see the exact method and the locked final numbers
- reuse the protocol in follow-on work
- spot gaps (for example FDIA1 / TDA2) or try stronger detectors — and improve on them

In short: we hope this locked process-level baseline makes EPIC A a little easier to build on.

---

## Paper

| Field | Value |
| --- | --- |
| **Title** | Process-Level Intrusion Detection on EPIC A: Temporal Context, Consistency Evidence, and a Locked Evaluation |
| **Authors** | Selçuk Yiğit Esedoğlu; Asst. Prof. Mehmet Yavuz Yağcı |
| **Affiliation** | Istanbul University-Cerrahpaşa, Department of Computer Engineering |
| **Venue** | MEETCON-X — 5th International Scientific Research Congress |
| **Dates** | 2–4 December 2026 |
| **Proceedings** | MEETCON-X Congress Book / Proceedings — **ISBN 979-8-89695-647-1**, pp. **815–821** ([PDF](https://415bec9c-ba1a-490e-bde8-58595d6b5ae4.filesusr.com/ugd/614b1f_9f6d10d1b6554f529fa79ee74e7e861c.pdf)) |
| **Keywords** | EPIC A; process-level intrusion detection; false data injection; temporal context; evaluation protocol; macro F1 |

Paper metadata: [`docs/paper/README.md`](docs/paper/README.md).

### Suggested citation

```text
Esedoğlu, S. Y., & Yağcı, M. Y. (2026). Process-level intrusion detection on EPIC A:
Temporal context, consistency evidence, and a locked evaluation. In MEETCON-X —
5th International Scientific Research Congress Proceedings Book
(ISBN 979-8-89695-647-1, pp. 815–821). Ankara, Türkiye, 2–4 December 2026.
PDF: https://415bec9c-ba1a-490e-bde8-58595d6b5ae4.filesusr.com/ugd/614b1f_9f6d10d1b6554f529fa79ee74e7e861c.pdf
```

Replication code for this paper is in this repository (optional to cite separately).

---

## What this repository contains

- **Layered detector** on EPIC A process signals: temporal context (past 10/30 rows in-run), command–measurement consistency checks, and a normal-only PCA reconstruction score, with a classical **Random Forest** as the final classifier.
- **Locked, run-aware evaluation**: 26 development runs (GroupKFold) + 7 held-out final runs scored once; primary metric **true macro F1**.
- A **frozen** archive of that locked protocol (`frozen_2026-11-08_epica/`) — see below.
- Paper citation metadata and key figures.

**Headline locked-final result (true macro F1):** **0.743** (proposed method), above DT / RF / *k*-NN / LR baselines under the same split. Per-family scores are mixed: strong on FDIA2–4 and TDA1; **FDIA1** and **TDA2** remain blind spots in the process-only view.

---

## System flow

High-level path from public EPIC A rows to the locked final score:

```mermaid
flowchart LR
  A[EPIC A raw CSV<br/>+ per-run files] --> B[01 assign run IDs]
  B --> C[02 lock split<br/>26 dev / 7 final]
  C --> D[Features<br/>raw + temporal<br/>+ consistency + PCA score]
  D --> E[03–05 develop on<br/>dev folds only]
  E --> F[06 locked final<br/>score once]
  F --> G[outputs/ + figures]
  F -.-> H[07–09 post-hoc / CI<br/>optional]
```

Method side (what goes into the Random Forest):

```mermaid
flowchart TB
  R[Process row in a run] --> T[Temporal context<br/>past 10 / 30 rows in-run]
  R --> C[Consistency evidence<br/>command vs measurement]
  R --> P[PCA guard score<br/>fit on normal dev only]
  T --> RF[Random Forest]
  C --> RF
  P --> RF
  RF --> Y[Normal / FDIA / TDA]
```

---

## Repository layout

```text
src/
  epica.py              # data paths, protocol constants, metrics
  epica_method.py       # feature layers + Guard / PCA score
scripts/
  01_…09_…              # pipeline steps (see table below)
  make_figures_epica.py # paper figures from outputs/
outputs/                # CSV results used in the paper
frozen_2026-11-08_epica/  # locked protocol + scores from 2026-11-08
docs/paper/             # paper metadata / citation for the ISBN proceedings
docs/figures/           # paper / talk figures
data/                   # place EPIC Attack Datasets here (not shipped)
```

### What each script does

| Script | Role |
| --- | --- |
| `01_epica_run_ids.py` | Map every raw CSV row to its run id (needed for run-aware splits). Writes `outputs/epica_run_ids.csv`. |
| `02_epica_protocol_check.py` | Print the locked split: which runs are final, which folds are development. No training. |
| `03_epica_baselines_dev.py` | Mei-style classical baselines (DT, RF, *k*-NN, LR) on **development** runs only. |
| `04_epica_method_dev.py` | Our method on development folds, layer by layer (raw → +context → +evidence → +PCA score). |
| `05_epica_method_tune.py` | Last development checks (e.g. slow context / persistence). Choices locked here; final still untouched. |
| `06_epica_final.py` | **Locked final:** train on all development runs, score the seven held-out runs **once**. Writes final CSVs. |
| `07_epica_posthoc_tda2.py` | Optional post-hoc: why TDA2 on `TDA2_4` was missed. |
| `08_epica_posthoc_shortcuts.py` | Optional post-hoc: does the model lean on power level or flag-timing shortcuts? |
| `09_epica_ci.py` | Optional: bootstrap confidence intervals on final predictions. |
| `make_figures_epica.py` | Rebuild `docs/figures/` charts from the final CSVs (not required for scores). |

Run order for a full reproduce: **01 → 02 → 03 → 04 → 05 → 06**. Steps **07–09** are diagnostics after the lock.

---

## Data (required to re-run)

This repo does **not** redistribute the EPIC Attack Datasets. Obtain the public EPIC A release ([Tan et al., SmartGridComm 2024](https://doi.org/10.1109/SmartGridComm60555.2024.10738043); dataset: [smartgridadsc/EPIC_Attack_Datasets](https://github.com/smartgridadsc/EPIC_Attack_Datasets)) and place it at:

```text
data/EPIC_Attack_Datasets/
  dataset_raw/dataset_EPICA_raw.csv
  EPICA_Dataset/…
```

Alternatively:

```bash
# Windows PowerShell
$env:EPIC_A_DATA = "C:\path\to\EPIC_Attack_Datasets"
```

See [`data/README.md`](data/README.md).

---

## Setup

```bash
python -m venv .venv
# Windows:
.venv\Scripts\activate
pip install -r requirements.txt
```

---

## Reproduce (high level)

From the repository root (with data in place):

```bash
python scripts/01_epica_run_ids.py
python scripts/02_epica_protocol_check.py
python scripts/03_epica_baselines_dev.py
python scripts/04_epica_method_dev.py
python scripts/05_epica_method_tune.py
python scripts/06_epica_final.py          # locked final (run once)
```

Optional post-hoc / CI: `07_`, `08_`, `09_` (see table above). Figures: `python scripts/make_figures_epica.py`.

---

## What “frozen” means

Design choices (features, model settings, which runs are final) were fixed on the **development** runs. The seven held-out runs were then scored **once**. We call that a *locked* evaluation: you do not keep retuning after seeing the final numbers.

`frozen_2026-11-08_epica/` is a dated snapshot of that moment (8 November 2026): the scripts and result CSVs used for the paper figures. Later edits under `scripts/` or `src/` do not change what that folder records.

**Locked final runs:** `FDIA1_4`, `FDIA2_4`, `TDA1_5`, `FDIA3_5`, `FDIA4_x17524`, `FDIA4_5`, `TDA2_4`.

---

## Method sketch

1. **Temporal context** — summaries of the same run’s recent past only (no future leakage).
2. **Consistency evidence** — flags when commands / protection flags disagree with physical measurements.
3. **PCA guard score** — reconstruction error fit on normal development rows only; passed as a continuous feature (not a hard alarm threshold).
4. **Classifier** — Random Forest (200 trees; settings locked on development runs).

---

## Related work / dataset credit

- [Tan et al., SmartGridComm 2024](https://doi.org/10.1109/SmartGridComm60555.2024.10738043) — EPIC A labeled MITM attacks; data: [github.com/smartgridadsc/EPIC_Attack_Datasets](https://github.com/smartgridadsc/EPIC_Attack_Datasets).
- Classical notebooks: [Mei et al., 2025](https://github.com/Yutian2024/Machine-Learning-for-Power-Grid-Intrusion-Detection) (University of Toronto project). Publicly reported PowerBERT-style scores: [Zeng et al., SmartGridComm 2022](https://doi.org/10.1109/SmartGridComm52983.2022.9961017) ([code](https://github.com/fridge23/PowerBERT)). Useful touchstones; we place our comparison under one locked, run-aware split and true macro F1 (see `docs/figures/`). PowerBERT is separate from the Tan et al. dataset paper.
- EPIC testbed literature (iTrust / SUTD and follow-on studies).

---

## License

This repository’s code and documentation are © 2026 Selçuk Yiğit Esedoğlu and Mehmet Yavuz Yağcı, released under the [MIT License](LICENSE).

If you use this work, please cite the MEETCON-X proceedings version (**ISBN 979-8-89695-647-1**, pp. 815–821; see citation block above).

## Contact

- Selçuk Yiğit Esedoğlu — `s.esedoglu@ogr.iuc.edu.tr`
- Asst. Prof. Mehmet Yavuz Yağcı — `myavuz.yagci@iuc.edu.tr`
