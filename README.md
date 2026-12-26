# Auditing overlapping GNN community detectors

Code, data and raw results for the paper *Communities that are not there: an audit of overlapping graph neural network detectors and of the rules meant to catch their errors*.

We run overlapping community detectors on graphs that have no communities, and compare ten rules for deciding which reported communities to keep.

## Main experiments

| Experiment | Run and analysis | Protocol | Results | Summary |
|---|---|---|---|---|
| Reproduction check | `experiments/stage2/reproduction.py` | `docs/12` | `results/stage2/` | `docs/13` |
| Audit on graphs without communities | `experiments/stage2/null_graphs.py` | `docs/12` | `results/stage2/` | `docs/14` |
| Signals for whole graphs | `experiments/stage3/` | `docs/15` | `results/stage3/` | `docs/17` |
| Rules for single communities | `experiments/stage4/` | `docs/19` | `results/stage4/` | `docs/20` |
| Seed agreement on twin graphs | `experiments/stage5/` | `docs/21` | `results/stage5/` | `docs/22` |

Earlier work is included as well: the calibration of the swap test (`docs/03` to `05`), its use as a filter for NOCD, which did not improve accuracy (`docs/06`, `07`), and two attempts to repair it for triangles, which both failed (`docs/08` to `11`). `docs/16` is a superseded draft that was never run.

Each protocol was frozen before its run. `FREEZE.json` in the results folder holds the SHA-256 checksums of the protocol, code and settings. The protocols are published unedited, so they contain working notes and some links to planning documents that are not part of this repository.

## Folders

| Path | Content |
|---|---|
| `algorithms/` | Swap test, triangle versions, multiple testing |
| `models/` | One interface for all detectors |
| `evaluation/` | ONMI, F1, whole-graph signals |
| `data/` | Processed networks, generators, download and preprocessing |
| `configs/`, `experiments/`, `results/` | Settings, scripts, raw results. `pilot/`, `exploratory/` and `derivation_checks/` are not confirmatory |
| `visualization/` | Builds the paper's figures and tables from the stored results |
| `third_party/` | Authors' code of NOCD, DynaResGCN and DSF-OCD, with their licences |

## Setup

Python 3.15.1 on Windows 11, CPU only.

```
python -m venv .venv
.venv/Scripts/python.exe -m pip install -r requirements-lock.txt
.venv/Scripts/python.exe -m pytest tests
```

Two components must be fetched separately. Without them, the tests that use them stop with "file not found":

- **OSLOM** (GPL): download `OSLOM2.tar.gz` from oslom.org, check it against `third_party/DOWNLOADS.json`, unpack it to `third_party/oslom_src/`, and run `third_party/oslom_build/build.sh`. Anything that uses OSLOM needs it, including rule R7.
- **UCoDe reference code** (no stated licence): only needed by the test that checks the UCoDe port. Files and versions are in `third_party/DOWNLOADS.json`.

`python experiments/stage5/analyse_seed_rule.py` and the other `analyse_*.py` scripts recompute the summaries from the stored raw results. Figures need a LaTeX installation with pgfplots: `python visualization/paper_assets.py`.

## Data sources

- Facebook ego-networks and co-authorship networks (`fb_*`, `mag_*`): from the [NOCD repository](https://github.com/shchur/overlapping-community-detection). The Facebook networks are originally from McAuley and Leskovec (2014).
- Amazon and DBLP: from the [SNAP collection](https://snap.stanford.edu/data/), Yang and Leskovec (2015).

`data/processed/` holds the cleaned versions used here; `data/README.md` describes the cleaning. Please cite the original sources. The code in `third_party/` keeps its own licences.

## Licence

MIT, see `LICENSE`. It covers our own code, protocols and results. It does not cover `third_party/`, where each folder keeps its authors' licence, or the networks in `data/processed/` and the Amazon and DBLP samples in `results/stage5/samples/`, which remain under the terms of their original sources.
