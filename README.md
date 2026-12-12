# DiodeSentinel

Passive multi-view threat detection for unidirectional (data-diode) networks under one-way loss.

This repository holds the code, configuration and result files behind the paper
*"DiodeSentinel: Passive multi-view threat detection for unidirectional (data-diode) networks under one-way loss"*
(submitted to the *Journal of Network and Computer Applications*). Raw datasets and trained model files are **not** included; the notebooks rebuild them from the public datasets.

[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.XXXXXXX.svg)](https://doi.org/10.5281/zenodo.XXXXXXX) <!-- replace after the Zenodo release -->

## What the model does

* **Flow branch:** LightGBM over 36 one-way flow features (per-flow counters plus 10 s window and beaconing features).
* **DNS branch:** character-level CNN over DNS query names, with 11 lexical statistics.
* **Sequence branch:** Transformer over packet-length/timing sequences (implemented, inactive in the paper because no public dataset provides the sequences).
* **Fusion:** MLP over branch probabilities and view-presence flags, trained with 1–20 % simulated packet/record loss and view dropout, then temperature-scaled.

## Repository layout

| Path | Contents |
|---|---|
| `src/dslib.py` | Shared library (v7): loaders, label mapping, leakage-safe temporal split, features, loss channel, models, training, metrics |
| `notebooks/00`–`06` | The full pipeline, in run order (table below) |
| `results/` | Result files from the paper run (CSV/JSON): test, CV, held-out CSE-CIC-IDS2018, throughput, training config and environment |
| `paper/figures`, `paper/tables` | All figures (PNG + PDF) and tables (CSV + LaTeX) in the paper |
| `paper/make_figs.py` | Regenerates the figures and tables from the notebook outputs |
| `docs/` | Detailed Kaggle guide and the final-run checklist |

## Run order (Kaggle)

| Notebook | Hardware | Input | Output |
|---|---|---|---|
| `00_pcap_to_splt` (optional) | CPU | PCAPs | packet sequences (not used in the paper) |
| `01_preprocess` | CPU | raw datasets + `dslib.py` | prepared splits (Parquet) |
| `02_train` | GPU (T4) | output of 01 | models, CV results |
| `03_evaluate` | CPU/GPU | 01 + 02 | test, held-out, loss robustness, ablations, throughput |
| `04_throughput` | CPU (4 threads) | 01 + 02 | compressed-replay stress test |
| `05_figures` | CPU | 01 + 02 | ROC, PR and calibration curves, exact counts |
| `06_heldout_significance` | CPU | 01 + 02 | McNemar tests on held-out CSE-CIC-IDS2018 |

Steps:
1. Upload `src/dslib.py` as a Kaggle dataset (e.g. `diodesentinel-lib`).
2. Add the datasets below to notebook 01 and set the paths in its configuration cell.
3. Run 01, save its output as a dataset, and add it to 02. Continue in order; each notebook lists its inputs in the first cell.

Full instructions: [`docs/NOTEBOOK_GUIDE.md`](docs/NOTEBOOK_GUIDE.md) and [`docs/KAGGLE_FINAL_RUN.md`](docs/KAGGLE_FINAL_RUN.md).

## Datasets (public, not redistributed here)

| Dataset | Role | Source |
|---|---|---|
| CIC-IDS2017, corrected (Engelen et al., 2021) | train / valid / test | DistriNet: https://intrusion-detection.distrinet-research.be/CNS2022/ |
| CTU-13 (Garcia et al., 2014) | train / valid / test | Stratosphere Lab: https://www.stratosphereips.org/datasets-ctu13 |
| CIC-Bell-DNS-EXF-2021 (Mahdavifar et al., 2021) | DNS view | Kaggle `humera11/cicbelldnsexf2021` (original: UNB CIC) |
| DGA domain list | DNS view | Kaggle `gtkcyber/dga-dataset` |
| CSE-CIC-IDS2018, corrected | held out, never trained on | DistriNet (same page as above) |

## Main results (paper run, 3 seeds)

| Setting | Macro-F1 | Notes |
|---|---|---|
| Test split (426,366 rows) | 0.9919 ± 0.0005 | FAR 0.16 %, ECE 0.0043 |
| Held-out CSE-CIC-IDS2018 (5.83 M flows) | 0.861 ± 0.006 | MCC 0.957 |
| 20 % combined one-way loss | 0.991 | FAR 0.26 % (0.45 % without augmentation) |
| Throughput, 4 CPU threads | up to 23,000 flows/s | all 10 s windows real-time |

## Environment

Python 3.13, NumPy 2.1.3, pandas 2.3.3, scikit-learn 1.6.1, LightGBM 4.6.0, XGBoost 3.4.1, PyTorch 2.11 (CUDA), Tesla T4. See `requirements.txt` and `results/training/env.json`. Seeds: 42, 43, 44.

## Regenerating figures and tables

Download the output folders of notebooks 02–06 into `kaggle_outputs/02`…`kaggle_outputs/06`, then:

```bash
pip install -r requirements.txt
python paper/make_figs.py paper_out
```

(Paths can also be set with the environment variables `DS_MODELS`, `DS_EVAL`, `DS_STRESS`, `DS_FIG05`, `DS_SIG06`.)

## Citation

See `CITATION.cff`. Please cite the paper once published.

## License

MIT (see `LICENSE`). The datasets keep their own licences and terms.
