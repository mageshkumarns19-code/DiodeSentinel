# DiodeSentinel final paper run on Kaggle

Use this guide for the full run with IPs and timestamps. It needs `dslib.py` **v7** or later (all three notebooks print the version they load). v7 loads CSE-CIC-IDS2018 as sampled 5-minute time blocks (about 6M rows, so it fits in RAM), reads only the needed columns as float32, and parses timestamps about 5 times faster. v6 added reading CTU-13 `capture*.binetflow.xz` files directly, maps each capture date to its scenario number (1–13), and treats the improved CSVs' `Attempted Category` column as attempted attacks, which are dropped by default.

## 1. Datasets to add

| Role | Use | Where | Why |
|---|---|---|---|
| Train/valid/test | **Improved CIC-IDS2017** (DistriNet, Engelen et al.), as CSV **with** Src/Dst IP, ports and Timestamp | Kaggle: [Improved CICIDS2017 and CSECICIDS2018](https://www.kaggle.com/datasets/ernie55ernie/improved-cicids2017-and-csecicids2018) (ernie55ernie). If it lacks IPs or timestamps, download from the DistriNet page `intrusion-detection.distrinet-research.be/CNS2022/` and upload it as a private Kaggle dataset | Time split, plus entropy, fan-out and beacon features |
| Train/valid/test | **Original CTU-13** bidirectional `.binetflow` files (StartTime, SrcAddr, DstAddr, Sport, Dport, Label) | Stratosphere Lab, `stratosphereips.org/datasets-ctu13`: one `capture*.binetflow` per scenario folder 1..13. Upload them as a private Kaggle dataset, keeping the folder numbers or the `N-Name-date` file names | Beacon timing needs timestamps and host pairs |
| Held-out (never trained on) | **Improved CSE-CIC-IDS2018**, from the same DistriNet release | Same Kaggle dataset or DistriNet page as above | It uses the same corrected flow meter as training. See section 4 |
| DNS | CIC-Bell-DNS-EXF-2021 | unchanged: `humera11/cicbelldnsexf2021` | |
| DNS names | DGA list | unchanged: `gtkcyber/dga-dataset` | |
| Code | `diodesentinel-lib` | upload `dslib.py` v5 as a new version | |

**Check each new dataset before running 01.** Paste this into a scratch cell:

```python
import glob, pandas as pd
for root in ["<CIC2017 path>", "<CTU13 path>", "<CIC2018 path>"]:
    fs = sorted(glob.glob(root + "/**/*.*", recursive=True)); print(root, len(fs), fs[:3])
    f = [x for x in fs if x.endswith((".csv", ".parquet", ".binetflow"))][0]
    df = pd.read_parquet(f) if f.endswith(".parquet") else pd.read_csv(f, nrows=5)
    print(list(df.columns)[:12]); print(df.iloc[0, :8].to_dict())
```

You should see a source IP, a destination IP, a timestamp and a label in each, under whatever column names. If one is missing, that source cannot support the time split or the window features, so use the DistriNet or Stratosphere download instead.

## 2. Config changes

**01_preprocess (CPU, Internet off).** Only these lines change:

```python
CIC2017_DIR = "/kaggle/input/datasets/ernie55ernie/improved-cicids2017-and-csecicids2018/CICIDS2017_improved"
CTU13_DIR   = "/kaggle/input/datasets/<your-username>/ctu13-binetflow"     # the 13 capture*.binetflow.xz files, not extracted
CIC2018_DIR = "/kaggle/input/datasets/ernie55ernie/improved-cicids2017-and-csecicids2018/<the 2018 subfolder>"  # check the exact name in the Input panel
MAX_ROWS_PER_FILE = None            # already the default
FLOW_FEATURE_SET  = "auto"          # with IPs present this picks "core" + window/beacon features
HELDOUT_MAX_ROWS = 6_000_000        # CSE-CIC-IDS2018 is ~63M rows: keep ~6M as whole 5-min time blocks (default)
CIC2018_BENIGN_KEEP = 1.0           # default; block sampling already bounds RAM
CIC2018_FILES = None                # all 10 days
```

Leave everything else at its default (`SPLIT_MODE="temporal_per_class"`, `EMBARGO_S=60`, `WINDOW_S=10`). At the end, 01 prints `flows with IPs` and `with timestamps`. Both should be close to 100%, and `split_basis` should read `time` for cic2017, ctu13 and cic2018.

**02_train (GPU T4 ×1).** Start from a fresh import, with the new prep dataset as input:

```python
RESUME_FROM = None
REDO_BASELINES = []
REFIT_FUSION = False
FINAL_SEEDS = [42, 43, 44]
RUN_BASELINES = RUN_TUNING = RUN_ABLATION_MODELS = RUN_CV = CV_NEURAL = True
```

**03_evaluate (CPU).** No config changes. Add the new prep dataset and the new 02 output as inputs.

## 3. Run order, RAM and time (rough estimates)

| Step | Hardware | Peak RAM | Time | Then |
|---|---|---|---|---|
| 01 | CPU | ~8–12 GB with dslib v7 | 1–1.5 h (CIC-IDS2018: two fast passes per file, about 2–4 min each) | Save Version, then New Dataset from the output: `diodesentinel-prep-v2` |
| 02 | GPU T4 | ~10–15 GB | 4–7 h (CV is about half). If it stops at 12 h, set `RESUME_FROM` and rerun: finished models are skipped | Save Version |
| 03 | CPU | ~10 GB | 1–2 h (the loss curves recompute window features 108 times) | Download `results/` |

These are estimates, not measurements: the full DistriNet files have not been run yet. CTU-13 background flows (about 90% of rows) carry no label, so they are now dropped while loading to save RAM. Window features for CTU-13 are therefore computed over labelled flows only. State this in the paper.

## 4. Why CIC-IDS2018 transfer was weak, and what changed

On held-out CIC-IDS2018, the hybrid scored 0.196 macro-F1, while test-split scores were around 0.95. Ranked by how much each cause likely contributed:

1. **Different flow meter (main cause).** The training data was DistriNet's *corrected* CIC-IDS2017, regenerated with a fixed CICFlowMeter. The held-out set was the *original* CSE-CIC-IDS2018, built with the buggy version (wrong TCP flow termination, which leaves "TCP appendix" flows). Packet counts, durations and IAT statistics therefore follow different distributions for the same behaviour, and the model learned the corrected tool's distributions. **Fix:** use DistriNet's improved CSE-CIC-IDS2018 as the held-out set, so both sides come from the same corrected meter.
2. **No window or beacon features.** Without IPs and timestamps, the model fell back on about 70 CICFlowMeter statistics, which describe CIC-IDS2017's hosts more than the attacks. DDoS (many sources to one target, low source entropy) and C2 (regular intervals to one host) are behaviours spread across many flows that a single flow record cannot show. **Fix:** data with IPs and timestamps, plus `FLOW_FEATURE_SET="auto"`, which picks the IPFIX core features and the window and beacon features.
3. **Host-fingerprint features.** The TCP initial window size (`Init Fwd/Bwd Win Bytes`) identifies the operating systems of the testbed machines, a well-known shortcut in CIC-IDS2017. **Fix:** dropped by default (`EXCLUDE_FEATS = ds.HOST_FINGERPRINT_FEATS`).
4. **Fixed in passing:** ISO timestamps such as `2017-07-03` were being read day-first, as 7 March. Order within a day was unaffected, but dates are now correct. Benign thinning of CIC-IDS2018 now happens after the window features are computed, so rates and entropy reflect the full traffic. CIC files are read in 1M-row chunks.

The MLP caught C2 on CIC-IDS2018 (F1 0.97) while the tree models did not. That fits point 2: the MLP sees standardised features and depends less on the exact thresholds the tree models learned. With beacon features available, the tree models should pick up C2 too. If the held-out score is still low after this run, report it per class, and check the `extended` feature set as an ablation by setting `FLOW_FEATURE_SET="extended"` in a second 01 run.
