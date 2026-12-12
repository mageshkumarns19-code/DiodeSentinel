# DiodeSentinel hybrid model on Kaggle: how to run

This folder holds the training study for the one-way (data diode) threat detector: four notebooks and one shared library.

| File | Runs on | What it does |
|---|---|---|
| `dslib.py` | n/a | Shared code: loaders, cleaning, time-based split, features, loss simulation, models, training loop, metrics, model bundle |
| `00_pcap_to_splt.ipynb` | CPU, optional | Pulls packet-size and timing sequences, TLS SNI, JA3/JA3S and DNS names out of PCAPs with NFStream. The Transformer branch needs this output. |
| `01_preprocess.ipynb` | CPU | Loads and unifies the datasets, cleans them, applies the time-based 70/15/15 split, builds features inside each split, and writes the loss-augmented training copy |
| `02_train.ipynb` | GPU | Baselines (RF, XGBoost, MLP), tuning, the hybrid model per seed, the no-augmentation and no-SNI variants, and 5-fold time-series CV over 3 seeds |
| `03_evaluate.ipynb` | CPU or GPU | One-time test run: per-class F1, macro-F1, false alarm rate and ECE. Also baselines, held-out CIC-IDS2018, loss-robustness curves, ablations, throughput and latency, sample alerts, and model export |

## The model

* **Flow branch:** LightGBM on IPFIX-style biflow statistics, plus event-time window features. These cover DDoS (rate, source-IP entropy, SYN-only share), recon (fan-out to ports and hosts), exfiltration (out/in byte ratio) and beaconing (inter-arrival median and CV per channel).
* **Sequence branch:** a 2–3 layer Transformer encoder that reads the first 20 packet sizes (signed by direction) and gaps, plus TLS handshake metadata: SNI statistics and JA3/JA3S rarity. It never decrypts anything.
* **DNS branch:** a character CNN over query names, with a side MLP on lexical statistics such as length, entropy, digit ratio and label counts.
* **Fusion:** an MLP over each branch's class probabilities plus a presence flag per view, followed by temperature scaling so the confidence score is calibrated. A missing view is passed as zeros with presence 0.

Training uses the agreed settings: AdamW, lr 1e-3 with cosine decay, weight decay 0.01, batch 256, up to 50 epochs, early stopping after 5 epochs with no gain in validation macro-F1, and class-weighted cross-entropy. LightGBM uses class weights and early stopping (50 rounds) on the same validation block.

**The one-way contribution:** the training data includes a copy made under simulated diode loss. Records are dropped and packets thinned at p ~ U(1%, 20%), and window features are recomputed. In sequences, packets are dropped and their gaps merged into the next packet. The fusion layer also gets random view dropout. 03 then plots macro-F1 and per-class recall at 0–20% loss for this model and for the same model trained without augmentation.

## Leakage controls (the reviewer checklist)

1. IPs, ports used as IDs, flow IDs and timestamps never become model inputs. They are only used to group flows into windows, and 01 asserts this.
2. **Time-based split.** Each (file, class) is cut chronologically into 70/15/15, and rows within 60 s after a cut are dropped. CIC-IDS2017 runs each attack in one burst per day, so a plain per-file cut would leave whole classes out of test. `SPLIT_MODE="temporal_per_file"` is available if you prefer it. 01 asserts that every training flow comes before every test flow in its (file, class).
3. Window and beacon features are computed inside each (file, split), so no window spans two splits.
4. The validation split is cut again in time. `valid_A` handles tuning and early stopping for the branches. `valid_B` trains the fusion layer and is never seen by the branches. The last 20% of `valid_B` early-stops the fusion layer and fits the temperature.
5. Scalers, the JA3 frequency table and the lexical statistics are fitted on training rows only. No SMOTE is used: class weights handle the imbalance.
6. **Test once.** Only 03 reads the test split and CIC-IDS2018, and it changes no model.
7. CV folds use locked hyperparameters and fixed training lengths, so no fold early-stops on its own validation block.

## Step by step on Kaggle

1. **Upload the library.** Go to *Datasets → New Dataset*, upload `dslib.py` and name the dataset `diodesentinel-lib`.
2. **Find the data.** Search Kaggle datasets for these four (slugs vary by uploader, so pick one and copy its path):
   * *"CIC-IDS2017 improved"* or *"CICIDS2017 Engelen corrected"*. This is the corrected version from Engelen et al. 2021. If you can only find the original, use the **TrafficLabelling / GeneratedLabelledFlows** CSVs, which include IPs and timestamps. The *MachineLearningCSV* version has no IPs, so no window features can be built from it.
   * *"CTU-13"*, with the `*.binetflow` files in folders `1`..`13`.
   * *"CIC-Bell-DNS-EXF-2021"*, the stateless-feature CSVs.
   * *"CSE-CIC-IDS2018"*. This is the held-out set and is never trained on.
   * Optional: a labelled DGA domain list with columns domain plus class, such as one of the "DGA domains" datasets. It gives the char-CNN real names, because CIC-Bell-DNS-EXF mostly ships statistics only.
   * Optional: CIC-IDS2017 PCAPs for notebook 00.
3. **Notebook 00 (optional, CPU, Internet on).** Set `PCAP_GLOB` to one day at a time. Save the output as dataset `diodesentinel-splt`.
4. **Notebook 01 (CPU).** Add the datasets plus `diodesentinel-lib` as inputs, then edit the paths in the configuration cell. If RAM runs short, set `MAX_ROWS_PER_FILE` (CIC-IDS2018 already keeps 25% of benign rows by default). Run it, *Save Version*, then create a dataset from its output called `diodesentinel-prep`. This dataset contains `dslib.py`, so 02 and 03 need nothing else.
5. **Notebook 02 (GPU T4/P100).** Add `diodesentinel-prep` and run it. Every neural model checkpoints after each epoch, and finished models are skipped on rerun. If the 12-hour limit hits, *Save Version*, add the output as an input, set `RESUME_FROM` to its `models` folder and run again. Turn off `RUN_CV`, `CV_NEURAL` or `RUN_TUNING` to save quota. To retrain only some baselines, set `RESUME_FROM` to the earlier `models` folder and `REDO_BASELINES = ["xgb"]` (or `"rf"`, `"mlp"`): every finished model is skipped.
6. **Notebook 03.** Add `diodesentinel-prep` and the 02 output. For honest enclave throughput numbers, run it on CPU.

Rough quota: 01 needs no GPU. 02 trains small models (under 1M parameters each). The CV loop (5 folds × 3 seeds × 4 models) costs the most, so run it in a separate session if needed.

## What 03 writes (maps to paper tables and figures)

| Output | Use in the paper |
|---|---|
| `test_per_class_f1.csv`, `results.json → test.summary` | Main results: per-class F1, macro-F1, false alarm rate, detection rate and ECE, mean ± std over seeds |
| `confusion_test.png` | Confusion matrix |
| `test_baselines_vs_hybrid.csv` | Comparison with RF, XGBoost, MLP and LightGBM alone |
| `heldout_cic2018.csv` | Cross-dataset generalisation |
| `models/cv_summary.csv` (from 02) | 5-fold time-series CV, mean ± std |
| `loss_robustness*.csv/png` | Robustness to one-way loss, with vs without augmentation |
| `ablations.csv` | Ablations: each view removed or alone, no SNI, no window features |
| `results.json → throughput` | Stated throughput (flows/s, CPU) and latency (per-window p50/p95/p99, single event) |
| `alerts_sample.jsonl` | Sample alerts in the standard schema: timestamp, flow_id, threat_class, confidence, severity, evidence |
| `diodesentinel_model/` | Exported bundle: `Bundle.load(dir)` in `dslib.py` restores it |

## Datasets without IPs or timestamps (e.g. the dhoogla Parquet uploads)

The loaders read CSV and Parquet. Some Kaggle uploads, including dhoogla's `distrinetcicids2017`, `ctu13` and `csecicids2018`, removed the IPs, ports and timestamps. The code still runs on them, but it changes three things, and 01 prints a warning when it happens:

* **Split.** Each (file, class) is split by **row order** instead of time, with 0.5% of rows dropped after each cut. Every row records `split_basis` (`time`, `row_order` or `random`), so the basis shows in the results.
* **Window and beacon features are empty.** These are source-IP entropy, fan-out and inter-arrival regularity. The flow branch then runs on per-flow statistics, and `FLOW_FEATURE_SET="auto"` switches on the extended CICFlowMeter statistics to compensate.
* **Replay throughput** is measured in fixed 2,000-row micro-batches instead of 10-second event-time windows.

**For the paper, use versions that keep IPs and timestamps for CIC-IDS2017 and CTU-13.** Detection methods (a) DDoS entropy, (b) beacon periodicity and (e) scan fan-out from the problem statement all need them, and reviewers expect a split by time. Good sources: the DistriNet/KU Leuven improved CIC-IDS2017 CSVs (they keep Src/Dst IP, ports and Timestamp), and the original CTU-13 `.binetflow` files from the Stratosphere Lab (they keep StartTime and addresses). Upload them as private Kaggle datasets. Keeping CIC-IDS2018 without IPs is fine, because it is only the held-out flow-level test.

## Known gaps in the data (handled in the code, state them in the paper)

* **Packet sequences** are not in any of the four CSV datasets. The Transformer branch only trains when notebook 00 has extracted them from PCAPs. Without them it is switched off, and the fusion layer runs on the flow and DNS views.
* **DNS names.** CIC-Bell-DNS-EXF-2021 mostly provides lexical statistics, not raw names. The DNS branch then learns from the statistics alone, with the CNN part masked out. Add a DGA list, or the PCAP route, to train the char-CNN on real names.
* **No labelled source for class (d), encrypted malware, or class (f), exfiltration.** 01 drops classes with fewer than 50 training rows and reports this. Options: set `LabelPolicy(infiltration_as_exfil=True)`, which is weak because CIC "Infiltration" is mixed, or add a labelled source such as Stratosphere malware captures with TLS for (d), or DiodeSentinel's simulator, labelled as synthetic.
* **CIC-IDS2018** CSVs mostly lack IPs, so window features are missing for those rows. Ten percent of the augmented training copy has window features blanked for this reason, and 03 reports a "no window features" ablation.
* **CTU-13** exports only total packet counts. In scenarios 4, 10 and 11 (Rbot DDoS), botnet UDP/ICMP flows are labelled DDoS. All other botnet flows are labelled C2, and background flows are dropped. This is a stated heuristic, and you can change it in `LabelPolicy`.
* **Labels marked "Attempted"** in the corrected CIC-IDS2017 are dropped by default (`keep_attempted_as_benign`). Web attacks, brute force and Heartbleed are outside the six classes and are dropped too.

## How this was checked

All four notebooks were executed end to end with `DS_SMOKE=1`. That setting writes tiny fake files in the real datasets' column layouts (CIC-IDS2017 with leading-space headers, `inf` values, duplicates and 12-hour timestamps, CIC-IDS2018 with repeated header rows, CTU-13 binetflow, CIC-Bell-DNS-EXF folders, a DGA list and SPLT parquet). It also ran notebook 00 on a small generated PCAP. **The smoke-test scores mean nothing**, because the fake traffic is easy by design. The code has not yet been run on the real datasets, so expect to adjust the paths and possibly a column alias or two in `FLOW_ALIASES` the first time.

To rerun the smoke test locally: `pip install lightgbm xgboost torch scikit-learn pyarrow nbconvert`, then run each notebook with `DS_SMOKE=1 jupyter nbconvert --execute`, in a folder that contains `dslib.py`.

## Reproducibility

Seeds are fixed, and `env.json` / `bundle.json` record library versions and the GPU. `meta.json` records every preprocessing option and input path, and `tuned.json` records the locked hyperparameters and the tuning scores.
