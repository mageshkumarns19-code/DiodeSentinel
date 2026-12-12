# DiodeSentinel: 16 figures and tables for the paper

Figures are 300 dpi PNG plus vector PDF (fonts embedded), sized for a double column (7.16 in) or a single column (3.5 in).
Tables are CSV plus LaTeX (booktabs). All of them are rebuilt from the saved results by `make_figs.py`.
Figures 4, 5 and 15 and Table 1b/1c come from the `05_figures` Kaggle run. `test_probabilities.npz` from that run is kept outside this folder because it is 31 MB.

| # | Item | Type | File | Status |
|---|------|------|------|--------|
| 1 | Overall architecture | Figure | figures/fig01_architecture | ready |
| 2 | Training curves (train loss, validation macro-F1) for the char-CNN, fusion and MLP | Figure | figures/fig02_training_curves | ready |
| 3 | Confusion matrix, test, seed 42 (row % and counts) | Figure | figures/fig03_confusion_matrix | ready |
| 4 | ROC curves: per class, plus attack vs benign for every model on test and on held-out 2018 | Figure | figures/fig04_roc | ready |
| 5 | Precision–recall curves with average precision | Figure | figures/fig05_precision_recall | ready |
| 6 | Datasets, roles and split sizes | Table | tables/table01a_datasets, table01b_split_counts (exact, dataset × class × split), table01c_split_by_view | ready |
| 7 | The 36 passive flow features | Table | tables/table02_features | ready |
| 8 | Model and training configuration | Table | tables/table03_hyperparameters | ready |
| 9 | Per-class precision, recall and F1 on test (mean ± sd, 3 seeds), plus macro-F1, FAR, DR, ECE | Table | tables/table04_per_class_test | ready |
| 10 | Baselines vs hybrid: CV, test, held-out 2018 | Table | tables/table05_baselines | ready |
| 11 | Time-series CV, 5 folds × 3 seeds | Figure | figures/fig11_cv_boxplot | ready |
| 12 | Held-out CIC-IDS2018: transfer gap and per-class F1 | Figure | figures/fig12_heldout_cic2018 | ready |
| 13 | Robustness to one-way loss (macro-F1 and FAR, 3 loss types, with and without augmentation) | Figure | figures/fig13_loss_robustness | ready |
| 14 | Ablation (views removed, window features removed, no augmentation) | Figure | figures/fig14_ablation | ready |
| 15 | Calibration: reliability diagram before and after temperature scaling | Figure | figures/fig15_reliability | ready |
| 16 | Throughput and latency against load | Figure | figures/fig16_throughput_latency | ready |
| S1 | LightGBM feature importance (gain, 3 seeds) | Figure + CSV | figures/figS1_feature_importance, tables/tableS1_feature_importance.csv | ready |
| S2 | Per-class recall under packet + record loss | Figure | figures/figS2_per_class_recall_under_loss | ready |
| S3 | Throughput stress table | Table | tables/tableS2_throughput | ready |
| S4 | ROC-AUC and average precision | Table | tables/tableS3_auc_ap | ready |
| 17 | Statistical significance: McNemar + paired bootstrap on test flow rows; Wilcoxon on the CV folds | Table | tables/table06a_significance_mcnemar, table06b_significance_wilcoxon_cv, table06c_significance_heldout | ready |
| 18 | Comparison with prior work (context only; setups differ) | Table | tables/table07_prior_work | ready |

## Notes for captions
* **Fig 2.** Tree models (LightGBM, RF, XGBoost) have no epochs, so they have no curves. "Accuracy" is reported as validation macro-F1, the early-stopping metric. Accuracy is misleading here because 70 % of the rows are benign. The star marks the checkpoint kept.
* **Fig 3.** Seed 42. The main error is DDoS predicted as benign (3.9 %, 1,503 flows). Benign false alarms are 0.16 %.
* **Fig 12.** The test → held-out drop is the honest generalisation result. Hybrid recon F1 falls to 0.48 because most CIC-IDS2018 days ship without IPs, so the window features are missing.
* **Fig 13.** No-augmentation scores higher macro-F1 at every loss rate. Augmentation keeps false alarms lower once loss exceeds 5 % (0.26 % vs 0.45 % at 20 %). Report it as a trade-off, not a win.
* **Fig 14.** "Without seq view" is left out because it is identical to the full model (there is no SPLT data).
* **Fig 16.** Offered load is compressed replay of 1 M held-out flows (k = 1, 10, 100, 1000) on 4 CPU threads. Every window finished inside the 10 s budget.
* **Fig 4.** Hybrid one-vs-rest macro ROC-AUC is 0.9995 ± 0.0001. On held-out CIC-IDS2018, attack-vs-benign AUC stays at 0.9995 even though macro-F1 drops to 0.863. The model still ranks attacks above benign traffic on the new dataset. The loss comes from naming the attack class (mainly recon) and from the operating threshold, not from detection. MLP is the exception (AUC 0.984).
* **Fig 5.** AP ≥ 0.998 for every class on test. On held-out 2018: hybrid 0.995, XGBoost 0.996, MLP 0.847.
* **Fig 15.** The raw fusion output is already well calibrated (ECE 0.0020). Temperature scaling fitted on Valid B (T = 0.81) slightly raises test ECE to 0.0040 (0.0043 ± 0.0003 over 3 seeds). Report this honestly. Both values are very low, and 99.8 % of rows sit in the top-confidence bin. The low-confidence bins hold under 1,000 rows.
* **Table 6a.** On the same 399,093 test flow rows, RF, XGBoost and MLP are significantly better than the hybrid (Holm p < 1e-100; Δ macro-F1 about −0.005). The hybrid and the LightGBM branch do not differ (p = 0.30). Do not claim the hybrid beats the baselines on in-distribution test data. Its case rests on the DNS view, held-out transfer against RF and MLP, robustness and deployability.
* **Table 6b.** Among the flow models in CV, only XGBoost > RF is significant (14 of 15 folds, Holm p = 0.0013). LightGBM is tied with both. 
* **Table 7.** Every number was checked against the source paper or its publisher page (December 2026). Prior in-distribution results use random or non-temporal splits, so their 98–99.7 % accuracies are not comparable to our temporal-split macro-F1. Cantone et al. is the closest point of comparison for the held-out result: cross-dataset MCC averages 29 %. Our held-out macro-F1 of 0.863 uses a different metric and a coarser 4-class set.
* **Table 6c (notebook 06, all 5.83 M held-out flows).** The hybrid is significantly better than Random Forest (+0.192 macro-F1), MLP (+0.225) and its own LightGBM branch (+0.0074, 1,866 vs 172 discordant rows), so fusion adds value on unseen data. XGBoost is significantly better than the hybrid (−0.065). All Holm-adjusted p < 1e-300. Hybrid over 3 seeds: macro-F1 0.861 ± 0.006, MCC 0.957 ± 0.002, FAR 0.28 %.
