"""DiodeSentinel paper figures and tables from saved results (V5 training, V2 eval, 04 throughput)."""
import json, os, sys
import numpy as np, pandas as pd, torch
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch

# Point these at the unzipped Kaggle outputs: 02 -> models/, 03 -> results/, 04 -> results/, 05 -> figures05/, 06 -> sig06/
import os as _os
V5 = _os.environ.get("DS_MODELS", "kaggle_outputs/02/models")
EV = _os.environ.get("DS_EVAL", "kaggle_outputs/03/results")
TP = _os.environ.get("DS_STRESS", "kaggle_outputs/04/results")
OUT = sys.argv[1] if len(sys.argv) > 1 else "paper_out"
FIG = os.path.join(OUT, "figures"); TAB = os.path.join(OUT, "tables")
os.makedirs(FIG, exist_ok=True); os.makedirs(TAB, exist_ok=True)

# validated categorical palette, fixed order
C = ["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#008a17", "#6a4ce2", "#ec4647"]
MK = ["o", "s", "^", "D", "v", "P", "X", "*"]
TXT, TXT2, GRID = "#191919", "#666666", "#e6e6e6"
BLUES = ["#f4f9fe", "#dcebfc", "#9dc8f7", "#519ced", "#2370cd", "#0f4a96", "#0e3d7e"]
plt.rcParams.update({
    "font.family": "DejaVu Sans", "font.size": 8, "axes.titlesize": 8.5, "axes.labelsize": 8,
    "xtick.labelsize": 7, "ytick.labelsize": 7, "legend.fontsize": 7, "axes.edgecolor": "#999999",
    "axes.linewidth": 0.6, "axes.labelcolor": TXT, "xtick.color": TXT2, "ytick.color": TXT2,
    "text.color": TXT, "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.5,
    "axes.spines.top": False, "axes.spines.right": False, "lines.linewidth": 1.5,
    "lines.markersize": 4, "legend.frameon": False, "savefig.dpi": 300, "savefig.bbox": "tight",
    "pdf.fonttype": 42, "ps.fonttype": 42, "axes.axisbelow": True})
W1, W2 = 3.5, 7.16  # single / double column width (in)
LAB = ["benign", "ddos", "c2_beacon", "dga_tunnel", "recon"]
PRETTY = {"benign": "Benign", "ddos": "DDoS", "c2_beacon": "C2 beacon", "dga_tunnel": "DGA / tunnel", "recon": "Recon"}

def save(fig, name):
    for ext in ("png", "pdf"):
        fig.savefig(os.path.join(FIG, f"{name}.{ext}"))
    plt.close(fig); print("saved", name)

def panel(ax, s):
    ax.text(-0.02, 1.04, s, transform=ax.transAxes, fontweight="bold", fontsize=9, ha="right", va="bottom")

def to_tex(df, name, caption, label, index=False):
    df.to_csv(os.path.join(TAB, f"{name}.csv"), index=index)
    tex = df.to_latex(index=index, escape=True, column_format=None)
    tex = tex.replace("\\toprule", "\\toprule").replace("±", "$\\pm$")
    with open(os.path.join(TAB, f"{name}.tex"), "w") as f:
        f.write("\\begin{table}[t]\n\\centering\n\\small\n" f"\\caption{{{caption}}}\n\\label{{{label}}}\n" + tex + "\\end{table}\n")
    return df

results = json.load(open(f"{EV}/results.json"))
bundles = {s: json.load(open(f"{V5}/full/seed{s}/bundle.json")) for s in (42, 43, 44)}
flow_feats = bundles[42]["flow_feats"]
cfg = bundles[42]["cfg"]

# ------------------------------------------------------------------ Fig 1 architecture
def fig_architecture():
    fig, ax = plt.subplots(figsize=(W2, 4.0)); ax.set_xlim(0, 100); ax.set_ylim(0, 56); ax.axis("off"); ax.grid(False)
    def box(x, y, w, h, title, body="", fc="#ffffff", ec="#999999", tc=TXT, lw=0.8, ls="-"):
        ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.2,rounding_size=1.0", fc=fc, ec=ec, lw=lw, ls=ls))
        ax.text(x + w / 2, y + h - 1.4, title, ha="center", va="top", fontsize=6.5, fontweight="bold", color=tc)
        if body:
            ax.text(x + w / 2, y + h - 4.4, body, ha="center", va="top", fontsize=6.0, color=TXT2, linespacing=1.4)
    def arrow(x0, y0, x1, y1, c="#666666", ls="-"):
        ax.add_patch(FancyArrowPatch((x0, y0), (x1, y1), arrowstyle="-|>", mutation_scale=7, color=c, lw=0.9, ls=ls, shrinkA=0, shrinkB=0))
    for x, t in [(6.5, "Sources"), (17.5, "One-way"), (39, "Preprocessing"), (65, "Branches"), (88.5, "Decision")]:
        ax.text(x, 54.3, t, fontsize=6.8, color=TXT2, fontstyle="italic", ha="center")
    ax.plot([1, 99], [53, 53], color=GRID, lw=0.6)
    box(0.5, 33, 12, 17, "Live network", "hosts and\nservices,\nmirrored via\nSPAN / TAP")
    box(0.5, 8, 12, 21, "Training data", "CIC-IDS2017\nCTU-13\nCIC-Bell-\nDNS-EXF-2021\nDGA list")
    box(14.5, 17, 6.2, 28, "Data\ndiode", "\n\nno\nreturn\npath", fc="#f4f9fe", ec=C[0], lw=1.2)
    arrow(12.9, 41.5, 14.3, 37); arrow(12.9, 18.5, 14.3, 25)
    box(23, 38, 32.5, 12, "Passive record extraction", "flow records (36 features)\nDNS query names\npacket sequences (SPLT, optional)")
    box(23, 19.5, 32.5, 15, "Leakage-safe preparation", "dedupe; temporal 70/15/15 split per class\n60 s embargo; features built per split\n10 s windows: fan-out, entropy, SYN share\nbeacon inter-arrival median and CV")
    box(23, 2.5, 32.5, 13.5, "Loss augmentation (train only)", "random 1–20 % drop of packets\nand flow records, mimicking\nunacknowledged one-way loss", fc="#fffaf0", ec=C[3], ls="--")
    arrow(21.0, 31, 23.3, 44); arrow(39, 37.8, 39, 34.7); arrow(39, 16.2, 39, 19.3, c=C[3], ls="--")
    box(57.5, 38, 17, 12, "Flow branch", "LightGBM\n127 leaves, lr 0.1", fc="#f4f9fe", ec=C[0], lw=1.1)
    box(57.5, 22, 17, 12, "Sequence branch", "Transformer encoder\nd 64, 4 heads,\n2 layers", ec="#b3b3b3", ls=":", tc=TXT2)
    box(57.5, 6, 17, 12, "DNS branch", "character CNN\nemb 32, 64 filters", fc="#fff5ef", ec=C[1], lw=1.1)
    for y, dotted in ((44, False), (28, True), (12, False)):
        arrow(55.7, 27, 57.3, y, c="#b3b3b3" if dotted else "#666666", ls=":" if dotted else "-")
    box(78, 29, 21, 21, "Fusion", "5-class probabilities\n+ view-presence flags\nMLP (hidden 64)\nview dropout 0.2\ntemperature scaling", fc="#f0fbf8", ec=C[2], lw=1.2)
    for y, dotted in ((44, False), (28, True), (12, False)):
        arrow(74.8, y, 77.8, 39.5 + (y - 28) * 0.3, c="#b3b3b3" if dotted else "#666666", ls=":" if dotted else "-")
    box(78, 6, 21, 17, "Alerts", "benign, DDoS, C2 beacon,\nDGA / tunnel, recon\nJSONL to SOC\n(10 s window latency)")
    arrow(88.5, 28.8, 88.5, 23.2)
    ax.text(57.5, 0.6, "Dotted: branch implemented but inactive (no SPLT data).", fontsize=5.8, color=TXT2)
    save(fig, "fig01_architecture")

# ------------------------------------------------------------------ Fig 2 training curves
def fig_training():
    mlp = torch.load(f"{V5}/baselines/mlp_ckpt.pt", map_location="cpu", weights_only=False)["state"]["history"]
    fig, axes = plt.subplots(2, 3, figsize=(W2, 3.9), sharex="col")
    cols = [("cnn", "DNS branch (char-CNN)"), ("fusion", "Fusion head"), ("mlp", "MLP baseline (flows)")]
    for j, (key, title) in enumerate(cols):
        runs = [(f"seed {s}", bundles[s]["cfg"]["history"][key], C[i], MK[i]) for i, s in enumerate((42, 43, 44))] if key != "mlp" else [("seed 42", mlp, C[0], MK[0])]
        for name, h, c, m in runs:
            ep = [r["epoch"] for r in h]; tl = [r["train_loss"] for r in h]; vf = [r["val_macro_f1"] for r in h]
            best = int(np.argmax(vf))
            axes[0, j].plot(ep, tl, color=c, marker=m, ms=2.5, lw=1.2, label=name)
            axes[1, j].plot(ep, vf, color=c, marker=m, ms=2.5, lw=1.2, label=name)
            axes[1, j].plot(ep[best], vf[best], marker="*", ms=8, color=c, mec="white", mew=0.6, zorder=5)
        axes[0, j].set_title(title); axes[0, j].set_yscale("log")
        axes[1, j].set_xlabel("Epoch")
        if key != "mlp": axes[0, j].legend(loc="upper right")
    axes[0, 0].set_ylabel("Training loss (weighted CE, log)"); axes[1, 0].set_ylabel("Validation macro-F1")
    fig.text(0.5, -0.01, "★ = checkpoint kept (best validation macro-F1; early stopping, patience 5). Tree models (LightGBM, RF, XGBoost) have no epochs.", ha="center", fontsize=6.5, color=TXT2)
    for j, ax in enumerate(axes[0]): panel(ax, "abc"[j])
    for j, ax in enumerate(axes[1]): panel(ax, "def"[j])
    fig.tight_layout(); save(fig, "fig02_training_curves")

# ------------------------------------------------------------------ Fig 3 confusion
def fig_confusion():
    cm = np.array(results["test"]["per_seed"][0]["confusion"], float)
    n = cm.sum(1, keepdims=True); pct = cm / n * 100
    from matplotlib.colors import LinearSegmentedColormap, LogNorm
    cmap = LinearSegmentedColormap.from_list("blues", BLUES)
    fig, ax = plt.subplots(figsize=(W1 + 0.4, 3.2)); ax.grid(False)
    im = ax.imshow(np.clip(pct, 0.01, 100), cmap=cmap, norm=LogNorm(0.01, 100))
    for i in range(5):
        for j in range(5):
            dark = pct[i, j] > 2
            ax.text(j, i - 0.12, f"{pct[i, j]:.2f}%" if cm[i, j] else "0", ha="center", va="center", fontsize=6.8, color="white" if dark else TXT, fontweight="bold" if i == j else None)
            ax.text(j, i + 0.22, f"{int(cm[i, j]):,}", ha="center", va="center", fontsize=5.6, color="white" if dark else TXT2)
    t = [PRETTY[l] for l in LAB]
    ax.set_xticks(range(5), t, rotation=30, ha="right"); ax.set_yticks(range(5), t)
    ax.set_xlabel("Predicted class"); ax.set_ylabel("True class")
    for s in ax.spines.values(): s.set_visible(False)
    ax.set_xticks(np.arange(-.5, 5), minor=True); ax.set_yticks(np.arange(-.5, 5), minor=True)
    ax.grid(which="minor", color="white", lw=2); ax.tick_params(which="minor", length=0)
    cb = fig.colorbar(im, ax=ax, fraction=0.046, pad=0.03); cb.set_label("Row-normalised (% of true class, log)"); cb.outline.set_visible(False)
    save(fig, "fig03_confusion_matrix")

# ------------------------------------------------------------------ Fig 11 CV
def fig_cv():
    cv = pd.read_csv(f"{V5}/cv_results.csv")
    order = [("char_cnn", "DNS char-CNN"), ("lightgbm", "LightGBM (flow branch)"), ("random_forest", "Random Forest"), ("xgboost", "XGBoost")]
    fig, axes = plt.subplots(1, 3, figsize=(W2, 2.5))
    rng = np.random.default_rng(0)
    for k, (met, lab, scale) in enumerate([("macro_f1", "Macro-F1", 1), ("false_alarm_rate", "False-alarm rate (%)", 100), ("attack_detection_rate", "Attack detection rate", 1)]):
        ax = axes[k]
        for i, (m, name) in enumerate(order):
            v = cv.loc[cv.model == m, met].values * scale
            ax.boxplot(v, positions=[i], widths=0.5, showfliers=False, patch_artist=True,
                       boxprops=dict(facecolor="white", edgecolor="#999999", lw=0.8), medianprops=dict(color=TXT, lw=1.2),
                       whiskerprops=dict(color="#999999", lw=0.8), capprops=dict(color="#999999", lw=0.8))
            ax.scatter(i + rng.uniform(-0.15, 0.15, len(v)), v, s=12, color=C[i], marker=MK[i], edgecolor="white", lw=0.4, zorder=3)
        ax.set_xticks(range(4), [o[1].replace(" (flow branch)", "") for o in order], rotation=25, ha="right")
        ax.set_ylabel(lab); panel(ax, "abc"[k])
    fig.suptitle("5-fold forward-chaining time-series CV × 3 seeds (n = 15 per model)", fontsize=8, color=TXT2, y=1.02)
    fig.tight_layout(); save(fig, "fig11_cv_boxplot")

# ------------------------------------------------------------------ Fig 12 held-out
def fig_heldout():
    te = pd.read_csv(f"{EV}/test_baselines_vs_hybrid.csv", index_col=0)
    ho = pd.read_csv(f"{EV}/heldout_cic2018.csv", index_col=0)
    models = list(ho.index)
    fig, (a, b) = plt.subplots(1, 2, figsize=(W2, 2.8), gridspec_kw=dict(width_ratios=[1, 1.6]))
    for i, m in enumerate(models):
        a.plot([te.loc[m, "macro_f1"], ho.loc[m, "macro_f1"]], [i, i], color="#cccccc", lw=2, zorder=1)
        a.scatter(te.loc[m, "macro_f1"], i, color=TXT2, s=22, marker="o", zorder=2, label="CIC-IDS2017 test" if i == 0 else None)
        a.scatter(ho.loc[m, "macro_f1"], i, color=C[i], s=30, marker=MK[i], zorder=3, edgecolor="white", lw=0.5, label=None)
        a.text(ho.loc[m, "macro_f1"], i - 0.28, f"{ho.loc[m, 'macro_f1']:.3f}", ha="center", fontsize=6.3)
    a.scatter([], [], color="#999999", marker="s", s=22, label="CIC-IDS2018 held-out (coloured)")
    a.set_yticks(range(len(models)), models); a.set_ylim(len(models) - 0.5, -0.7); a.set_xlabel("Macro-F1"); a.set_xlim(0.55, 1.02)
    a.legend(loc="upper center", bbox_to_anchor=(0.4, -0.2), ncol=2, fontsize=6.3); panel(a, "a"); a.set_title("Test vs unseen dataset")
    cls = ["F1 benign", "F1 ddos", "F1 c2_beacon", "F1 recon"]
    x = np.arange(len(cls)); w = 0.16
    for i, m in enumerate(models):
        b.bar(x + (i - 2) * w, ho.loc[m, cls], width=w - 0.02, color=C[i], label=m, edgecolor="white", lw=0.4)
    b.set_xticks(x, [PRETTY[c[3:]] for c in cls]); b.set_ylabel("F1 on CIC-IDS2018 (held out)"); b.set_ylim(0, 1.05)
    b.legend(ncol=3, loc="upper center", bbox_to_anchor=(0.5, -0.12), fontsize=6.3); panel(b, "b"); b.set_title("Per-class F1, held-out CIC-IDS2018")
    fig.tight_layout(); save(fig, "fig12_heldout_cic2018")

# ------------------------------------------------------------------ Fig 13 loss robustness
def fig_loss():
    raw = pd.read_csv(f"{EV}/loss_robustness_raw.csv")
    g = raw.groupby(["model", "mode", "p"]).agg(["mean", "std"]).reset_index()
    models = ["hybrid (loss-augmented)", "hybrid (no augmentation)"]; mlab = ["Loss-augmented training", "No augmentation"]
    modes = [("packets", "Packet loss only"), ("records", "Flow-record loss only"), ("both", "Packets + records")]
    fig, axes = plt.subplots(2, 3, figsize=(W2, 3.8), sharex=True, sharey="row")
    for j, (md, title) in enumerate(modes):
        for i, m in enumerate(models):
            d = g[(g.model == m) & (g["mode"] == md)]
            p = d["p"] * 100
            for r, (met, sc) in enumerate([("macro_f1", 1), ("false_alarm_rate", 100)]):
                mu = d[(met, "mean")] * sc; sd = d[(met, "std")].fillna(0) * sc
                axes[r, j].plot(p, mu, color=C[i], marker=MK[i], ms=3.5, label=mlab[i])
                axes[r, j].fill_between(p, mu - sd, mu + sd, color=C[i], alpha=0.18, lw=0)
        axes[0, j].set_title(title); axes[1, j].set_xlabel("Drop rate at test time (%)")
    axes[0, 0].set_ylabel("Macro-F1"); axes[1, 0].set_ylabel("False-alarm rate (%)")
    axes[0, 0].legend(loc="lower left")
    for k, ax in enumerate(axes.flat): panel(ax, "abcdef"[k])
    fig.tight_layout(); save(fig, "fig13_loss_robustness")
    # supplementary: per-class recall, both mode
    fig, axes = plt.subplots(1, 5, figsize=(W2, 2.2), sharex=True)
    for k, cl in enumerate(LAB):
        for i, m in enumerate(models):
            d = g[(g.model == m) & (g["mode"] == "both")]
            axes[k].plot(d["p"] * 100, d[(f"recall_{cl}", "mean")], color=C[i], marker=MK[i], ms=3, label=mlab[i])
        axes[k].set_title(PRETTY[cl]); axes[k].set_xlabel("Drop rate (%)")
        axes[k].yaxis.set_major_formatter(matplotlib.ticker.FormatStrFormatter("%.4f")); axes[k].tick_params(axis="y", labelsize=6)
    axes[0].set_ylabel("Recall (packets + records dropped)")
    h, l = axes[0].get_legend_handles_labels(); fig.tight_layout(rect=(0, 0, 1, 0.9)); fig.legend(h, l, loc="upper center", ncol=2, bbox_to_anchor=(0.5, 1.0)); save(fig, "figS2_per_class_recall_under_loss")

# ------------------------------------------------------------------ Fig 14 ablation
def fig_ablation():
    ab = pd.read_csv(f"{EV}/ablations.csv", index_col=0).drop(index="without seq view")
    names = {"full hybrid": "Full hybrid (all views)", "no loss augmentation (clean test)": "Trained without loss augmentation",
             "dns view only (rows that have it)": "DNS view only (DNS rows)", "flow view only (rows that have it)": "Flow view only (flow rows)",
             "no window features (inference)": "Window features removed", "without dns view": "DNS view removed", "without flow view": "Flow view removed"}
    ab = ab.loc[list(names)]
    fig, (a, b) = plt.subplots(1, 2, figsize=(W2, 2.5), sharey=True, gridspec_kw=dict(width_ratios=[1.4, 1]))
    y = np.arange(len(ab))
    cols = [C[0] if i == 0 else ("#9dc8f7" if v > 0.98 else "#519ced") for i, v in enumerate(ab.macro_f1)]
    a.barh(y, ab.macro_f1, color=cols, height=0.62)
    for yi, v in zip(y, ab.macro_f1): a.text(v + 0.012, yi, f"{v:.4f}", va="center", fontsize=6.6, bbox=dict(fc="white", ec="none", pad=0.6))
    a.axvline(ab.macro_f1.iloc[0], color=TXT2, lw=0.8, ls="--")
    a.set_yticks(y, [names[i] for i in ab.index]); a.invert_yaxis(); a.set_xlim(0, 1.12); a.set_xlabel("Macro-F1 (test, seed 42)"); panel(a, "a")
    b.barh(y, ab.false_alarm_rate * 100, color=cols, height=0.62)
    for yi, v in zip(y, ab.false_alarm_rate * 100): b.text(v + 0.05, yi, f"{v:.2f}%", va="center", fontsize=6.6)
    b.set_xlabel("False-alarm rate (%)"); b.set_xlim(0, 4.2); panel(b, "b")
    fig.tight_layout(); save(fig, "fig14_ablation")

# ------------------------------------------------------------------ Fig 16 throughput
def fig_throughput():
    t = pd.read_csv(f"{TP}/throughput_stress.csv")
    fig, (a, b) = plt.subplots(1, 2, figsize=(W2, 2.6))
    a.plot(t.offered_rate_flows_per_s, t.sustained_flows_per_s, color=C[0], marker=MK[0], label="Sustained (feature build + model)")
    a.plot(t.offered_rate_flows_per_s, t.model_only_flows_per_s, color=C[1], marker=MK[1], label="Model inference only")
    lim = [100, 3e5]; a.plot(lim, lim, color="#999999", lw=0.8, ls="--", label="Sustained = offered (real-time limit)")
    for _, r in t.iterrows(): a.annotate(f"k={int(r.compression_k)}", (r.offered_rate_flows_per_s, r.sustained_flows_per_s), textcoords="offset points", xytext=(-4, 6), ha="right", fontsize=6, color=TXT2)
    a.set_xscale("log"); a.set_yscale("log"); a.set_xlim(*lim); a.set_ylim(*lim)
    a.set_xlabel("Offered load (flows/s)"); a.set_ylabel("Throughput (flows/s)"); a.legend(loc="lower right", fontsize=6.3); panel(a, "a")
    for i, (q, nm) in enumerate([("latency_ms_p50", "p50"), ("latency_ms_p95", "p95"), ("latency_ms_p99", "p99")]):
        b.plot(t.flows_per_window, t[q] / 1000, color=C[i], marker=MK[i], label=f"{nm} window latency")
    b.axhline(10, color="#999999", lw=0.8, ls="--"); b.set_ylim(-0.3, 11.2); b.set_xlim(1e3, 2e5); b.text(1100, 10.25, "10 s window length (real-time budget)", fontsize=6, color=TXT2)
    b.set_xscale("log"); b.set_xlabel("Flows per 10 s window"); b.set_ylabel("Processing latency (s)"); b.legend(loc="center left", fontsize=6.3); panel(b, "b")
    fig.tight_layout(); save(fig, "fig16_throughput_latency")

# ------------------------------------------------------------------ Fig S1 feature importance
def fig_importance():
    import lightgbm as lgb
    imps = []
    for s in (42, 43, 44):
        bst = lgb.Booster(model_file=f"{V5}/full/seed{s}/lgbm_flow.txt")
        g = bst.feature_importance("gain"); imps.append(g / g.sum() * 100)
    imps = np.array(imps); mu, sd = imps.mean(0), imps.std(0)
    df = pd.DataFrame({"feature": flow_feats[:len(mu)], "gain_pct": mu, "std": sd}).sort_values("gain_pct", ascending=False)
    df.to_csv(os.path.join(TAB, "tableS1_feature_importance.csv"), index=False)
    top = df.head(20).iloc[::-1]
    win = top.feature.str.startswith(("w_", "b_"))
    fig, ax = plt.subplots(figsize=(W1 + 0.4, 3.6))
    ax.barh(top.feature, top.gain_pct, xerr=top["std"], color=np.where(win, C[1], C[0]), height=0.65, error_kw=dict(lw=0.6, capsize=1.5, ecolor=TXT2))
    ax.set_xlabel("Share of total split gain (%), mean ± sd over 3 seeds")
    from matplotlib.patches import Patch
    ax.legend(handles=[Patch(color=C[0], label="per-flow feature"), Patch(color=C[1], label="10 s window / beacon feature")], loc="lower right")
    ax.tick_params(axis="y", labelsize=6.5)
    save(fig, "figS1_feature_importance")

# ------------------------------------------------------------------ tables
FEAT_DESC = {
 "log_duration": ("Per-flow", "log(1+duration)"), "log_pkts_total": ("Per-flow", "log packets, both directions"),
 "log_bytes_total": ("Per-flow", "log bytes, both directions"), "log_pkts_out": ("Per-flow", "log packets, forward"),
 "log_pkts_in": ("Per-flow", "log packets, backward"), "log_bytes_out": ("Per-flow", "log bytes, forward"),
 "log_bytes_in": ("Per-flow", "log bytes, backward"), "bpp_out": ("Per-flow", "mean bytes per packet, forward"),
 "bpp_in": ("Per-flow", "mean bytes per packet, backward"), "bpp_total": ("Per-flow", "mean bytes per packet, total"),
 "log_out_in_ratio": ("Per-flow", "log ratio forward/backward bytes"), "frac_out": ("Per-flow", "share of bytes sent forward"),
 "log_rate_bps": ("Per-flow", "log throughput (bytes/s)"), "syn_only": ("Per-flow", "SYN without payload (half-open)"),
 "proto_tcp": ("Protocol/port", "one-hot TCP"), "proto_udp": ("Protocol/port", "one-hot UDP"), "proto_icmp": ("Protocol/port", "one-hot ICMP"),
 "dport_wellknown": ("Protocol/port", "dst port < 1024"), "dport_registered": ("Protocol/port", "dst port 1024–49151"),
 "dport_ephemeral": ("Protocol/port", "dst port ≥ 49152"), "dport_reflection": ("Protocol/port", "amplification-prone port (DNS, NTP, SSDP, …)"),
 "w_dst_flows": ("Window, per destination", "flows to dst in 10 s window"), "w_dst_uniq_src": ("Window, per destination", "distinct sources to dst"),
 "w_dst_src_entropy": ("Window, per destination", "Shannon entropy of sources"), "w_dst_src_entropy_norm": ("Window, per destination", "entropy / log(#sources)"),
 "w_dst_uniq_src_ratio": ("Window, per destination", "distinct sources / flows"), "w_dst_syn_frac": ("Window, per destination", "fraction of SYN-only flows"),
 "w_src_flows": ("Window, per source", "flows from src in 10 s window"), "w_src_uniq_dst": ("Window, per source", "fan-out: distinct destinations"),
 "w_src_uniq_dport": ("Window, per source", "distinct destination ports"), "w_src_log_bytes_out": ("Window, per source", "log bytes sent by src"),
 "w_src_out_in_ratio": ("Window, per source", "src send/receive byte ratio"), "b_n_prev": ("Beaconing, per src–dst pair", "earlier flows of the same pair"),
 "b_iat_med": ("Beaconing, per src–dst pair", "median inter-arrival time"), "b_iat_cv": ("Beaconing, per src–dst pair", "IAT coefficient of variation (periodicity)"),
 "b_bytes_cv": ("Beaconing, per src–dst pair", "bytes coefficient of variation"),
}

def tables():
    # T1a datasets
    t1 = pd.DataFrame([
        ["CIC-IDS2017 (improved, Engelen et al.)", "Flow records", "Flow", "benign, ddos, recon, c2_beacon (botnet)", "Train / validation / test"],
        ["CTU-13 (bidirectional NetFlow)", "Flow records", "Flow", "benign, c2_beacon, ddos (scen. 4, 10, 11)", "Train / validation / test"],
        ["CIC-Bell-DNS-EXF-2021", "DNS queries", "DNS", "benign, dga_tunnel (exfiltration)", "Train / validation / test"],
        ["DGA domain list", "Domain names", "DNS", "dga_tunnel", "Train / validation / test"],
        ["CSE-CIC-IDS2018 (improved)", "Flow records", "Flow", "benign, ddos, recon, c2_beacon", "Held-out generalisation only"],
    ], columns=["Dataset", "Record type", "View", "Classes contributed", "Role"])
    to_tex(t1, "table01a_datasets", "Datasets, views and roles.", "tab:datasets")
    t1b = pd.DataFrame([
        ["Flow rows", "≈2.02 M", "≈180 K", "≈203 K", "399,093", "≈5.83 M"],
        ["DNS rows", "≈127 K", "—", "—", "27,273", "—"],
        ["Packet-sequence rows", "0", "0", "0", "0", "0"],
    ], columns=["View", "Train (70 %)", "Valid A", "Valid B", "Test (15 %)", "Held-out CIC-IDS2018"])
    to_tex(t1b, "table01b_split_sizes", "Split sizes (time-ordered, 60 s embargo). Approximate values are replaced with exact per-class counts by notebook 05.", "tab:splits")
    # T2 features
    t2 = pd.DataFrame([[f, *FEAT_DESC.get(f, ("", ""))] for f in flow_feats], columns=["Feature", "Group", "Description"])
    t2 = t2[["Group", "Feature", "Description"]]
    to_tex(t2, "table02_features", "The 36 passive flow features (computed from one-way observable fields only).", "tab:features")
    # T3 hyperparameters
    tr = cfg["train"]; m = cfg["model"]
    t3 = pd.DataFrame([
        ["Flow branch", "LightGBM", f"num_leaves {cfg['lgbm']['num_leaves']}, learning rate {cfg['lgbm']['learning_rate']}, early stop on validation macro-F1 (100 rounds), class weights"],
        ["DNS branch", "Character CNN", f"embedding {m['cnn']['emb']}, {m['cnn']['filters']} filters, dropout {m['cnn']['dropout']}"],
        ["Sequence branch", "Transformer encoder", f"d_model {m['seq']['d_model']}, {m['seq']['n_heads']} heads, {m['seq']['n_layers']} layers, FF {m['seq']['ff']}, dropout {m['seq']['dropout']} (inactive: no SPLT)"],
        ["Fusion", "MLP", f"hidden {m['fusion']['hidden']}, dropout {m['fusion']['dropout']}, view dropout {cfg['view_dropout']}, inputs = branch probabilities + presence flags"],
        ["Optimiser (neural)", "AdamW", f"lr {tr['lr']}, weight decay {tr['weight_decay']}, cosine schedule, batch {tr['batch_size']}, AMP"],
        ["Stopping", "Early stopping", f"max {tr['epochs']} epochs, patience {tr['patience']} on validation macro-F1"],
        ["Class imbalance", "Weighted cross-entropy", f"inverse-frequency weights, capped at {tr['max_class_weight']:.0f}"],
        ["Loss augmentation", "Random drop", f"packet and record drop p ~ U({cfg['aug_p'][0]}, {cfg['aug_p'][1]}) during training"],
        ["Calibration", "Temperature scaling", "T fitted on Valid B (T = " + ", ".join(f"{bundles[s]['T']:.2f}" for s in (42, 43, 44)) + " for seeds 42–44)"],
        ["Tuning grid", "Valid A", "LightGBM leaves {31, 127} × lr {0.05, 0.1}; CNN dropout {0.2, 0.4} × filters {64, 128}"],
        ["Evaluation", "Protocol", "seeds 42, 43, 44; 5-fold forward-chaining CV; temporal 70/15/15 split; held-out CIC-IDS2018"],
        ["Hardware", "Kaggle", "NVIDIA Tesla T4 (training); 4 CPU threads (throughput)"],
    ], columns=["Component", "Choice", "Setting"])
    to_tex(t3, "table03_hyperparameters", "Model and training configuration.", "tab:hparams")
    # T4 per-class
    ps = results["test"]["per_seed"]
    rows = []
    for c in LAB:
        P = [s["per_class"][c]["precision"] for s in ps]; R = [s["per_class"][c]["recall"] for s in ps]; F = [s["per_class"][c]["f1"] for s in ps]
        rows.append([PRETTY[c], f"{np.mean(P):.4f} ± {np.std(P, ddof=1):.4f}", f"{np.mean(R):.4f} ± {np.std(R, ddof=1):.4f}", f"{np.mean(F):.4f} ± {np.std(F, ddof=1):.4f}", f"{ps[0]['per_class'][c]['support']:,}"])
    sm = results["test"]["summary"]
    rows.append(["Macro-F1", "", "", sm["macro_f1"], f"{ps[0]['n']:,}"])
    rows.append(["Weighted-F1", "", "", sm["weighted_f1"], ""])
    rows.append(["False-alarm rate", "", "", sm["false_alarm_rate"], ""])
    rows.append(["Attack detection rate", "", "", sm["attack_detection_rate"], ""])
    rows.append(["ECE (15 bins)", "", "", sm["ece"], ""])
    t4 = pd.DataFrame(rows, columns=["Class / metric", "Precision", "Recall", "F1", "Support"])
    to_tex(t4, "table04_per_class_test", "Hybrid model on the CIC-IDS2017 + CTU-13 + DNS test split (mean ± sd over 3 seeds).", "tab:perclass")
    # T5 baselines
    te = pd.read_csv(f"{EV}/test_baselines_vs_hybrid.csv", index_col=0); ho = pd.read_csv(f"{EV}/heldout_cic2018.csv", index_col=0)
    cv = pd.read_csv(f"{V5}/cv_results.csv"); cvm = {"Random Forest": "random_forest", "XGBoost": "xgboost", "LightGBM branch only": "lightgbm"}
    ts = json.load(open(f"{V5}/train_summary.json"))["baselines_validA_macro_f1"]
    rows = []
    for m in te.index:
        c = cv[cv.model == cvm[m]].macro_f1 if m in cvm else None
        rows.append([m, f"{c.mean():.4f} ± {c.std():.4f}" if c is not None else "—", f"{te.loc[m, 'macro_f1']:.4f}", f"{te.loc[m, 'false_alarm_rate'] * 100:.2f}", f"{te.loc[m, 'attack_detection_rate'] * 100:.2f}",
                     f"{ho.loc[m, 'macro_f1']:.4f}", f"{ho.loc[m, 'false_alarm_rate'] * 100:.2f}", f"{ho.loc[m, 'attack_detection_rate'] * 100:.2f}"])
    t5 = pd.DataFrame(rows, columns=["Model", "CV macro-F1", "Test macro-F1", "Test FAR (%)", "Test DR (%)", "Held-out macro-F1", "Held-out FAR (%)", "Held-out DR (%)"])
    to_tex(t5, "table05_baselines", "Baselines vs hybrid on flow rows: time-series CV, CIC-IDS2017 test, and unseen CIC-IDS2018.", "tab:baselines")
    # T6 throughput (supplementary)
    t = pd.read_csv(f"{TP}/throughput_stress.csv")
    t6 = pd.DataFrame({"Compression k": t.compression_k, "Flows / window": t.flows_per_window.round(0).astype(int), "Offered (flows/s)": t.offered_rate_flows_per_s.round(0).astype(int),
                       "Sustained (flows/s)": t.sustained_flows_per_s.round(0).astype(int), "Model only (flows/s)": t.model_only_flows_per_s.round(0).astype(int),
                       "Feature share (%)": (t.feature_share * 100).round(1), "p50 (ms)": t.latency_ms_p50.round(0).astype(int), "p99 (ms)": t.latency_ms_p99.round(0).astype(int),
                       "Real-time windows (%)": (t.real_time_ok * 100).round(0).astype(int)})
    to_tex(t6, "tableS2_throughput", "Throughput and latency on 1 M held-out flows (4 CPU threads).", "tab:throughput")


F05 = _os.environ.get("DS_FIG05", "kaggle_outputs/05/figures05")

def fig_reliability():
    d = np.load(f"{F05}/test_probabilities.npz"); y = d["y_test"]
    def ece(P, n_bins=15):
        conf, pred = P.max(1), P.argmax(1); e = 0.0
        for lo, hi in zip(np.linspace(0, 1, n_bins + 1)[:-1], np.linspace(0, 1, n_bins + 1)[1:]):
            m = (conf > lo) & (conf <= hi)
            if m.any(): e += m.mean() * abs((pred[m] == y[m]).mean() - conf[m].mean())
        return e
    T = bundles[42]["T"]
    fig, (a, h) = plt.subplots(1, 2, figsize=(W2, 2.9), gridspec_kw=dict(width_ratios=[1.1, 1]))
    a.plot([0, 1], [0, 1], color="#999999", lw=0.8, ls="--", label="perfect calibration")
    edges = np.linspace(0, 1, 16)
    for i, (name, P) in enumerate([("before temperature scaling", d["hybrid_uncalibrated"]), (f"after (T = {T:.2f})", d["hybrid_seed42"])]):
        conf, pred = P.max(1), P.argmax(1)
        b = np.clip(np.digitize(conf, edges[1:-1]), 0, 14)
        n = np.bincount(b, minlength=15); ok = n > 0
        acc = np.array([(pred[b == k] == y[b == k]).mean() if n[k] else np.nan for k in range(15)])
        cf = np.array([conf[b == k].mean() if n[k] else np.nan for k in range(15)])
        a.plot(cf[ok], acc[ok], color=C[i], lw=1.0, alpha=0.8)
        a.scatter(cf[ok], acc[ok], s=6 + 40 * np.sqrt(n[ok] / n.max()) * 3, color=C[i], marker=MK[i], edgecolor="white", lw=0.5, zorder=3,
                  label=f"{name}: ECE {ece(P):.4f}")
        h.hist(conf, bins=edges, color=C[i], alpha=0.85 if i else 1, histtype="stepfilled" if i else "step", lw=1.2, label=name)
    Pa = d["hybrid_seed42"]; top = Pa.max(1) > 14 / 15
    a.text(0.98, 0.04, f"{top.mean() * 100:.1f} % of test rows fall in the top bin\n(confidence > 0.93, accuracy {(Pa[top].argmax(1) == y[top]).mean():.4f}).\nMarker area ∝ rows in the bin.", transform=a.transAxes, fontsize=6.3, color=TXT2, ha="right")
    a.set_xlabel("Mean predicted confidence"); a.set_ylabel("Observed accuracy"); a.set_xlim(0.3, 1.02); a.set_ylim(0, 1.02)
    a.legend(loc="upper left", fontsize=6.3); a.set_title("Reliability, test split (15 bins, seed 42)"); panel(a, "a")
    h.set_yscale("log"); h.set_xlim(0.3, 1.02); h.set_xlabel("Predicted confidence (max class probability)"); h.set_ylabel("Rows (log)")
    h.legend(loc="upper left", fontsize=6.3); h.set_title("Confidence distribution"); panel(h, "b")
    fig.tight_layout(); save(fig, "fig15_reliability")
    eces = [ece(d[f"hybrid_seed{s}"]) for s in (42, 43, 44)]
    print("ECE after T per seed", eces, "before", ece(d["hybrid_uncalibrated"]))

def tables_05():
    import shutil
    for f in ("fig04_roc", "fig05_precision_recall"):
        for ext in ("png", "pdf"): shutil.copy(f"{F05}/{f}.{ext}", os.path.join(FIG, f"{f}.{ext}"))
    t = pd.read_csv(f"{F05}/table01_dataset_split_counts.csv")
    names = {"cic2017": "CIC-IDS2017", "ctu13": "CTU-13", "dnsexf": "CIC-Bell-DNS-EXF-2021", "dga_list": "DGA list", "cic2018": "CSE-CIC-IDS2018", "ALL": "Total"}
    t["dataset"] = t["dataset"].map(names).fillna(t["dataset"]); t["label"] = t["label"].map(PRETTY).fillna(t["label"])
    t = t.rename(columns={"dataset": "Dataset", "label": "Class", "train": "Train", "valid_A": "Valid A", "valid_B": "Valid B", "test": "Test", "heldout": "Held-out", "total": "Total"})
    for c in ["Train", "Valid A", "Valid B", "Test", "Held-out", "Total"]: t[c] = t[c].map(lambda v: f"{int(v):,}")
    to_tex(t, "table01b_split_counts", "Exact rows per dataset, class and split (time-ordered split, 60 s embargo; CSE-CIC-IDS2018 is held out).", "tab:splits")
    v = pd.read_csv(f"{F05}/table01_split_by_view.csv").rename(columns={"view": "View", "train": "Train", "valid_A": "Valid A", "valid_B": "Valid B", "test": "Test", "heldout": "Held-out"})
    v["View"] = v["View"].map({"flow": "Flow records", "dns": "DNS queries"}).fillna(v["View"])
    for c in v.columns[1:]: v[c] = v[c].map(lambda x: f"{int(x):,}")
    to_tex(v, "table01c_split_by_view", "Rows per view and split.", "tab:views")
    for f in ("table01b_split_sizes.csv", "table01b_split_sizes.tex"):
        p = os.path.join(TAB, f)
        if os.path.exists(p): os.remove(p)
    a = pd.read_csv(f"{F05}/auc_summary.csv")
    a["class"] = a["class"].map(PRETTY).fillna(a["class"])
    a["ROC-AUC"] = [f"{m:.5f}" + (f" ± {s:.5f}" if s == s else "") for m, s in zip(a.roc_auc_mean, a.roc_auc_sd)]
    a["AP"] = [(f"{m:.5f}" + (f" ± {s:.5f}" if s == s else "")) if m == m else "—" for m, s in zip(a.ap_mean, a.ap_sd)]
    a = a.rename(columns={"scope": "Scope", "class": "Class / model"})[["Scope", "Class / model", "ROC-AUC", "AP"]]
    to_tex(a, "tableS3_auc_ap", "ROC-AUC and average precision (hybrid per class: mean ± sd over 3 seeds; attack vs benign: seed 42).", "tab:auc")

if __name__ == "__main__":
    for f in [fig_architecture, fig_training, fig_confusion, fig_cv, fig_heldout, fig_loss, fig_ablation, fig_throughput, fig_importance, tables, tables_05, fig_reliability]:
        f()

# ------------------------------------------------------------------ significance + prior work (appended)
def _macro_f1_fast(y, p, C, present):
    cm = np.bincount(y * C + p, minlength=C * C).reshape(C, C).astype(float)
    tp = np.diag(cm); fp = cm.sum(0) - tp; fn = cm.sum(1) - tp
    f1 = np.divide(2 * tp, 2 * tp + fp + fn, out=np.zeros(C), where=(2 * tp + fp + fn) > 0)
    return f1[present].mean()

def _holm(p):
    p = np.asarray(p); o = np.argsort(p); m = len(p); adj = np.empty(m); run = 0
    for r, i in enumerate(o):
        run = max(run, min(1, (m - r) * p[i])); adj[i] = run
    return adj

def table_significance():
    from scipy.stats import chi2, wilcoxon
    d = np.load(f"{F05}/test_probabilities.npz"); y = d["y_test_flow"].astype(int); Cn = d["flow_hybrid"].shape[1]
    present = sorted(np.unique(y)); ph = d["flow_hybrid"].argmax(1)
    names = {"flow_random": "Random Forest", "flow_xgboost": "XGBoost", "flow_mlp": "MLP", "flow_lightgbm": "LightGBM branch only"}
    rng = np.random.default_rng(0); n = len(y); B = 1000
    boots = [rng.integers(0, n, n) for _ in range(B)]
    rows = []
    for k, nm in names.items():
        pb = d[k].argmax(1); hc, bc = ph == y, pb == y
        n01, n10 = int((hc & ~bc).sum()), int((~hc & bc).sum())
        stat = (abs(n01 - n10) - 1) ** 2 / (n01 + n10) if n01 + n10 else 0.0
        diff = np.array([_macro_f1_fast(y[i], ph[i], Cn, present) - _macro_f1_fast(y[i], pb[i], Cn, present) for i in boots])
        rows.append({"Comparison": f"Hybrid vs {nm}", "Hybrid macro-F1": _macro_f1_fast(y, ph, Cn, present), "Other macro-F1": _macro_f1_fast(y, pb, Cn, present),
                     "dlo": np.percentile(diff, 2.5), "dhi": np.percentile(diff, 97.5), "Only hybrid correct": n01, "Only other correct": n10, "chi2": stat, "p": chi2.sf(stat, 1)})
    a = pd.DataFrame(rows); a["p_holm"] = _holm(a.p)
    a["Δ macro-F1 [95 % CI]"] = [f"{h - o:+.5f} [{lo:+.5f}, {hi:+.5f}]" for h, o, lo, hi in zip(a["Hybrid macro-F1"], a["Other macro-F1"], a.dlo, a.dhi)]
    a["McNemar χ²"] = a.chi2.map(lambda v: f"{v:.1f}")
    a["p (Holm)"] = a.p_holm.map(lambda v: "< 1e-100" if v < 1e-100 else f"{v:.3g}")
    a["Better"] = [("hybrid" if r.n01 > r.n10 else "other") if r.p_holm < 0.05 else "no difference" for r in a.assign(n01=a["Only hybrid correct"], n10=a["Only other correct"]).itertuples()]
    outA = a[["Comparison", "Δ macro-F1 [95 % CI]", "Only hybrid correct", "Only other correct", "McNemar χ²", "p (Holm)", "Better"]]
    to_tex(outA, "table06a_significance_mcnemar", "Paired tests on the 399,093 test flow rows (seed 42): McNemar with continuity correction, Holm-adjusted; 95 % CI of the macro-F1 difference from 1,000 paired bootstrap resamples.", "tab:mcnemar")
    cv = pd.read_csv(f"{V5}/cv_results.csv").pivot_table(index=["seed", "fold"], columns="model", values="macro_f1")
    lab = {"lightgbm": "LightGBM (flow branch)", "random_forest": "Random Forest", "xgboost": "XGBoost", "char_cnn": "DNS char-CNN"}
    pairs = [("lightgbm", "random_forest"), ("lightgbm", "xgboost"), ("random_forest", "xgboost")]
    rb = []
    for p, q in pairs:
        w = wilcoxon(cv[p], cv[q])
        rb.append({"Comparison": f"{lab[p]} vs {lab[q]}", "Mean A": cv[p].mean(), "Mean B": cv[q].mean(), "Wins A/B": f"{int((cv[p] > cv[q]).sum())}/{int((cv[p] < cv[q]).sum())}", "W": w.statistic, "p": w.pvalue})
    b = pd.DataFrame(rb); b["p_holm"] = _holm(b.p)
    b = pd.DataFrame({"Comparison": b.Comparison, "Mean macro-F1 (A)": b["Mean A"].map(lambda v: f"{v:.4f}"), "Mean macro-F1 (B)": b["Mean B"].map(lambda v: f"{v:.4f}"),
                      "Folds won A/B": b["Wins A/B"], "Wilcoxon W": b.W.map(lambda v: f"{v:.0f}"), "p (Holm)": b.p_holm.map(lambda v: f"{v:.4f}"),
                      "Significant (α = 0.05)": b.p_holm.map(lambda v: "yes" if v < 0.05 else "no")})
    to_tex(b, "table06b_significance_wilcoxon_cv", "Wilcoxon signed-rank tests on the 15 paired CV folds (5 forward-chaining folds × 3 seeds), Holm-adjusted. Flow models only; the fusion head was not cross-validated.", "tab:wilcoxon")
    print(outA.to_string()); print(b.to_string())

def table_prior_work():
    rows = [
        ["Sharafaldin et al. (2018), ICISSP, doi:10.5220/0006639801080116", "CIC-IDS2017 (original release)", "RF; ID3", "Not time-ordered", "Weighted F1 0.97 (RF), 0.98 (ID3)"],
        ["Engelen et al. (2021), IEEE S&P Workshops, doi:10.1109/SPW53761.2021.00009", "CIC-IDS2017, original vs corrected", "RF", "Random 75/25", "Accuracy and weighted F1 0.99 on both; Bot F1 0.60 → 0.99 after the label fixes"],
        ["Karatas et al. (2020), IEEE Access 8:32150–32162, doi:10.1109/ACCESS.2020.2973219", "CSE-CIC-IDS2018", "AdaBoost (+SMOTE)", "5-fold CV, not time-ordered", "Accuracy 99.69 %"],
        ["Djenna et al. (2023), Sensors 23(14):6302, doi:10.3390/s23146302", "CTU-13", "CNN-LSTM (+SMOTE)", "Stratified random 80/20", "Accuracy 98.74 %, FPR 0.04 %"],
        ["Cantone et al. (2024), IEEE Access 12:144489–144508, doi:10.1109/ACCESS.2024.3472907", "CIC-IDS2017, CSE-CIC-IDS2018, LycoS-IDS2017, LycoS-Unicas-IDS2018", "LDA, DT, RF, XGBoost", "Within-dataset and cross-dataset", "Mean MCC 94.63 % within a dataset vs 29.35 % across datasets (31.27 % when trained on CIC-IDS2017)"],
        ["This work (DiodeSentinel)", "CIC-IDS2017 (corrected) + CTU-13 + CIC-Bell-DNS-EXF-2021 + DGA list; CSE-CIC-IDS2018 held out", "LightGBM + char-CNN + fusion, passive one-way",
         "Per-class temporal 70/15/15, 60 s embargo; forward-chaining CV; unseen dataset", "Test macro-F1 0.9919 ± 0.0005, FAR 0.16 %; held-out CSE-CIC-IDS2018 macro-F1 0.861 ± 0.006, MCC 0.957 ± 0.002, attack-vs-benign ROC-AUC 0.9995"],
    ]
    t = pd.DataFrame(rows, columns=["Study", "Dataset(s)", "Method", "Evaluation split", "Reported result"])
    to_tex(t, "table07_prior_work", "Reported results of prior work. Setups differ (dataset version, label mapping, class set, split protocol and metric), so the numbers are context, not a head-to-head ranking.", "tab:prior")

if __name__ == "__main__":
    table_significance(); table_prior_work()

def table_sig_heldout():
    s = pd.read_csv(_os.path.join(_os.environ.get("DS_SIG06", "kaggle_outputs/06/sig06"), "heldout_mcnemar.csv")); m = pd.read_csv(_os.path.join(_os.environ.get("DS_SIG06", "kaggle_outputs/06/sig06"), "heldout_metrics.csv"), index_col=0)
    other = {r.comparison: r.comparison.replace("Hybrid vs ", "") for r in s.itertuples()}
    t = pd.DataFrame({"Comparison": s.comparison,
                      "Δ macro-F1 [95 % CI]": [f"{d:+.4f} [{lo:+.4f}, {hi:+.4f}]" for d, lo, hi in zip(s.delta, s.ci95_lo, s.ci95_hi)],
                      "MCC hybrid / other": [f"{m.loc['Hybrid (fusion)', 'mcc_multiclass']:.3f} / {m.loc[other[c], 'mcc_multiclass']:.3f}" for c in s.comparison],
                      "Only hybrid correct": s.only_hybrid_correct.map(lambda v: f"{v:,}"), "Only other correct": s.only_other_correct.map(lambda v: f"{v:,}"),
                      "McNemar χ²": s.mcnemar_chi2.map(lambda v: f"{v:,.0f}"), "p (Holm)": "< 1e-300", "Better": s.better})
    to_tex(t, "table06c_significance_heldout", "Paired tests on all 5,830,619 held-out CSE-CIC-IDS2018 flows (seed 42): McNemar with continuity correction, Holm-adjusted; 95 % CI from 500 paired bootstrap resamples; multi-class MCC.", "tab:mcnemar_heldout")
    print(t.to_string())

if __name__ == "__main__":
    table_sig_heldout()
