"""
dslib.py - shared library for the DiodeSentinel Kaggle study.

Passive, one-way (data-diode) threat detection with a multi-view hybrid model:
  * flow view  -> LightGBM on IPFIX-style flow statistics + event-time window features
  * seq view   -> small Transformer on the first-N packet sizes / inter-arrival times (+ TLS metadata)
  * dns view   -> character CNN on DNS query names (+ lexical statistics)
  * fusion     -> MLP over the branch probability vectors and view-presence masks

Nothing in this file ever opens a socket, probes a host or decrypts payload: every
feature is computed from passively exported records (flows, DNS metadata, TLS
handshake metadata, packet sizes and timing).

Used by 01_preprocess.ipynb, 02_train.ipynb and 03_evaluate.ipynb.
"""
from __future__ import annotations

import glob
import json
import math
import os
import platform
import random
import re
import sys
import time
from collections import Counter
from dataclasses import dataclass, field, asdict

import numpy as np
import pandas as pd

# ----------------------------------------------------------------------------------
# 0. Label set, seeds, environment
# ----------------------------------------------------------------------------------
DSLIB_VERSION = 7   # bumped on every fix; notebooks import the newest copy they can find

CLASSES = ["benign", "ddos", "c2_beacon", "dga_tunnel", "encrypted_malware", "recon", "exfil"]
CLASS_DESC = {
    "benign": "benign traffic",
    "ddos": "(a) volumetric / protocol DDoS",
    "c2_beacon": "(b) botnet C2 beaconing",
    "dga_tunnel": "(c) DGA domains and DNS tunnelling / exfiltration over DNS",
    "encrypted_malware": "(d) malware inside encrypted sessions",
    "recon": "(e) reconnaissance and port scanning",
    "exfil": "(f) data exfiltration (volume asymmetry)",
}
REFLECTION_PORTS = {19, 53, 123, 161, 389, 1900, 3702, 11211}


def set_seed(seed: int = 42):
    random.seed(seed)
    np.random.seed(seed)
    os.environ["PYTHONHASHSEED"] = str(seed)
    try:
        import torch
        torch.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False
    except ImportError:
        pass


def env_info() -> dict:
    """Library versions and hardware, saved next to every result for reproducibility."""
    info = {"python": sys.version.split()[0], "platform": platform.platform()}
    for mod in ["numpy", "pandas", "sklearn", "lightgbm", "xgboost", "torch", "pyarrow"]:
        try:
            info[mod] = __import__(mod).__version__
        except Exception:
            info[mod] = None
    try:
        import torch
        info["cuda"] = torch.cuda.is_available()
        info["gpu"] = torch.cuda.get_device_name(0) if torch.cuda.is_available() else None
    except Exception:
        pass
    return info


def save_json(obj, path):
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    with open(path, "w") as f:
        json.dump(obj, f, indent=2, default=lambda o: o.item() if hasattr(o, "item") else str(o))


def load_json(path):
    with open(path) as f:
        return json.load(f)


def log(msg):
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


# ----------------------------------------------------------------------------------
# 1. Column normalisation and schema aliases
# ----------------------------------------------------------------------------------
def norm_col(c: str) -> str:
    return re.sub(r"[^a-z0-9]+", "_", str(c).strip().lower()).strip("_")


FLOW_ALIASES = {
    "src": ["source_ip", "src_ip", "srcaddr", "src_addr", "saddr"],
    "dst": ["destination_ip", "dst_ip", "dstaddr", "dst_addr", "daddr"],
    "sport": ["source_port", "src_port", "sport"],
    "dport": ["destination_port", "dst_port", "dport"],
    "proto": ["protocol", "proto"],
    "ts_raw": ["timestamp", "starttime", "stime"],
    "duration_raw": ["flow_duration", "dur"],
    "pkts_out": ["total_fwd_packets", "total_fwd_packet", "tot_fwd_pkts", "fwd_packets_count"],
    "pkts_in": ["total_backward_packets", "total_bwd_packets", "total_bwd_packet", "tot_bwd_pkts"],
    "pkts_total": ["totpkts"],
    "bytes_out": ["total_length_of_fwd_packets", "total_length_of_fwd_packet", "totlen_fwd_pkts",
                  "fwd_packets_length_total", "srcbytes"],
    "bytes_in": ["total_length_of_bwd_packets", "total_length_of_bwd_packet", "totlen_bwd_pkts",
                 "bwd_packets_length_total"],
    "bytes_total": ["totbytes"],
    "syn_cnt": ["syn_flag_count", "syn_flag_cnt"],
    "ack_cnt": ["ack_flag_count", "ack_flag_cnt"],
    "fin_cnt": ["fin_flag_count", "fin_flag_cnt"],
    "rst_cnt": ["rst_flag_count", "rst_flag_cnt"],
    "state": ["state"],
    "label_raw": ["label"],
}

# Optional CICFlowMeter statistics (only CIC-IDS2017 / CIC-IDS2018 have them). Used only when
# FLOW_FEATURE_SET == "extended". CTU-13 rows get NaN.
CIC_EXTENDED_ALIASES = {
    "x_fwd_len_mean": ["fwd_packet_length_mean", "fwd_pkt_len_mean"],
    "x_fwd_len_std": ["fwd_packet_length_std", "fwd_pkt_len_std"],
    "x_fwd_len_max": ["fwd_packet_length_max", "fwd_pkt_len_max"],
    "x_bwd_len_mean": ["bwd_packet_length_mean", "bwd_pkt_len_mean"],
    "x_bwd_len_std": ["bwd_packet_length_std", "bwd_pkt_len_std"],
    "x_bwd_len_max": ["bwd_packet_length_max", "bwd_pkt_len_max"],
    "x_flow_iat_mean": ["flow_iat_mean"],
    "x_flow_iat_std": ["flow_iat_std"],
    "x_flow_iat_max": ["flow_iat_max"],
    "x_fwd_iat_mean": ["fwd_iat_mean"],
    "x_bwd_iat_mean": ["bwd_iat_mean"],
    "x_init_win_fwd": ["init_win_bytes_forward", "init_fwd_win_byts", "fwd_init_win_bytes"],
    "x_init_win_bwd": ["init_win_bytes_backward", "init_bwd_win_byts", "bwd_init_win_bytes"],
    "x_psh_cnt": ["psh_flag_count", "psh_flag_cnt"],
    "x_urg_cnt": ["urg_flag_count", "urg_flag_cnt"],
    "x_down_up": ["down_up_ratio"],
    "x_active_mean": ["active_mean"],
    "x_idle_mean": ["idle_mean"],
}


# Features that describe the capture hosts/OS (TCP initial window) rather than the attack: they let a model
# recognise CIC-IDS2017's testbed machines and do not transfer to another network. Dropped by default.
HOST_FINGERPRINT_FEATS = ["x_init_win_fwd", "x_init_win_bwd"]


def apply_aliases(df: pd.DataFrame, aliases: dict) -> pd.DataFrame:
    cols = set(df.columns)
    out = {}
    for tgt, cands in aliases.items():
        for c in cands:
            if c in cols:
                out[tgt] = df[c]
                break
    return pd.DataFrame(out, index=df.index)


def _to_num(s):
    return pd.to_numeric(s, errors="coerce")


def _port(s):
    """Ports: CTU-13 sometimes writes hex ('0x0303')."""
    if s.dtype == object:
        def conv(v):
            try:
                return int(str(v), 0)
            except Exception:
                return np.nan
        return s.map(conv).astype("float64")
    return _to_num(s)


def _proto(s):
    if s.dtype == object:
        s2 = s.astype(str).str.strip().str.lower()
        num = pd.to_numeric(s2, errors="coerce")
        s2 = s2.where(num.isna(), num.map({6.0: "tcp", 17.0: "udp", 1.0: "icmp"}).fillna("other"))
        return s2.where(s2.isin(["tcp", "udp", "icmp"]), "other")
    return _to_num(s).map({6: "tcp", 17: "udp", 1: "icmp"}).fillna("other")


def parse_ts(s: pd.Series, dataset: str) -> pd.Series:
    """Event-time in float seconds. Fixes the CIC-IDS2017 12-hour clock without AM/PM."""
    s = s.astype(str).str.strip()
    t = None
    # fast path: one explicit format that parses (almost) every row; "mixed" is ~50x slower on 6 M rows
    smp = s.iloc[:: max(1, len(s) // 2000)]
    for fmt in ["%Y-%m-%d %H:%M:%S.%f", "%Y-%m-%d %H:%M:%S", "%d/%m/%Y %H:%M:%S", "%d/%m/%Y %I:%M:%S %p",
                "%d/%m/%Y %H:%M", "%Y/%m/%d %H:%M:%S.%f"]:
        if pd.to_datetime(smp, format=fmt, errors="coerce").notna().mean() > 0.99:
            t = pd.to_datetime(s, format=fmt, errors="coerce")
            if t.notna().mean() > 0.99:
                break
            t = None
    if t is not None:
        if dataset == "cic2017" and t.notna().any() and t.dt.hour.max() <= 12:
            t = t + pd.to_timedelta((t.dt.hour < 8).astype(int) * 12, unit="h")
        return (t - pd.Timestamp("1970-01-01")) / pd.Timedelta(seconds=1)
    iso = s.str.match(r"^\d{4}-")   # 2017-07-03 ... must not be read day-first
    t = pd.Series(pd.NaT, index=s.index, dtype="datetime64[ns]")
    if iso.any():
        t[iso] = pd.to_datetime(s[iso], format="mixed", dayfirst=False, errors="coerce")
    if (~iso).any():
        t[~iso] = pd.to_datetime(s[~iso], format="mixed", dayfirst=True, errors="coerce")
    if dataset == "cic2017" and t.notna().any() and t.dt.hour.max() <= 12:
        # The original CIC-IDS2017 CSVs record 13:00-17:00 as 1:00-5:00 (capture ran ~08:00-17:00).
        t = t + pd.to_timedelta((t.dt.hour < 8).astype(int) * 12, unit="h")
    return (t - pd.Timestamp("1970-01-01")) / pd.Timedelta(seconds=1)


# ----------------------------------------------------------------------------------
# 2. Label mapping -> the six threat classes + benign
# ----------------------------------------------------------------------------------
@dataclass
class LabelPolicy:
    keep_attempted_as_benign: bool = False   # Engelen et al. "- Attempted" flows: drop by default
    infiltration_as_exfil: bool = False      # CIC "Infiltration" is mixed (download + internal scan)
    ctu_ddos_scenarios: tuple = (4, 10, 11)  # Rbot scenarios that ran UDP/ICMP DDoS
    ctu_keep_to_botnet: bool = False


def map_cic_label(raw: str, pol: LabelPolicy):
    s = str(raw).strip().lower()
    if "attempted" in s:
        return "benign" if pol.keep_attempted_as_benign else None
    if s == "benign":
        return "benign"
    if s.startswith("ddos") or s.startswith("dos"):
        return "ddos"
    if "portscan" in s or "port scan" in s:
        return "recon"
    if s == "bot" or s.startswith("bot ") or s.startswith("botnet"):
        return "c2_beacon"
    if s.startswith("infilt"):
        return "exfil" if pol.infiltration_as_exfil else None
    return None  # web attacks, brute force, heartbleed: out of scope for this problem statement


def map_ctu_label(raw: str, proto: str, scenario, pol: LabelPolicy):
    s = str(raw).strip().lower()
    if "background" in s:
        return None
    if s in ("1", "1.0", "malicious", "botnet", "c&c", "cc", "attack") or "c&c" in s:
        s = "botnet"
    if s in ("0", "0.0", "benign", "legitimate", "normal"):
        return "benign"
    if "botnet" in s:
        if "to-botnet" in s and not pol.ctu_keep_to_botnet:
            return None
        if scenario in pol.ctu_ddos_scenarios and proto in ("udp", "icmp"):
            return "ddos"
        return "c2_beacon"
    if "normal" in s:
        return "benign"
    return None


# ----------------------------------------------------------------------------------
# 3. Loaders  (each returns a DataFrame in the unified schema)
# ----------------------------------------------------------------------------------
UNIFIED_RAW = ["dataset", "source_file", "row_in_file", "ts", "src", "dst", "sport", "dport", "proto",
               "duration", "pkts_out", "pkts_in", "pkts_total", "bytes_out", "bytes_in", "bytes_total",
               "syn_only", "label_raw", "label"]


def read_table(f, nrows=None):
    """CSV or Parquet (some Kaggle uploads, e.g. dhoogla's, ship Parquet)."""
    if f.lower().endswith(".parquet"):
        df = pd.read_parquet(f)
        return df.head(nrows) if nrows else df
    return pd.read_csv(f, low_memory=False, nrows=nrows, encoding_errors="replace")


def row_hash(df: pd.DataFrame) -> np.ndarray:
    """Hash of the full original row, used for exact-duplicate removal when there are no identifiers."""
    return pd.util.hash_pandas_object(df.astype(str), index=False).values


def list_files(root, patterns):
    files = []
    for p in patterns:
        files += glob.glob(os.path.join(root, "**", p), recursive=True)
    return sorted(set(files))


def _wanted_cols(extended=True):
    w = {"label", "attempted_category"}
    for cands in FLOW_ALIASES.values():
        w.update(cands)
    if extended:
        for cands in CIC_EXTENDED_ALIASES.values():
            w.update(cands)
    return w


def _iter_chunks(f, max_rows, chunksize=1_000_000, wanted=None):
    """Yield (offset, DataFrame) chunks so multi-GB CSVs never sit in RAM all at once.
    `wanted`: set of normalised column names to read (others are skipped while parsing)."""
    if f.lower().endswith(".parquet"):
        df = read_table(f, max_rows)
        if wanted:
            df = df[[c for c in df.columns if norm_col(c) in wanted]]
        yield 0, df
        return
    off = 0
    uc = (lambda c: norm_col(c) in wanted) if wanted else None
    for ch in pd.read_csv(f, low_memory=False, nrows=max_rows, chunksize=chunksize, encoding_errors="replace",
                          usecols=uc):
        yield off, ch
        off += len(ch)


def load_cic(root: str, dataset: str, pol: LabelPolicy, extended: bool = False,
             max_rows_per_file: int | None = None, benign_keep_frac: float = 1.0, seed: int = 42,
             file_filter: list | None = None, max_rows_total: int | None = None, block_s: float = 300.0,
             attack_share: float = 0.7) -> pd.DataFrame:
    """CIC-IDS2017 / CSE-CIC-IDS2018: original CSVs, DistriNet improved CSVs, or Parquet uploads.
    Read in 1 M-row chunks, only the needed columns, numbers as float32.

    max_rows_total (e.g. for the 63 M-row CSE-CIC-IDS2018): keep whole `block_s`-second time blocks
    instead of single rows. A first cheap pass reads only Timestamp + Label and counts rows per block;
    blocks are then drawn at random (seeded) so that about `attack_share` of the budget goes to blocks
    containing attacks and the rest to benign-only blocks. Every kept block holds ALL its traffic, so
    the 10 s window features (rates, source entropy, fan-out) inside it are exact. Files without
    timestamps fall back to blocks of consecutive rows."""
    files = list_files(root, ["*.csv", "*.CSV", "*.parquet"])
    if not files:
        raise FileNotFoundError(f"No CSV or Parquet under {root} for {dataset}")
    if file_filter:
        squash = lambda x: re.sub(r"[^a-z0-9]", "", x.lower())
        files = [f for f in files if any(squash(k) in squash(os.path.basename(f)) for k in file_filter)]
        log(f"  {dataset}: file filter {file_filter} -> {len(files)} files")
    frames = []
    rng = np.random.default_rng(seed)
    wanted = _wanted_cols(extended)
    per_file = int(max_rows_total / max(len(files), 1)) if max_rows_total else None
    for f in files:
        n_file, missing, parts = 0, None, []
        keep_blocks = _choose_blocks(f, dataset, pol, per_file, block_s, attack_share, rng, max_rows_per_file) if per_file else None
        for off, df in _iter_chunks(f, max_rows_per_file, wanted=wanted):
            out, missing = _cic_chunk(df, f, root, dataset, pol, extended, off)
            if out is None:
                break
            n_file += len(out)
            if keep_blocks is not None:
                out = out[_block_id(out, block_s).isin(keep_blocks).values]
            if benign_keep_frac < 1.0:
                keep = (out["label"] != "benign") | (rng.random(len(out)) < benign_keep_frac)
                out = out[keep]
            parts.append(out)
        if not parts:
            log(f"  skip {os.path.basename(f)} (no Label column)")
            continue
        out = pd.concat(parts, ignore_index=True)
        frames.append(out)
        log(f"  {dataset}: {os.path.basename(f)} rows={n_file:,} kept={len(out):,}"
            + (f"  [no {', '.join(missing)}]" if missing else ""))
    return pd.concat(frames, ignore_index=True)


def _block_id(out, block_s, rows_per_block=50_000):
    if out["ts"].notna().mean() > 0.5:
        return np.floor(out["ts"] / block_s).fillna(-1).astype("int64")
    return (out["row_in_file"] // rows_per_block).astype("int64") - 10**12   # no timestamps: row blocks


def _choose_blocks(f, dataset, pol, budget, block_s, attack_share, rng, max_rows):
    """Pass 1: Timestamp + Label only -> rows and attack rows per block -> sampled set of block ids."""
    cnt = []
    for off, df in _iter_chunks(f, max_rows, wanted={"timestamp", "label"}):
        df.columns = [norm_col(c) for c in df.columns]
        if "label" not in df.columns:
            return None
        df = df[df["label"].astype(str).str.lower() != "label"]
        o = pd.DataFrame({"ts": parse_ts(df["timestamp"], dataset) if "timestamp" in df else np.nan,
                          "row_in_file": off + np.arange(len(df))}, index=df.index)
        lab = df["label"].astype(str).str.strip().str.lower()
        cnt.append(pd.DataFrame({"b": _block_id(o, block_s).values, "att": (lab != "benign").values}))
    c = pd.concat(cnt).groupby("b")["att"].agg(["size", "sum"])
    if c["size"].sum() <= budget:
        return set(c.index)
    A, B = c[c["sum"] > 0], c[c["sum"] == 0]
    pa = min(1.0, attack_share * budget / max(A["size"].sum(), 1))
    pb = min(1.0, max(budget - pa * A["size"].sum(), 0) / max(B["size"].sum(), 1))
    keep = set(A.index[rng.random(len(A)) < pa]) | set(B.index[rng.random(len(B)) < pb])
    kc = c.loc[sorted(keep)]
    log(f"  {os.path.basename(f)}: {len(keep)}/{len(c)} time blocks kept "
        f"(attack blocks p={pa:.2f}, benign blocks p={pb:.2f}) -> ~{int(kc['size'].sum()):,} rows")
    return keep


def _cic_chunk(df, f, root, dataset, pol, extended, offset):
    df.columns = [norm_col(c) for c in df.columns]
    if "label" not in df.columns:
        return None, None
    rif = offset + np.arange(len(df))
    hdr = df["label"].astype(str).str.lower() != "label"   # repeated header rows in CIC-IDS2018
    df, rif = df[hdr.values], rif[hdr.values]
    u = apply_aliases(df, FLOW_ALIASES)
    if extended:
        u = pd.concat([u, apply_aliases(df, CIC_EXTENDED_ALIASES).apply(_to_num)], axis=1)
    out = pd.DataFrame(index=u.index)
    out["dataset"] = dataset
    out["source_file"] = os.path.relpath(f, root)
    out["row_in_file"] = rif
    out["row_hash"] = pd.util.hash_pandas_object(df.drop(columns=[c for c in ["flow_id", "id"] if c in df.columns]),
                                                 index=False).values
    out["ts"] = parse_ts(u["ts_raw"], dataset) if "ts_raw" in u else np.nan
    for c in ["src", "dst"]:
        out[c] = u[c].astype(str).str.strip() if c in u else np.nan
    out["sport"] = _port(u["sport"]) if "sport" in u else np.nan
    out["dport"] = _port(u["dport"]) if "dport" in u else np.nan
    out["proto"] = _proto(u["proto"]) if "proto" in u else "other"
    out["duration"] = _to_num(u["duration_raw"]) / 1e6 if "duration_raw" in u else np.nan  # us -> s
    for c in ["pkts_out", "pkts_in", "bytes_out", "bytes_in"]:
        out[c] = _to_num(u[c]) if c in u else np.nan
    out["pkts_total"] = out["pkts_out"] + out["pkts_in"]
    out["bytes_total"] = out["bytes_out"] + out["bytes_in"]
    if "syn_cnt" in u and "ack_cnt" in u:
        out["syn_only"] = ((_to_num(u["syn_cnt"]) > 0) & (_to_num(u["ack_cnt"]) == 0)).astype("float32")
    else:
        out["syn_only"] = np.nan
    if extended:
        for c in CIC_EXTENDED_ALIASES:
            out[c] = u[c] if c in u else np.nan
    out["label_raw"] = u["label_raw"].astype(str).str.strip()
    if "attempted_category" in df.columns:   # DistriNet improved CSVs flag attempted attacks in a separate column
        att = np.asarray(pd.to_numeric(df["attempted_category"], errors="coerce").fillna(-1) != -1) & \
            ~np.asarray(out["label_raw"].str.lower().str.contains("attempted"))
        out.loc[att, "label_raw"] = out.loc[att, "label_raw"] + " - Attempted"
    lab_map = {r: map_cic_label(r, pol) for r in out["label_raw"].unique()}
    out["label"] = out["label_raw"].map(lab_map)
    for c in out.columns:   # halve RAM: float32 for every numeric column except event time
        if c not in ("ts", "row_in_file", "row_hash") and out[c].dtype == "float64":
            out[c] = out[c].astype("float32")
    missing = [k for k, ok in [("timestamp", "ts_raw" in u), ("IPs", "src" in u and "dst" in u),
                               ("dst port", "dport" in u)] if not ok]
    return out, missing


# Stratosphere file names use capture dates (and MEGA folders the "CTU-13.Dataset-42".."-54" ids)
CTU_CAPTURE_TO_SCENARIO = {"20110810": 1, "20110811": 2, "20110812": 3, "20110815": 4, "20110815-2": 5,
                           "20110816": 6, "20110816-2": 7, "20110816-3": 8, "20110817": 9, "20110818": 10,
                           "20110818-2": 11, "20110819": 12, "20110815-3": 13}


def _ctu_scenario(path: str):
    m = re.search(r"capture(2011\d{4}(?:-\d)?)", os.path.basename(path))
    if m and m.group(1) in CTU_CAPTURE_TO_SCENARIO:
        return CTU_CAPTURE_TO_SCENARIO[m.group(1)]
    m = re.search(r"dataset-(4[2-9]|5[0-4])\b", path.lower())
    if m:
        return int(m.group(1)) - 41
    m = re.match(r"^(?:capture)?([0-9]{1,2})(?:[-_.]|$)", os.path.basename(path))   # e.g. 10-Rbot-20110818.binetflow.parquet
    if m and 1 <= int(m.group(1)) <= 13:
        return int(m.group(1))
    for part in reversed(os.path.normpath(path).split(os.sep)):
        if part.isdigit() and 1 <= int(part) <= 13:
            return int(part)
    m = re.search(r"scenario[^0-9]*([0-9]{1,2})", path.lower())   # not "ctu13" in a dataset name
    return int(m.group(1)) if m else None


def load_ctu13(root: str, pol: LabelPolicy, max_rows_per_file: int | None = None) -> pd.DataFrame:
    """CTU-13 bidirectional Argus flows (*.binetflow, comma-separated)."""
    files = list_files(root, ["*.binetflow", "*.binetflow.csv", "*binetflow*.csv", "*.binetflow.xz",
                              "*.binetflow.gz", "*.binetflow.bz2", "*.binetflow.zip", "*.parquet"])
    if not files:
        raise FileNotFoundError(f"No .binetflow (CSV or Parquet) under {root}")
    seen, uniq = set(), []
    for f in sorted(files, key=lambda x: (not x.endswith((".xz", ".gz", ".bz2", ".zip")), x)):
        key = re.sub(r"\.(binetflow.*|parquet)$", "", os.path.basename(f))
        if key in seen:
            log(f"  ctu13: skip {os.path.basename(f)} (same capture already loaded)")
            continue
        seen.add(key)
        uniq.append(f)
    files = sorted(uniq)
    frames = []
    for f in files:
        df = read_table(f, max_rows_per_file)
        df.columns = [norm_col(c) for c in df.columns]
        ren = {"tot_pkts": "totpkts", "tot_bytes": "totbytes", "src_bytes": "srcbytes", "start_time": "starttime",
               "src_addr": "srcaddr", "dst_addr": "dstaddr"}
        df = df.rename(columns={k: v for k, v in ren.items() if k in df.columns})
        sc = _ctu_scenario(f)
        nan = pd.Series(np.nan, index=df.index)
        out = pd.DataFrame(index=df.index)
        out["dataset"] = "ctu13"
        out["source_file"] = os.path.relpath(f, root)
        out["row_in_file"] = np.arange(len(df))
        out["row_hash"] = row_hash(df)
        if "starttime" in df:
            t = pd.to_datetime(df["starttime"].astype(str), format="mixed", errors="coerce")
            out["ts"] = (t - pd.Timestamp("1970-01-01")) / pd.Timedelta(seconds=1)
        else:
            out["ts"] = np.nan
        out["src"] = df["srcaddr"].astype(str) if "srcaddr" in df else nan
        out["dst"] = df["dstaddr"].astype(str) if "dstaddr" in df else nan
        out["sport"] = _port(df["sport"]) if "sport" in df else nan
        out["dport"] = _port(df["dport"]) if "dport" in df else nan
        out["proto"] = _proto(df["proto"])
        out["duration"] = _to_num(df["dur"])
        out["pkts_total"] = _to_num(df["totpkts"])
        out["bytes_total"] = _to_num(df["totbytes"])
        out["bytes_out"] = _to_num(df["srcbytes"])
        out["bytes_in"] = out["bytes_total"] - out["bytes_out"]
        out["pkts_out"] = np.nan   # Argus binetflow exports only the total packet count
        out["pkts_in"] = np.nan
        st = df["state"].astype(str) if "state" in df else pd.Series("", index=df.index)
        src_part = st.str.split("_").str[0].fillna("")
        dst_part = st.str.split("_").str[1].fillna("")
        syn_only = src_part.str.contains("S") & ~src_part.str.contains("A") & ~dst_part.str.contains("A")
        out["syn_only"] = np.where(out["proto"] == "tcp", syn_only.astype("float32"), np.nan)
        out["label_raw"] = df["label"].astype(str)
        out["label"] = [map_ctu_label(l, p, sc, pol) for l, p in zip(out["label_raw"], out["proto"])]
        n_all = len(out)
        out = out[out["label"].notna()]   # background flows (~90 % of CTU-13) carry no label: drop now to save RAM
        frames.append(out)
        log(f"  ctu13: scenario {sc} {os.path.basename(f)} rows={n_all:,} labelled={len(out):,}"
            + ("" if "starttime" in df and "srcaddr" in df else "  [no timestamp/IPs]"))
    return pd.concat(frames, ignore_index=True)


# DNS lexical feature vector (computed from a raw name, or mapped from CIC-Bell-DNS-EXF stateless columns)
LEX_FEATS = ["qlen", "n_labels", "max_label_len", "sub_len", "entropy", "digit_ratio", "upper_ratio",
             "special_ratio", "vowel_ratio", "uniq_ratio", "cons_run_ratio"]
NAME_COLS = ["qname", "query", "domain", "fqdn", "host", "dns_query", "name"]


def shannon(s: str) -> float:
    if not s:
        return 0.0
    c = Counter(s)
    n = len(s)
    return -sum(v / n * math.log2(v / n) for v in c.values())


def lexical_from_name(name: str) -> list:
    n = str(name).strip().rstrip(".")
    if not n:
        return [np.nan] * len(LEX_FEATS)
    labels = n.split(".")
    sub = ".".join(labels[:-2]) if len(labels) > 2 else ""
    core = n.replace(".", "")
    L = max(len(core), 1)
    runs = re.findall(r"[bcdfghjklmnpqrstvwxyz]+", core.lower())
    return [len(n), len(labels), max(len(x) for x in labels), len(sub), shannon(core.lower()),
            sum(ch.isdigit() for ch in core) / L, sum(ch.isupper() for ch in core) / L,
            sum(not ch.isalnum() for ch in core) / L, sum(ch in "aeiou" for ch in core.lower()) / L,
            len(set(core.lower())) / L, (max((len(r) for r in runs), default=0)) / L]


def load_dns_exf(root: str, max_rows_per_file: int | None = None, seed: int = 42) -> pd.DataFrame:
    """CIC-Bell-DNS-EXF-2021 stateless-feature CSVs. Class comes from the folder/file name
    (benign vs light/heavy exfiltration). The public CSVs carry lexical statistics of each query,
    not always the full query name; if a name column is present it is used by the char-CNN."""
    files = list_files(root, ["*.csv", "*.parquet"])
    frames = []
    for f in files:
        df = read_table(f, max_rows_per_file)
        df.columns = [norm_col(c) for c in df.columns]
        if "fqdn_count" not in df.columns and not any(c in df.columns for c in NAME_COLS):
            log(f"  skip {os.path.relpath(f, root)} (not a stateless DNS feature file)")
            continue
        rel = os.path.relpath(f, root).lower()
        # deepest path part decides (real layout: Attack_heavy_Benign/Attacks/... and Attack_heavy_Benign/Benign/...)
        lab = None
        for part in reversed(re.split(r"[\\/]", rel)):
            part = part.replace("stateless", "")
            is_att = any(k in part for k in ["attack", "heavy", "light", "exf", "malicious", "tunnel"])
            is_ben = "benign" in part
            if is_att and not is_ben:
                lab = "dga_tunnel"
                break
            if is_ben and not is_att:
                lab = "benign"
                break
        if lab is None:
            log(f"  skip {rel} (class not recognisable from path)")
            continue
        out = pd.DataFrame(index=df.index)
        out["dataset"] = "dnsexf"
        out["source_file"] = os.path.relpath(f, root)
        out["row_in_file"] = np.arange(len(df))
        if "timestamp" in df.columns:
            t = pd.to_datetime(df["timestamp"].astype(str), format="mixed", errors="coerce")
            out["ts"] = (t - pd.Timestamp("1970-01-01")) / pd.Timedelta(seconds=1)
        else:
            out["ts"] = np.arange(len(df), dtype="float64")  # file order as event order
        name_col = next((c for c in NAME_COLS if c in df.columns and df[c].dtype == object), None)
        out["qname"] = df[name_col].astype(str) if name_col else ""
        if name_col:
            lex = np.array([lexical_from_name(n) for n in out["qname"]], dtype="float32")
            for i, c in enumerate(LEX_FEATS):
                out[c] = lex[:, i]
        else:
            fq = _to_num(df.get("fqdn_count", pd.Series(np.nan, index=df.index))).replace(0, np.nan)
            out["qlen"] = fq
            out["n_labels"] = _to_num(df.get("labels", np.nan))
            out["max_label_len"] = _to_num(df.get("labels_max", np.nan))
            out["sub_len"] = _to_num(df.get("subdomain_length", np.nan))
            out["entropy"] = _to_num(df.get("entropy", np.nan))
            out["digit_ratio"] = _to_num(df.get("numeric", np.nan)) / fq
            out["upper_ratio"] = _to_num(df.get("upper", np.nan)) / fq
            out["special_ratio"] = _to_num(df.get("special", np.nan)) / fq
            for c in ["vowel_ratio", "uniq_ratio", "cons_run_ratio"]:
                out[c] = np.nan
        out["label_raw"] = lab
        out["label"] = lab
        frames.append(out)
        log(f"  dnsexf: {os.path.relpath(f, root)} rows={len(out):,} label={lab} name_col={name_col}")
    if not frames:
        raise FileNotFoundError(f"No usable DNS CSV under {root}")
    return pd.concat(frames, ignore_index=True)


def load_dga_list(path_or_dir: str, max_rows: int | None = 400_000, seed: int = 42) -> pd.DataFrame:
    """Optional labelled domain list (e.g. a Kaggle DGA dataset with columns domain + class/label).
    Gives the char-CNN real query names. There is no time order, so it is split by stratified
    random sampling (marked split_mode='random' in the output)."""
    files = [path_or_dir] if os.path.isfile(path_or_dir) else list_files(path_or_dir, ["*.csv", "*.parquet"])
    frames = []
    for f in files:
        df = read_table(f)
        df.columns = [norm_col(c) for c in df.columns]
        dcol = next((c for c in ["host", "qname", "query", "fqdn", "domain", "name"] if c in df.columns), None)
        lcol = next((c for c in ["class", "label", "isdga", "is_dga", "type"] if c in df.columns), None)
        if not dcol or not lcol:
            continue
        benign_vals = {"legit", "benign", "0", "alexa", "normal", "0.0", "false", "cisco", "tranco"}
        lab = df[lcol].astype(str).str.strip().str.lower().map(lambda v: "benign" if v in benign_vals else "dga_tunnel")
        frames.append(pd.DataFrame({"qname": df[dcol].astype(str), "label": lab, "source_file": os.path.basename(f)}))
    if not frames:
        raise FileNotFoundError(f"No domain/label CSV at {path_or_dir}")
    out = pd.concat(frames, ignore_index=True).drop_duplicates("qname")
    if max_rows and len(out) > max_rows:
        out = out.groupby("label", group_keys=False).apply(
            lambda g: g.sample(min(len(g), max_rows // 2), random_state=seed))
    out = out.reset_index(drop=True)
    out["dataset"] = "dga_list"
    out["row_in_file"] = np.arange(len(out))
    out["ts"] = np.nan
    out["label_raw"] = out["label"]
    lex = np.array([lexical_from_name(n) for n in out["qname"]], dtype="float32")
    for i, c in enumerate(LEX_FEATS):
        out[c] = lex[:, i]
    return out


SEQ_LEN = 20


def load_splt(path_or_dir: str) -> pd.DataFrame:
    """Packet-sequence view produced by 00_pcap_to_splt.ipynb (NFStream SPLT, first 20 packets)."""
    files = [path_or_dir] if os.path.isfile(path_or_dir) else list_files(path_or_dir, ["*.parquet"])
    if not files:
        raise FileNotFoundError(f"No SPLT parquet at {path_or_dir}")
    df = pd.concat([pd.read_parquet(f) for f in files], ignore_index=True)
    need = {"ts", "src", "dst", "sport", "dport", "proto", "seq_ps", "seq_iat"}
    missing = need - set(df.columns)
    if missing:
        raise ValueError(f"SPLT file missing columns {missing}")
    for c in ["sni", "ja3", "ja3s", "qname"]:
        if c not in df.columns:
            df[c] = ""
    return df


def attach_splt(flows: pd.DataFrame, splt: pd.DataFrame, tolerance_s: float = 120.0) -> pd.DataFrame:
    """Join packet sequences onto labelled CSV flows by 5-tuple and nearest start time.
    Labels stay those of the (corrected) CSV; the PCAP-derived file only adds the seq/TLS/DNS views."""
    f = flows.reset_index().rename(columns={"index": "_rid"})
    s = splt.copy()
    for d in (f, s):
        d["_key"] = (d["src"].astype(str) + "|" + d["dst"].astype(str) + "|" +
                     d["sport"].fillna(-1).astype(int).astype(str) + "|" +
                     d["dport"].fillna(-1).astype(int).astype(str) + "|" + d["proto"].astype(str))
    f = f[f["ts"].notna()].sort_values("ts")
    s = s[s["ts"].notna()].sort_values("ts")
    s["_sid"] = np.arange(len(s))
    m = pd.merge_asof(f[["_rid", "_key", "ts"]], s[["_key", "ts", "_sid"]], on="ts", by="_key",
                      tolerance=tolerance_s, direction="nearest")
    m = m.dropna(subset=["_sid"]).drop_duplicates("_sid")  # one sequence per flow
    out = flows.copy()
    out["splt_idx"] = -1
    out.loc[m["_rid"].values, "splt_idx"] = m["_sid"].astype(int).values
    log(f"  attached packet sequences to {len(m):,} / {len(flows):,} flows ({len(m)/max(len(flows),1):.1%})")
    return out, s.reset_index(drop=True)


# ----------------------------------------------------------------------------------
# 4. Cleaning
# ----------------------------------------------------------------------------------
NUMERIC_RAW = ["duration", "pkts_out", "pkts_in", "pkts_total", "bytes_out", "bytes_in", "bytes_total"]


def clean_flows(df: pd.DataFrame) -> pd.DataFrame:
    n0 = len(df)
    df = df.replace([np.inf, -np.inf], np.nan)
    df = df[df["label"].notna()]
    n1 = len(df)
    # negative durations/counts are known CICFlowMeter artefacts
    for c in NUMERIC_RAW:
        if c in df:
            df.loc[df[c] < 0, c] = np.nan
    df = df[df[["bytes_total", "pkts_total"]].notna().any(axis=1)]
    if "row_hash" in df:
        # exact duplicates of the whole original record (works with or without identifiers; without
        # identifiers, deduplicating on a few counters would wrongly merge distinct identical-looking flows)
        df = df.drop_duplicates(subset=["dataset", "source_file", "row_hash", "label"])
    else:
        key = [c for c in ["dataset", "ts", "src", "dst", "sport", "dport", "proto", "duration",
                           "pkts_total", "bytes_total", "label"] if c in df]
        df = df.drop_duplicates(subset=key)
    log(f"  clean: {n0:,} -> {n1:,} (labelled, in scope) -> {len(df):,} (finite, deduplicated)")
    return df.reset_index(drop=True)


# ----------------------------------------------------------------------------------
# 5. Time-based split (leakage-safe)
# ----------------------------------------------------------------------------------
def temporal_split(df: pd.DataFrame, fracs=(0.70, 0.15, 0.15), mode="temporal_per_class",
                   embargo_s: float = 60.0, seed: int = 42, random_datasets=("dga_list",),
                   embargo_row_frac: float = 0.005) -> pd.DataFrame:
    """Assign split in {train, valid, test} by event time.

    mode='temporal_per_file' : chronological 70/15/15 inside each source file.
    mode='temporal_per_class': chronological 70/15/15 inside each (source file, class). CIC-IDS2017
        puts each attack in one burst per day, so a per-file cut can leave a class out of test
        entirely; the per-class cut keeps every class in every split while each class's test
        flows still come strictly after its training flows.
    Rows within `embargo_s` after a boundary are dropped to stop near-duplicate flows of one burst
    straddling train and test.
    Sources without timestamps (e.g. Parquet uploads that dropped them) fall back to the ORDER OF ROWS
    in the file, which for CICFlowMeter/Argus exports follows flow completion time; a gap of
    `embargo_row_frac` of the group is dropped after each cut instead of the time embargo. Each row
    gets `split_basis` = time | row_order | random so the limitation is visible in every result.
    Domain lists (`random_datasets`) have no order at all and get a stratified random split.
    Also adds `trank` (position in [0,1) inside its group) for time-series CV.
    """
    df = df.copy()
    df["split"] = None
    df["trank"] = np.nan
    df["split_basis"] = "time"
    rng = np.random.default_rng(seed)
    keys = ["dataset", "source_file"] + (["label"] if mode == "temporal_per_class" else [])
    a, b = fracs[0], fracs[0] + fracs[1]
    drop = np.zeros(len(df), dtype=bool)
    for _, idx in df.groupby(keys, sort=False).groups.items():
        g = df.loc[idx]
        if g["dataset"].iat[0] in random_datasets:
            r = rng.permutation(len(g)) / len(g)
            order = g.index
            df.loc[order, "split_basis"] = "random"
        elif g["ts"].isna().all():
            order = g.sort_values("row_in_file").index
            r = np.arange(len(order)) / len(order)
            df.loc[order, "split_basis"] = "row_order"
            gap = int(embargo_row_frac * len(order))
            if gap:
                for cut in (a, b):
                    k = int(cut * len(order))
                    drop[df.index.get_indexer(order[k + 1:k + 1 + gap])] = True
        else:
            order = g.sort_values(["ts", "row_in_file"]).index
            r = np.arange(len(order)) / len(order)
        df.loc[order, "trank"] = r
        sp = np.where(r < a, "train", np.where(r < b, "valid", "test"))
        df.loc[order, "split"] = sp
        if embargo_s and g["ts"].notna().any():
            ts = df.loc[order, "ts"].values
            for cut in (a, b):
                k = int(cut * len(order))
                if 0 < k < len(order):
                    t0 = ts[k]
                    bad = (ts > t0) & (ts <= t0 + embargo_s) & (np.arange(len(order)) > k)
                    drop[df.index.get_indexer(order[bad])] = True
    df = df[~drop].reset_index(drop=True)
    # valid is cut once more, in time: valid_A tunes/early-stops the branches, valid_B trains the fusion
    v = df["split"] == "valid"
    vr = (df.loc[v, "trank"] - a) / (b - a)
    df.loc[v, "split"] = np.where(vr < 0.5, "valid_A", "valid_B")
    log(f"  split ({mode}): " + ", ".join(f"{k}={n:,}" for k, n in df["split"].value_counts().items())
        + f"; embargo dropped {drop.sum():,}; basis: "
        + ", ".join(f"{k}={n:,}" for k, n in df["split_basis"].value_counts().items()))
    return df


def ts_cv_folds(train_df: pd.DataFrame, n_folds: int = 5):
    """Expanding-window time-series CV on the training split: the train rank range [0, 0.70)
    is cut into n_folds+1 blocks; fold k trains on blocks < k and validates on block k."""
    edges = np.linspace(0, train_df["trank"].max() + 1e-9, n_folds + 2)
    r = train_df["trank"].values
    for k in range(1, n_folds + 1):
        tr = np.where(r < edges[k])[0]
        va = np.where((r >= edges[k]) & (r < edges[k + 1]))[0]
        yield k, tr, va


# ----------------------------------------------------------------------------------
# 6. Flow features: per-flow + event-time windows (computed inside each split)
# ----------------------------------------------------------------------------------
WINDOW_FEATS = ["w_dst_flows", "w_dst_uniq_src", "w_dst_src_entropy", "w_dst_src_entropy_norm",
                "w_dst_uniq_src_ratio", "w_dst_syn_frac", "w_src_flows", "w_src_uniq_dst",
                "w_src_uniq_dport", "w_src_log_bytes_out", "w_src_out_in_ratio",
                "b_n_prev", "b_iat_med", "b_iat_cv", "b_bytes_cv"]
CORE_FEATS = ["log_duration", "log_pkts_total", "log_bytes_total", "log_pkts_out", "log_pkts_in",
              "log_bytes_out", "log_bytes_in", "bpp_out", "bpp_in", "bpp_total", "log_out_in_ratio",
              "frac_out", "log_rate_bps", "syn_only", "proto_tcp", "proto_udp", "proto_icmp",
              "dport_wellknown", "dport_registered", "dport_ephemeral", "dport_reflection"]


def _entropy_from_counts(counts: pd.Series, level):
    tot = counts.groupby(level=level).transform("sum")
    p = counts / tot
    h = -(p * np.log2(p)).groupby(level=level).sum()
    return h


def window_features(df: pd.DataFrame, win_s: float = 10.0, beacon_k: int = 8) -> pd.DataFrame:
    """Causal, streaming-compatible features. Tumbling event-time windows of `win_s` seconds
    (emitted when the window closes, so alert latency is bounded by win_s) plus a per-channel
    history of the last `beacon_k` flows for beaconing. IPs are used to group but never become
    model inputs."""
    out = pd.DataFrame(np.nan, index=df.index, columns=WINDOW_FEATS, dtype="float32")
    ok = df["ts"].notna() & df["src"].notna() & df["dst"].notna() & (df["src"].astype(str) != "nan")
    if ok.sum() == 0:
        return out
    d = df.loc[ok, ["ts", "src", "dst", "dport", "proto", "bytes_out", "bytes_in", "bytes_total", "syn_only"]].copy()
    d["bucket"] = np.floor(d["ts"] / win_s).astype("int64")
    # per destination
    g = d.groupby(["bucket", "dst"])
    dst = pd.DataFrame({"w_dst_flows": g.size(), "w_dst_uniq_src": g["src"].nunique(),
                        "w_dst_syn_frac": g["syn_only"].mean()})
    cnt = d.groupby(["bucket", "dst", "src"]).size()
    dst["w_dst_src_entropy"] = _entropy_from_counts(cnt, ["bucket", "dst"])
    dst["w_dst_src_entropy_norm"] = dst["w_dst_src_entropy"] / np.log2(dst["w_dst_uniq_src"].clip(lower=2))
    dst["w_dst_uniq_src_ratio"] = dst["w_dst_uniq_src"] / dst["w_dst_flows"]
    # per source
    g = d.groupby(["bucket", "src"])
    srcf = pd.DataFrame({"w_src_flows": g.size(), "w_src_uniq_dst": g["dst"].nunique(),
                         "w_src_uniq_dport": g["dport"].nunique(),
                         "_bo": g["bytes_out"].sum(min_count=1), "_bi": g["bytes_in"].sum(min_count=1)})
    srcf["w_src_log_bytes_out"] = np.log1p(srcf["_bo"])
    srcf["w_src_out_in_ratio"] = np.log1p(srcf["_bo"]) - np.log1p(srcf["_bi"])
    srcf = srcf.drop(columns=["_bo", "_bi"])
    d = d.join(dst, on=["bucket", "dst"]).join(srcf, on=["bucket", "src"])
    # beaconing: history of the channel (src, dst, dport, proto), past flows only
    d = d.sort_values("ts")
    keys = ["src", "dst", "dport", "proto"]
    d["_dport"] = d["dport"].fillna(-1)
    keys = ["src", "dst", "_dport", "proto"]
    gb = d.groupby(keys, sort=False)
    d["b_n_prev"] = gb.cumcount()
    d["_iat"] = gb["ts"].diff()
    roll = d.groupby(keys, sort=False)["_iat"].rolling(beacon_k, min_periods=2)
    lvl = list(range(len(keys)))
    med = roll.median().reset_index(level=lvl, drop=True)
    mean = roll.mean().reset_index(level=lvl, drop=True)
    std = roll.std().reset_index(level=lvl, drop=True)
    d["b_iat_med"] = med
    d["b_iat_cv"] = std / mean.replace(0, np.nan)
    rb = d.groupby(keys, sort=False)["bytes_total"].rolling(beacon_k, min_periods=3)
    bm = rb.mean().reset_index(level=lvl, drop=True)
    bs = rb.std().reset_index(level=lvl, drop=True)
    d["b_bytes_cv"] = bs / bm.replace(0, np.nan)
    d["b_iat_med"] = np.log1p(d["b_iat_med"])
    d["b_n_prev"] = np.log1p(d["b_n_prev"])
    for c in ["w_dst_flows", "w_dst_uniq_src", "w_src_flows", "w_src_uniq_dst", "w_src_uniq_dport"]:
        d[c] = np.log1p(d[c])
    out.loc[d.index, WINDOW_FEATS] = d[WINDOW_FEATS].astype("float32").values
    return out


def core_features(df: pd.DataFrame) -> pd.DataFrame:
    X = pd.DataFrame(index=df.index)
    l1p = lambda s: np.log1p(s.clip(lower=0))
    X["log_duration"] = l1p(df["duration"])
    for c in ["pkts_total", "bytes_total", "pkts_out", "pkts_in", "bytes_out", "bytes_in"]:
        X["log_" + c] = l1p(df[c])
    X["bpp_out"] = df["bytes_out"] / df["pkts_out"].replace(0, np.nan)
    X["bpp_in"] = df["bytes_in"] / df["pkts_in"].replace(0, np.nan)
    X["bpp_total"] = df["bytes_total"] / df["pkts_total"].replace(0, np.nan)
    X["log_out_in_ratio"] = l1p(df["bytes_out"]) - l1p(df["bytes_in"])
    X["frac_out"] = df["bytes_out"] / df["bytes_total"].replace(0, np.nan)
    X["log_rate_bps"] = l1p(df["bytes_total"] * 8 / df["duration"].clip(lower=1e-3))
    X["syn_only"] = df["syn_only"]
    for p in ["tcp", "udp", "icmp"]:
        X["proto_" + p] = (df["proto"] == p).astype("float32")
    dp = df["dport"]
    X["dport_wellknown"] = (dp < 1024).astype("float32").where(dp.notna())
    X["dport_registered"] = ((dp >= 1024) & (dp < 49152)).astype("float32").where(dp.notna())
    X["dport_ephemeral"] = (dp >= 49152).astype("float32").where(dp.notna())
    X["dport_reflection"] = dp.isin(REFLECTION_PORTS).astype("float32").where(dp.notna())
    return X.astype("float32")


def build_flow_features(df: pd.DataFrame, extended: bool = False, win_s: float = 10.0) -> pd.DataFrame:
    """Features for the flow view, computed separately per (source file, split) so no window or
    channel history ever spans two splits."""
    parts = []
    for _, idx in df.groupby(["source_file", "split"], sort=False).groups.items():
        sub = df.loc[idx]
        parts.append(pd.concat([core_features(sub), window_features(sub, win_s)], axis=1))
    X = pd.concat(parts).loc[df.index]
    if extended:
        ext = [c for c in CIC_EXTENDED_ALIASES if c in df]
        X = pd.concat([X, np.log1p(df[ext].clip(lower=0)).astype("float32")], axis=1)
    return X


# ----------------------------------------------------------------------------------
# 7. One-way loss simulation (training augmentation and evaluation)
# ----------------------------------------------------------------------------------
def thin_packets(df: pd.DataFrame, p: float, rng) -> pd.DataFrame:
    """Packet loss between tap and sensor: each packet survives with prob 1-p; bytes scale
    with the surviving packets. Flows that lose every packet disappear."""
    d = df.copy()
    for a, b in [("pkts_out", "bytes_out"), ("pkts_in", "bytes_in")]:
        n = d[a].fillna(0).clip(lower=0).astype("int64").values
        k = rng.binomial(n, 1 - p)
        frac = np.where(n > 0, k / np.maximum(n, 1), 1.0)
        d[a] = np.where(d[a].notna(), k, np.nan)
        d[b] = d[b] * frac
    # CTU rows only have totals
    only_tot = d["pkts_out"].isna() & d["pkts_total"].notna()
    if only_tot.any():
        n = d.loc[only_tot, "pkts_total"].clip(lower=0).astype("int64").values
        k = rng.binomial(n, 1 - p)
        frac = np.where(n > 0, k / np.maximum(n, 1), 1.0)
        d.loc[only_tot, "pkts_total"] = k
        for c in ["bytes_total", "bytes_out", "bytes_in"]:
            d.loc[only_tot, c] = d.loc[only_tot, c] * frac
    has_dir = d["pkts_out"].notna()
    d.loc[has_dir, "pkts_total"] = d.loc[has_dir, "pkts_out"] + d.loc[has_dir, "pkts_in"].fillna(0)
    d.loc[has_dir, "bytes_total"] = d.loc[has_dir, "bytes_out"] + d.loc[has_dir, "bytes_in"].fillna(0)
    return d[d["pkts_total"].fillna(1) > 0]


def drop_records(df: pd.DataFrame, p: float, rng) -> pd.DataFrame:
    """Record loss on the diode link: each exported record is lost with prob p."""
    return df[rng.random(len(df)) >= p]


def lossy_flow_features(df: pd.DataFrame, p: float, rng, mode="both", extended=False, win_s=10.0):
    """Recompute flow features after simulated loss. Returns (X, surviving_index)."""
    d = df
    if mode in ("records", "both"):
        d = drop_records(d, p, rng)
    if mode in ("packets", "both"):
        d = thin_packets(d, p, rng)
    return build_flow_features(d, extended, win_s), d.index


def drop_seq_packets(ps: np.ndarray, iat: np.ndarray, length: np.ndarray, p_lo: float, p_hi: float, rng,
                     fixed_p: float | None = None, p_vec: np.ndarray | None = None):
    """Packet-drop on sequences: each packet is dropped with prob p (p ~ U[p_lo, p_hi] per sample);
    surviving packets are compacted and the gap of a dropped packet is added to the next survivor."""
    N, T = ps.shape
    ps2 = np.zeros_like(ps)
    iat2 = np.zeros_like(iat)
    len2 = np.zeros_like(length)
    if p_vec is not None:
        p = p_vec
    else:
        p = np.full(N, fixed_p) if fixed_p is not None else rng.uniform(p_lo, p_hi, N)
    for i in range(N):
        L = int(length[i])
        if L == 0:
            continue
        keep = rng.random(L) >= p[i]
        if not keep.any():
            keep[0] = True  # the record exists, so at least its first packet was seen
        cum = np.cumsum(iat[i, :L])
        kept = np.where(keep)[0]
        t = cum[kept]
        g = np.diff(np.concatenate([[cum[0] - iat[i, 0]], t]))
        m = len(kept)
        ps2[i, :m] = ps[i, kept]
        iat2[i, :m] = g
        len2[i] = m
    return ps2, iat2, len2


# ----------------------------------------------------------------------------------
# 8. Sequence (packet + TLS metadata) and DNS views
# ----------------------------------------------------------------------------------
TLS_FEATS = ["sni_present", "sni_len", "sni_entropy", "sni_digit_ratio", "ja3_logfreq", "ja3_rare", "ja3s_logfreq"]
SNI_FEATS = ["sni_present", "sni_len", "sni_entropy", "sni_digit_ratio"]


def seq_arrays(splt: pd.DataFrame, T: int = SEQ_LEN):
    """Signed packet sizes (+ client->server) and inter-arrival gaps in ms, padded to T."""
    N = len(splt)
    ps = np.zeros((N, T), dtype="float32")
    iat = np.zeros((N, T), dtype="float32")
    ln = np.zeros(N, dtype="int64")
    for i, (a, b) in enumerate(zip(splt["seq_ps"].values, splt["seq_iat"].values)):
        a = np.asarray(a, dtype="float32")[:T]
        b = np.asarray(b, dtype="float32")[:T]
        m = min(len(a), len(b))
        ps[i, :m] = a[:m]
        iat[i, :m] = np.clip(b[:m], 0, None)
        ln[i] = m
    return ps, iat, ln


def fit_ja3_table(ja3_train: pd.Series) -> dict:
    vc = ja3_train[ja3_train.astype(str) != ""].astype(str).value_counts()
    return {"counts": vc.to_dict(), "total": int(vc.sum())}


def tls_features(splt: pd.DataFrame, ja3_tab: dict, ja3s_tab: dict) -> np.ndarray:
    sni = splt["sni"].fillna("").astype(str)
    X = np.zeros((len(splt), len(TLS_FEATS)), dtype="float32")
    X[:, 0] = (sni != "").astype("float32")
    X[:, 1] = np.log1p(sni.str.len())
    X[:, 2] = [shannon(s.lower()) for s in sni]
    X[:, 3] = [sum(c.isdigit() for c in s) / max(len(s), 1) for s in sni]
    c3 = splt["ja3"].fillna("").astype(str).map(ja3_tab["counts"]).fillna(0).values
    X[:, 4] = np.log1p(c3)
    X[:, 5] = ((c3 < 3) & (splt["ja3"].fillna("").astype(str) != "")).astype("float32")
    X[:, 6] = np.log1p(splt["ja3s"].fillna("").astype(str).map(ja3s_tab["counts"]).fillna(0).values)
    return X


CHARS = "abcdefghijklmnopqrstuvwxyz0123456789-._"
CHAR2IDX = {c: i + 1 for i, c in enumerate(CHARS)}  # 0 = pad, len+1 = unknown
NAME_LEN = 64


def encode_names(names, L: int = NAME_LEN) -> np.ndarray:
    X = np.zeros((len(names), L), dtype="int64")
    unk = len(CHARS) + 1
    for i, n in enumerate(names):
        n = str(n or "").lower().strip().rstrip(".")[:L]
        X[i, :len(n)] = [CHAR2IDX.get(c, unk) for c in n]
    return X


# ----------------------------------------------------------------------------------
# 9. Class weights and metrics
# ----------------------------------------------------------------------------------
def class_weights(y: np.ndarray, n_classes: int, max_w: float = 50.0) -> np.ndarray:
    cnt = np.bincount(y, minlength=n_classes).astype("float64")
    w = np.where(cnt > 0, len(y) / (n_classes * np.maximum(cnt, 1)), 0.0)
    return np.clip(w, 0, max_w).astype("float32")


def evaluate(y_true, y_pred, labels: list, proba=None, benign_idx: int = 0) -> dict:
    from sklearn.metrics import precision_recall_fscore_support, confusion_matrix, f1_score
    present = sorted(set(np.unique(y_true)))
    p, r, f, s = precision_recall_fscore_support(y_true, y_pred, labels=list(range(len(labels))), zero_division=0)
    per = {labels[i]: {"precision": float(p[i]), "recall": float(r[i]), "f1": float(f[i]), "support": int(s[i])}
           for i in range(len(labels))}
    ben = y_true == benign_idx
    fpr = float((y_pred[ben] != benign_idx).mean()) if ben.any() else float("nan")
    att = ~ben
    det = float((y_pred[att] != benign_idx).mean()) if att.any() else float("nan")
    res = {"macro_f1": float(f1_score(y_true, y_pred, labels=present, average="macro", zero_division=0)),
           "weighted_f1": float(f1_score(y_true, y_pred, labels=present, average="weighted", zero_division=0)),
           "false_alarm_rate": fpr, "attack_detection_rate": det, "n": int(len(y_true)),
           "per_class": per,
           "confusion": confusion_matrix(y_true, y_pred, labels=list(range(len(labels)))).tolist()}
    if proba is not None:
        res["ece"] = expected_calibration_error(proba, y_true)
    return res


def expected_calibration_error(proba, y, n_bins=15):
    conf = proba.max(1)
    pred = proba.argmax(1)
    bins = np.linspace(0, 1, n_bins + 1)
    ece = 0.0
    for lo, hi in zip(bins[:-1], bins[1:]):
        m = (conf > lo) & (conf <= hi)
        if m.any():
            ece += m.mean() * abs((pred[m] == y[m]).mean() - conf[m].mean())
    return float(ece)


def summarize(res: dict, labels: list) -> pd.DataFrame:
    rows = [{"class": k, **v} for k, v in res["per_class"].items() if v["support"] > 0]
    return pd.DataFrame(rows).set_index("class").round(4)


# ----------------------------------------------------------------------------------
# 10. Torch models and training loop with per-epoch checkpoints
# ----------------------------------------------------------------------------------
def _torch():
    import torch
    import torch.nn as nn
    return torch, nn


def build_seq_transformer(n_classes, n_tls=len(TLS_FEATS), d_model=64, n_heads=4, n_layers=2, ff=128, dropout=0.1):
    torch, nn = _torch()

    class SeqTransformer(nn.Module):
        """Packet-size / timing sequence encoder (+ TLS handshake metadata, never payload)."""

        def __init__(self):
            super().__init__()
            self.inp = nn.Linear(3, d_model)
            self.pos = nn.Parameter(torch.zeros(1, SEQ_LEN + 1, d_model))
            self.cls = nn.Parameter(torch.zeros(1, 1, d_model))
            layer = nn.TransformerEncoderLayer(d_model, n_heads, ff, dropout, batch_first=True, norm_first=True)
            self.enc = nn.TransformerEncoder(layer, n_layers, enable_nested_tensor=False)
            self.tls = nn.Sequential(nn.Linear(n_tls, 32), nn.GELU())
            self.head = nn.Sequential(nn.LayerNorm(d_model + 32), nn.Dropout(dropout), nn.Linear(d_model + 32, n_classes))
            nn.init.normal_(self.pos, std=0.02)

        def forward(self, ps, iat, length, tls):
            # ps signed bytes, iat ms -> scale-free inputs
            x = torch.stack([torch.sign(ps) * torch.log1p(ps.abs()) / math.log1p(1500.0),
                             torch.log1p(iat) / 10.0, (ps > 0).float()], -1)
            B, T, _ = x.shape
            h = torch.cat([self.cls.expand(B, -1, -1), self.inp(x)], 1) + self.pos[:, :T + 1]
            pad = torch.arange(T, device=ps.device)[None, :] >= length[:, None]
            pad = torch.cat([torch.zeros(B, 1, dtype=torch.bool, device=ps.device), pad], 1)
            h = self.enc(h, src_key_padding_mask=pad)
            return self.head(torch.cat([h[:, 0], self.tls(tls)], -1))

    return SeqTransformer()


def build_char_cnn(n_classes, n_lex=len(LEX_FEATS) + 1, emb=32, filters=64, kernels=(2, 3, 4, 5), dropout=0.3):
    torch, nn = _torch()

    class CharCNN(nn.Module):
        """Character CNN over the query name, with a side MLP on lexical statistics.
        If the source has no raw name (only statistics) the CNN embedding is masked out."""

        def __init__(self):
            super().__init__()
            self.emb = nn.Embedding(len(CHARS) + 2, emb, padding_idx=0)
            self.convs = nn.ModuleList([nn.Conv1d(emb, filters, k, padding=k // 2) for k in kernels])
            self.lex = nn.Sequential(nn.Linear(n_lex, 32), nn.GELU())
            d = filters * len(kernels) + 32
            self.head = nn.Sequential(nn.Dropout(dropout), nn.Linear(d, 128), nn.GELU(), nn.Dropout(dropout),
                                      nn.Linear(128, n_classes))

        def forward(self, chars, lex):
            has = (chars > 0).any(1, keepdim=True).float()
            e = self.emb(chars).transpose(1, 2)
            h = torch.cat([torch.relu(c(e)).max(-1).values for c in self.convs], -1) * has
            return self.head(torch.cat([h, self.lex(lex)], -1))

    return CharCNN()


def build_fusion(n_classes, n_views=3, hidden=64, dropout=0.2):
    torch, nn = _torch()

    class Fusion(nn.Module):
        """Late fusion over branch probability vectors and view-presence flags. A missing view
        (not observed, or lost on the diode) is a zero vector with presence 0."""

        def __init__(self):
            super().__init__()
            self.net = nn.Sequential(nn.Linear(n_views * (n_classes + 1), hidden), nn.GELU(), nn.Dropout(dropout),
                                     nn.Linear(hidden, hidden), nn.GELU(), nn.Linear(hidden, n_classes))

        def forward(self, x):
            return self.net(x)

    return Fusion()


@dataclass
class TrainCfg:
    epochs: int = 50
    patience: int = 5
    batch_size: int = 256
    lr: float = 1e-3
    weight_decay: float = 0.01
    max_class_weight: float = 50.0
    num_workers: int = 2
    amp: bool = True


def train_torch(model, make_batches_train, make_batches_val, y_train, n_classes, cfg: TrainCfg,
                ckpt_path: str, device, log_every: int = 1):
    """Generic loop: AdamW + cosine decay, class-weighted cross-entropy, early stopping on
    validation macro-F1, checkpoint every epoch (resumes automatically if ckpt exists).

    make_batches_train(epoch) / make_batches_val() yield (inputs_tuple, y) tensors on device."""
    torch, nn = _torch()
    from sklearn.metrics import f1_score
    model.to(device)
    w = torch.tensor(class_weights(y_train, n_classes, cfg.max_class_weight), device=device)
    lossf = nn.CrossEntropyLoss(weight=w)
    opt = torch.optim.AdamW(model.parameters(), lr=cfg.lr, weight_decay=cfg.weight_decay)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=cfg.epochs)
    use_amp = cfg.amp and device.type == "cuda"
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp)
    state = {"epoch": 0, "best": -1.0, "bad": 0, "history": []}
    best_path = ckpt_path.replace(".pt", "_best.pt")
    if os.path.exists(ckpt_path):
        ck = torch.load(ckpt_path, map_location=device, weights_only=False)
        model.load_state_dict(ck["model"])
        opt.load_state_dict(ck["opt"])
        sched.load_state_dict(ck["sched"])
        state = ck["state"]
        log(f"  resumed {os.path.basename(ckpt_path)} at epoch {state['epoch']} (best {state['best']:.4f})")
    while state["epoch"] < cfg.epochs and state["bad"] < cfg.patience:
        ep = state["epoch"]
        model.train()
        t0 = time.time()
        tot, nb = 0.0, 0
        for inputs, y in make_batches_train(ep):
            opt.zero_grad(set_to_none=True)
            with torch.autocast(device_type=device.type, enabled=use_amp):
                loss = lossf(model(*inputs).float(), y)
            scaler.scale(loss).backward()
            scaler.unscale_(opt)
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            scaler.step(opt)
            scaler.update()
            tot += loss.item()
            nb += 1
        sched.step()
        yv, pv = predict_torch(model, make_batches_val(), device, return_y=True)
        f1 = f1_score(yv, pv.argmax(1), average="macro", labels=sorted(set(yv)), zero_division=0) if len(yv) else 0.0
        state["epoch"] = ep + 1
        state["history"].append({"epoch": ep + 1, "train_loss": tot / max(nb, 1), "val_macro_f1": float(f1),
                                 "lr": sched.get_last_lr()[0], "sec": time.time() - t0})
        if f1 > state["best"] + 1e-4:
            state["best"], state["bad"] = float(f1), 0
            torch.save(model.state_dict(), best_path)
        else:
            state["bad"] += 1
        torch.save({"model": model.state_dict(), "opt": opt.state_dict(), "sched": sched.state_dict(),
                    "state": state}, ckpt_path)
        if (ep + 1) % log_every == 0:
            log(f"  epoch {ep+1:02d} loss={tot/max(nb,1):.4f} val_macroF1={f1:.4f} "
                f"best={state['best']:.4f} bad={state['bad']} ({time.time()-t0:.0f}s)")
    if os.path.exists(best_path):
        model.load_state_dict(torch.load(best_path, map_location=device))
    return model, state["history"]


def predict_torch(model, batches, device, return_y=False):
    torch, _ = _torch()
    model.eval()
    ps, ys = [], []
    with torch.no_grad():
        for inputs, y in batches:
            ps.append(torch.softmax(model(*inputs).float(), -1).cpu().numpy())
            if y is not None:
                ys.append(y.cpu().numpy())
    P = np.concatenate(ps) if ps else np.zeros((0, 1), dtype="float32")
    if return_y:
        return (np.concatenate(ys) if ys else np.zeros(0, dtype="int64")), P
    return P


def iterate(arrays, y, batch_size, shuffle, device, rng=None, transform=None):
    """Minimal in-memory batcher (faster than DataLoader for small tensors)."""
    torch, _ = _torch()
    n = len(arrays[0])
    idx = (rng or np.random.default_rng()).permutation(n) if shuffle else np.arange(n)
    for s in range(0, n, batch_size):
        b = idx[s:s + batch_size]
        arrs = [a[b] for a in arrays]
        if transform is not None:
            arrs = transform(arrs)
        t = [torch.as_tensor(a, device=device) for a in arrs]
        yield t, (torch.as_tensor(y[b], device=device) if y is not None else None)


def fit_temperature(logits_or_proba, y, is_proba=True):
    """Temperature scaling on held-out data so the confidence score is calibrated."""
    z = np.log(np.clip(logits_or_proba, 1e-8, 1)) if is_proba else np.asarray(logits_or_proba, dtype="float64")
    y = np.asarray(y)
    if len(y) == 0:
        return 1.0

    def nll(T):
        a = z / T
        a = a - a.max(1, keepdims=True)
        return float(-(a[np.arange(len(y)), y] - np.log(np.exp(a).sum(1))).mean())
    # bounded grid search: stable even when the hold-out is perfectly separated
    grid = np.exp(np.linspace(np.log(0.05), np.log(10.0), 121))
    return float(grid[int(np.argmin([nll(T) for T in grid]))])


def apply_temperature(proba, T):
    z = np.log(np.clip(proba, 1e-8, 1)) / T
    z = z - z.max(1, keepdims=True)
    e = np.exp(z)
    return e / e.sum(1, keepdims=True)


def fusion_input(views: list, n_classes: int) -> np.ndarray:
    """views: list of (proba [N,C] or None, present [N] bool). Absent rows -> zeros + flag 0."""
    cols = []
    N = next(len(pr) for _, pr in views)
    for P, present in views:
        Q = np.zeros((N, n_classes), dtype="float32")
        if P is not None:
            Q[present] = P[present]
        cols += [Q, present.astype("float32")[:, None]]
    return np.concatenate(cols, 1)


# ----------------------------------------------------------------------------------
# 11. Alert schema (what the exported model emits inside DiodeSentinel)
# ----------------------------------------------------------------------------------
def to_alert(ts, flow_id, label, confidence, evidence: dict, severity_map=None):
    sev = (severity_map or {}).get(label, "medium")
    return {"timestamp": float(ts), "flow_id": str(flow_id), "threat_class": label,
            "confidence": round(float(confidence), 4), "severity": sev, "evidence": evidence}


# ----------------------------------------------------------------------------------
# 12. Synthetic raw files in the real datasets' formats (smoke test only)
# ----------------------------------------------------------------------------------
def make_synthetic_inputs(root: str, n_benign: int = 6000, seed: int = 0, style: str = "csv"):
    """Writes small fake CIC-IDS2017 / CIC-IDS2018 / CTU-13 / CIC-Bell-DNS-EXF / DGA-list / SPLT files
    using the real column layouts, so the loaders and the whole pipeline can be exercised end to end.
    The numbers mean nothing; only use them to check that the code runs."""
    rng = np.random.default_rng(seed)
    os.makedirs(root, exist_ok=True)
    t0 = pd.Timestamp("2017-07-07 08:30:00")

    def ip(n, base="192.168.10."):
        return [base + str(x) for x in rng.integers(2, 250, n)]

    def flows(cls, n, start, span_s):
        ts = start + pd.to_timedelta(np.sort(rng.uniform(0, span_s, n)), unit="s")
        d = dict(ts=ts)
        if cls == "benign":
            d.update(src=ip(n), dst=ip(n, "10.0.0."), sport=rng.integers(49152, 65000, n),
                     dport=rng.choice([80, 443, 53, 22, 8080], n), proto=rng.choice([6, 17], n, p=[.8, .2]),
                     fp=rng.integers(2, 40, n), bp=rng.integers(1, 40, n), syn=1, ack=1)
            d["fb"] = d["fp"] * rng.integers(60, 900, n)
            d["bb"] = d["bp"] * rng.integers(60, 1400, n)
            d["dur"] = rng.exponential(2e6, n)
        elif cls == "ddos":
            d.update(src=ip(n, "172.16.") , dst=["10.0.0.5"] * n, sport=rng.integers(1024, 65000, n), dport=80,
                     proto=6, fp=rng.integers(1, 3, n), bp=rng.integers(0, 2, n), syn=1, ack=0)
            d["src"] = [f"172.16.{a}.{b}" for a, b in rng.integers(0, 255, (n, 2))]
            d["fb"] = d["fp"] * 60
            d["bb"] = d["bp"] * 54
            d["dur"] = rng.exponential(1e4, n)
        elif cls == "recon":
            d.update(src=["205.174.165.73"] * n, dst=["10.0.0.8"] * n, sport=rng.integers(40000, 60000, n),
                     dport=rng.integers(1, 10000, n), proto=6, fp=1, bp=rng.integers(0, 2, n), syn=1, ack=0)
            d["fb"] = 60
            d["bb"] = d["bp"] * 54
            d["dur"] = rng.exponential(500, n)
        elif cls == "bot":
            d["ts"] = start + pd.to_timedelta(np.arange(n) * 30 + rng.normal(0, 0.5, n), unit="s")
            d.update(src=rng.choice(["192.168.10.15", "192.168.10.9"], n), dst=["205.174.165.73"] * n,
                     sport=rng.integers(49152, 65000, n), dport=8080, proto=6, fp=4, bp=3, syn=1, ack=1)
            d["fb"] = rng.integers(300, 340, n)
            d["bb"] = rng.integers(200, 230, n)
            d["dur"] = rng.normal(2e5, 1e4, n)
        elif cls == "infil":
            d.update(src=["192.168.10.8"] * n, dst=["205.174.165.80"] * n, sport=rng.integers(49152, 65000, n),
                     dport=443, proto=6, fp=rng.integers(500, 2000, n), bp=rng.integers(50, 200, n), syn=1, ack=1)
            d["fb"] = d["fp"] * 1400
            d["bb"] = d["bp"] * 60
            d["dur"] = rng.exponential(5e7, n)
        else:  # web attack (out of scope)
            d.update(src=["205.174.165.73"] * n, dst=["192.168.10.50"] * n, sport=rng.integers(49152, 65000, n),
                     dport=80, proto=6, fp=5, bp=5, syn=1, ack=1, fb=800, bb=3000, dur=1e5)
        df = pd.DataFrame({k: (v if np.ndim(v) else [v] * n) for k, v in d.items()})
        return df

    def to_cic2017(df, labels, fmt):
        out = pd.DataFrame({
            "Flow ID": "x", " Source IP": df["src"], " Source Port": df["sport"], " Destination IP": df["dst"],
            " Destination Port": df["dport"], " Protocol": df["proto"], " Timestamp": df["ts"].dt.strftime(fmt),
            " Flow Duration": df["dur"].astype(int), " Total Fwd Packets": df["fp"],
            " Total Backward Packets": df["bp"], "Total Length of Fwd Packets": df["fb"],
            " Total Length of Bwd Packets": df["bb"], " SYN Flag Count": df["syn"], " ACK Flag Count": df["ack"],
            " Fwd Packet Length Mean": df["fb"] / df["fp"].clip(lower=1), "Flow Bytes/s": (df["fb"] + df["bb"]) / (df["dur"] / 1e6),
            " Label": labels})
        out.loc[out.sample(frac=0.002, random_state=1).index, "Flow Bytes/s"] = np.inf
        return out

    os.makedirs(f"{root}/cic2017", exist_ok=True)
    parts = []
    for day, (start, attacks) in {"Wednesday-workingHours.pcap_ISCX.csv": (t0, [("ddos", "DoS Hulk", 1500), ("ddos", "DoS Hulk - Attempted", 60)]),
                                  "Friday-WorkingHours-Afternoon.pcap_ISCX.csv": (t0 + pd.Timedelta(hours=5), [("recon", "PortScan", 1500), ("bot", "Bot", 600),
                                                                                                             ("ddos", "DDoS", 1200), ("web", "Web Attack \x96 Brute Force", 50),
                                                                                                             ("infil", "Infiltration", 40)])}.items():
        frames = [flows("benign", n_benign, start, 3 * 3600)]
        labs = ["BENIGN"] * n_benign
        for j, (cls, lab, n) in enumerate(attacks):
            frames.append(flows(cls, n, start + pd.Timedelta(minutes=10 + 20 * j), 900 if cls != "bot" else 0))
            labs += [lab] * n
        df = pd.concat(frames, ignore_index=True)
        fmt = "%d/%m/%Y %H:%M:%S" if day.startswith("Wed") else "%-d/%-m/%Y %-I:%M"
        out = to_cic2017(df, labs, fmt)
        out = pd.concat([out, out.iloc[:30]])  # duplicates to be removed
        out.to_csv(f"{root}/cic2017/{day}", index=False)
        parts.append(df.assign(label_raw=labs))
    all17 = pd.concat(parts, ignore_index=True)

    # SPLT for ~60% of CIC-IDS2017 flows
    sel = all17.sample(frac=0.6, random_state=2)
    seqs_ps, seqs_iat, sni, ja3, qn = [], [], [], [], []
    for _, r in sel.iterrows():
        lab = r["label_raw"]
        if lab == "BENIGN":
            L = rng.integers(6, 21)
            p = rng.choice([1, -1], L) * rng.integers(60, 1500, L)
            g = rng.exponential(30, L)
            s = rng.choice(["www.google.com", "cdn.example.org", "api.github.com", ""])
            j = rng.choice(["a0e9f5d64349fb13191bc781f81f42e1", "b32309a26951912be7dba376398abc3b"])
        elif lab == "Bot":
            L = 8
            p = np.array([310, -220, 90, -60, 310, -220, 90, -60]) + rng.integers(-5, 5, 8)
            g = rng.normal(15, 2, L).clip(0)
            s, j = "", "3b5074b1b5d032e5620f69f9f700ff0e"
        elif lab == "PortScan":
            L = rng.integers(1, 3)
            p = np.array([60, -54])[:L]
            g = np.array([0.0, 0.3])[:L]
            s, j = "", ""
        else:
            L = rng.integers(1, 4)
            p = np.array([60, 60, 60])[:L]
            g = rng.exponential(1, L)
            s, j = "", ""
        seqs_ps.append(p.astype(int).tolist())
        seqs_iat.append(np.round(g, 3).tolist())
        sni.append(s)
        ja3.append(j)
        qn.append("")
    splt = pd.DataFrame({"ts": (sel["ts"] - pd.Timestamp("1970-01-01")) / pd.Timedelta(seconds=1) + rng.normal(0, 0.5, len(sel)),
                         "src": sel["src"].values, "dst": sel["dst"].values, "sport": sel["sport"].values,
                         "dport": sel["dport"].values,
                         "proto": sel["proto"].map({6: "tcp", 17: "udp"}).values,
                         "seq_ps": seqs_ps, "seq_iat": seqs_iat, "sni": sni, "ja3": ja3, "ja3s": "", "qname": qn})
    # original CSV timestamps lose seconds in some files -> splt ts already noisy; widen tolerance in config
    os.makedirs(f"{root}/splt", exist_ok=True)
    splt.to_parquet(f"{root}/splt/cic2017_splt.parquet")

    # CIC-IDS2018 (most days have no IPs)
    os.makedirs(f"{root}/cic2018", exist_ok=True)
    s18 = pd.Timestamp("2018-02-16 09:00:00")
    frames = [flows("benign", n_benign, s18, 7200), flows("ddos", 1500, s18 + pd.Timedelta(minutes=30), 600),
              flows("bot", 400, s18 + pd.Timedelta(minutes=60), 0)]
    labs = ["Benign"] * n_benign + ["DDoS attacks-LOIC-HTTP"] * 1500 + ["Bot"] * 400
    df = pd.concat(frames, ignore_index=True)
    out = pd.DataFrame({"Dst Port": df["dport"], "Protocol": df["proto"], "Timestamp": df["ts"].dt.strftime("%d/%m/%Y %H:%M:%S"),
                        "Flow Duration": df["dur"].astype(int), "Tot Fwd Pkts": df["fp"], "Tot Bwd Pkts": df["bp"],
                        "TotLen Fwd Pkts": df["fb"], "TotLen Bwd Pkts": df["bb"], "SYN Flag Cnt": df["syn"],
                        "ACK Flag Cnt": df["ack"], "Fwd Pkt Len Mean": df["fb"] / df["fp"].clip(lower=1), "Label": labs})
    out = pd.concat([out.iloc[:100], pd.DataFrame([out.columns], columns=out.columns), out.iloc[100:]])  # repeated header
    out.to_csv(f"{root}/cic2018/Friday-16-02-2018_TrafficForML_CICFlowMeter.csv", index=False)

    # CTU-13 binetflow, scenarios 1 (C2) and 10 (DDoS)
    for sc in (1, 10):
        os.makedirs(f"{root}/ctu13/{sc}", exist_ok=True)
        st = pd.Timestamp("2011-08-10 09:46:00")
        b = flows("benign", n_benign // 2, st, 3600)
        bot = flows("bot" if sc == 1 else "ddos", 800, st + pd.Timedelta(minutes=20), 0 if sc == 1 else 600)
        bg = flows("benign", 1000, st, 3600)
        df = pd.concat([b, bot, bg], ignore_index=True)
        lab = (["flow=To-Background-UDP-CVUT-DNS-Server"] * 0 + ["flow=From-Normal-V42-Stribrka"] * len(b)
               + [f"flow=From-Botnet-V{sc}-TCP-Established" if sc == 1 else "flow=From-Botnet-V10-UDP-Attempt"] * len(bot)
               + ["flow=Background-TCP-Established"] * len(bg))
        if sc == 10:
            df.loc[len(b):len(b) + len(bot) - 1, "proto"] = 17
        out = pd.DataFrame({"StartTime": df["ts"].dt.strftime("%Y/%m/%d %H:%M:%S.%f"), "Dur": df["dur"] / 1e6,
                            "Proto": df["proto"].map({6: "tcp", 17: "udp"}), "SrcAddr": df["src"],
                            "Sport": df["sport"].astype(str), "Dir": "   ->", "DstAddr": df["dst"],
                            "Dport": df["dport"].astype(str),
                            "State": np.where(df["ack"] == 1, "FSPA_FSPA", "S_RA"), "sTos": 0, "dTos": 0,
                            "TotPkts": df["fp"] + df["bp"], "TotBytes": df["fb"] + df["bb"], "SrcBytes": df["fb"],
                            "Label": lab})
        out.to_csv(f"{root}/ctu13/{sc}/capture{sc}.binetflow", index=False)

    # CIC-Bell-DNS-EXF-2021 stateless features (no raw names)
    def dns_rows(n, kind, start):
        if kind == "benign":
            names = [rng.choice(["mail", "www", "api", "cdn"]) + "." + rng.choice(["google", "amazon", "uottawa", "bell"]) + ".com" for _ in range(n)]
        else:
            names = ["".join(rng.choice(list("abcdef0123456789"), rng.integers(30, 60))) + ".exf.badc2.net" for _ in range(n)]
        rows = []
        for nm in names:
            lx = lexical_from_name(nm)
            core = nm.replace(".", "")
            rows.append({"timestamp": "", "FQDN_count": len(core), "subdomain_length": lx[3],
                         "upper": sum(c.isupper() for c in core), "lower": sum(c.islower() for c in core),
                         "numeric": sum(c.isdigit() for c in core), "entropy": lx[4], "special": 0,
                         "labels": lx[1], "labels_max": lx[2], "labels_average": lx[0] / lx[1],
                         "longest_word": "x", "sld": nm.split(".")[-2], "len": len(nm), "subdomain": int(lx[3] > 0)})
        df = pd.DataFrame(rows)
        df["timestamp"] = (start + pd.to_timedelta(np.sort(rng.uniform(0, 3600, n)), unit="s")).strftime("%Y-%m-%d %H:%M:%S.%f")
        return df
    os.makedirs(f"{root}/dnsexf/Benign", exist_ok=True)
    os.makedirs(f"{root}/dnsexf/Attack_heavy_Benign/Attacks", exist_ok=True)
    dns_rows(3000, "benign", pd.Timestamp("2021-03-01 10:00")).to_csv(f"{root}/dnsexf/Benign/stateless_features-benign_1.csv", index=False)
    dns_rows(1200, "attack", pd.Timestamp("2021-03-01 10:00")).to_csv(f"{root}/dnsexf/Attack_heavy_Benign/Attacks/stateless_features-heavy_attack.csv", index=False)

    # DGA list with raw names
    os.makedirs(f"{root}/dga", exist_ok=True)
    words = ["shop", "news", "bank", "mail", "cloud", "play", "store", "home", "tech", "photo", "music", "travel"]
    legit = [rng.choice(words) + rng.choice(words) + rng.choice([".com", ".org", ".net"]) for _ in range(3000)]
    dga = ["".join(rng.choice(list("abcdefghijklmnopqrstuvwxyz0123456789"), rng.integers(10, 24))) + rng.choice([".com", ".ru", ".info"]) for _ in range(3000)]
    pd.DataFrame({"domain": legit + dga, "class": ["legit"] * 3000 + ["dga"] * 3000}).to_csv(f"{root}/dga/dga_domains.csv", index=False)
    if style == "dhoogla":
        # Kaggle Parquet layout: original column names, but no Flow ID / IPs / ports / Timestamp
        drop = {"Flow ID", " Source IP", " Source Port", " Destination IP", " Destination Port", " Timestamp",
                "Dst Port", "Timestamp"}
        for f in glob.glob(f"{root}/cic2017/*.csv") + glob.glob(f"{root}/cic2018/*.csv"):
            d = pd.read_csv(f, low_memory=False)
            d = d[d.iloc[:, -1].astype(str) != "Label"]
            d = d[[c for c in d.columns if c not in drop]]
            d.columns = [c.strip() for c in d.columns]
            d = d.rename(columns={"Total Length of Fwd Packets": "Fwd Packets Length Total",
                                  "Total Length of Bwd Packets": "Bwd Packets Length Total"})
            for c in d.columns:
                if c != "Label":
                    d[c] = pd.to_numeric(d[c], errors="coerce")
            d["Label"] = d["Label"].replace({"Bot": "Botnet", "BENIGN": "Benign"})
            d.to_parquet(f.replace(".pcap_ISCX.csv", ".parquet").replace(".csv", ".parquet"))
            os.remove(f)
        for f in glob.glob(f"{root}/ctu13/*/*.binetflow"):
            d = pd.read_csv(f)
            sc = os.path.basename(os.path.dirname(f))
            d = pd.DataFrame({"dur": d["Dur"], "proto": d["Proto"], "dir": d["Dir"], "state": d["State"],
                              "stos": d["sTos"], "dtos": d["dTos"], "tot_pkts": d["TotPkts"], "tot_bytes": d["TotBytes"],
                              "src_bytes": d["SrcBytes"], "label": d["Label"], "Family": "Rbot" if sc == "10" else "Neris"})
            d.to_parquet(f"{root}/ctu13/{sc}-{'Rbot' if sc == '10' else 'Neris'}-20110818.binetflow.parquet")
            os.remove(f)
            os.rmdir(os.path.dirname(f))
    log(f"synthetic inputs written to {root} (style={style})")
    return {"CIC2017_DIR": f"{root}/cic2017", "CIC2018_DIR": f"{root}/cic2018", "CTU13_DIR": f"{root}/ctu13",
            "DNSEXF_DIR": f"{root}/dnsexf", "DGA_LIST": f"{root}/dga", "SPLT_DIR": f"{root}/splt"}


# ----------------------------------------------------------------------------------
# 13. Model bundle: the trained hybrid, saved/loaded as one folder (exported to DiodeSentinel)
# ----------------------------------------------------------------------------------
VIEWS = ["flow", "seq", "dns"]


class Bundle:
    """Holds every trained part of the hybrid and runs inference on any mix of views."""

    def __init__(self, labels, flow_feats, device=None):
        self.labels = list(labels)
        self.C = len(labels)
        self.flow_feats = list(flow_feats)
        self.lgbm = None
        self.seq = None
        self.cnn = None
        self.fusion = None
        self.T = 1.0
        self.lex_mean = None
        self.lex_std = None
        self.ja3_tab = {"counts": {}, "total": 0}
        self.ja3s_tab = {"counts": {}, "total": 0}
        self.cfg = {}
        self.use_sni = True
        self.device = device

    # --- per-view probabilities ---------------------------------------------------
    def proba_flow(self, X: pd.DataFrame | np.ndarray):
        if self.lgbm is None or len(X) == 0:
            return None
        X = X[self.flow_feats] if isinstance(X, pd.DataFrame) else X
        return self.lgbm.predict(np.asarray(X, dtype="float32"), num_iteration=self.lgbm.best_iteration or None)

    def tls_input(self, tls: np.ndarray):
        tls = tls.copy()
        if not self.use_sni:
            tls[:, [TLS_FEATS.index(c) for c in SNI_FEATS]] = 0.0
        return tls

    def proba_seq(self, ps, iat, ln, tls, batch_size=2048):
        if self.seq is None or len(ps) == 0:
            return None
        return predict_torch(self.seq, iterate([ps, iat, ln, self.tls_input(tls)], None, batch_size, False, self.device),
                             self.device)

    def lex_input(self, lex):
        z = (lex - self.lex_mean) / self.lex_std
        return np.nan_to_num(z, nan=0.0).astype("float32")

    def proba_dns(self, chars, lex, batch_size=2048):
        if self.cnn is None or len(chars) == 0:
            return None
        return predict_torch(self.cnn, iterate([chars, self.lex_input(lex)], None, batch_size, False, self.device),
                             self.device)

    def fuse(self, views: dict, n: int, mask_views=(), temperature=True):
        """views: {'flow': (P or None, present bool[n]), ...}. Returns calibrated class probabilities."""
        torch, _ = _torch()
        vl = []
        for v in VIEWS:
            P, pr = views.get(v, (None, np.zeros(n, bool)))
            pr = np.asarray(pr, bool)
            if v in mask_views or P is None:
                pr = np.zeros(n, bool)
                P = None
            vl.append((P, pr))
        Xf = fusion_input(vl, self.C)
        self.fusion.eval()
        with torch.no_grad():
            logits = torch.cat([self.fusion(torch.as_tensor(Xf[s:s + 65536], device=self.device)).float().cpu()
                                for s in range(0, n, 65536)]).numpy() if n else np.zeros((0, self.C), "float32")
        z = logits / (self.T if temperature else 1.0)
        z = z - z.max(1, keepdims=True)
        e = np.exp(z)
        return e / e.sum(1, keepdims=True)

    # --- persistence ---------------------------------------------------------------
    def save(self, d):
        torch, _ = _torch()
        os.makedirs(d, exist_ok=True)
        if self.lgbm is not None:
            self.lgbm.save_model(os.path.join(d, "lgbm_flow.txt"))
        for name, m in [("seq_transformer", self.seq), ("char_cnn", self.cnn), ("fusion", self.fusion)]:
            if m is not None:
                torch.save(m.state_dict(), os.path.join(d, f"{name}.pt"))
        save_json({"labels": self.labels, "flow_feats": self.flow_feats, "T": self.T,
                   "lex_mean": None if self.lex_mean is None else self.lex_mean.tolist(),
                   "lex_std": None if self.lex_std is None else self.lex_std.tolist(),
                   "ja3_tab": self.ja3_tab, "ja3s_tab": self.ja3s_tab, "cfg": self.cfg, "use_sni": self.use_sni,
                   "has": {"lgbm": self.lgbm is not None, "seq": self.seq is not None,
                           "cnn": self.cnn is not None}, "env": env_info()},
                  os.path.join(d, "bundle.json"))

    @classmethod
    def load(cls, d, device=None):
        torch, _ = _torch()
        import lightgbm as lgb
        meta = load_json(os.path.join(d, "bundle.json"))
        b = cls(meta["labels"], meta["flow_feats"], device)
        b.T, b.cfg, b.use_sni = meta["T"], meta["cfg"], meta["use_sni"]
        b.ja3_tab, b.ja3s_tab = meta["ja3_tab"], meta["ja3s_tab"]
        if meta["lex_mean"] is not None:
            b.lex_mean = np.array(meta["lex_mean"], dtype="float32")
            b.lex_std = np.array(meta["lex_std"], dtype="float32")
        if meta["has"]["lgbm"]:
            b.lgbm = lgb.Booster(model_file=os.path.join(d, "lgbm_flow.txt"))
        mc = b.cfg.get("model", {})
        if meta["has"]["seq"]:
            b.seq = build_seq_transformer(b.C, **mc.get("seq", {}))
            b.seq.load_state_dict(torch.load(os.path.join(d, "seq_transformer.pt"), map_location="cpu"))
            b.seq.to(device).eval()
        if meta["has"]["cnn"]:
            b.cnn = build_char_cnn(b.C, **mc.get("cnn", {}))
            b.cnn.load_state_dict(torch.load(os.path.join(d, "char_cnn.pt"), map_location="cpu"))
            b.cnn.to(device).eval()
        b.fusion = build_fusion(b.C, **mc.get("fusion", {}))
        b.fusion.load_state_dict(torch.load(os.path.join(d, "fusion.pt"), map_location="cpu"))
        b.fusion.to(device).eval()
        return b


# ----------------------------------------------------------------------------------
# 14. Prepared-data access (output of 01_preprocess)
# ----------------------------------------------------------------------------------
class Prepared:
    """Loads events.parquet + seq.npz + dns.npz and returns view arrays for any row subset."""

    def __init__(self, d):
        self.d = d
        self.meta = load_json(os.path.join(d, "meta.json"))
        self.ev = pd.read_parquet(os.path.join(d, "events.parquet"))
        s = np.load(os.path.join(d, "seq.npz"))
        self.ps, self.iat, self.ln = s["ps"], s["iat"], s["ln"]
        self.splt_meta = pd.read_parquet(os.path.join(d, "splt_meta.parquet"))
        n = np.load(os.path.join(d, "dns.npz"))
        self.chars, self.lex = n["chars"], n["lex"]
        self.labels = self.meta["labels"]
        self.flow_feats = self.meta["flow_feats"]
        p = os.path.join(d, "raw_flows.parquet")
        self.raw = pd.read_parquet(p) if os.path.exists(p) else None
        # Repair prep datasets written before dslib v4: 01 stored the log1p-transformed CICFlowMeter
        # statistics in raw_flows, so recomputing features under loss applied log1p twice.
        if self.raw is not None and not self.meta.get("raw_ext_untransformed", False):
            ext = [c for c in CIC_EXTENDED_ALIASES if c in self.raw.columns]
            if ext:
                self.raw[ext] = np.expm1(self.raw[ext].astype("float64"))
                log(f"  repaired {len(ext)} extended raw columns in an older prep dataset (undid stored log1p)")
        p = os.path.join(d, "train_flow_aug.parquet")
        self.aug = pd.read_parquet(p) if os.path.exists(p) else None

    def rows(self, split=None, view=None):
        m = np.ones(len(self.ev), bool)
        if split is not None:
            m &= self.ev["split"].isin([split] if isinstance(split, str) else split).values
        if view is not None:
            m &= self.ev[f"has_{view}"].values.astype(bool)
        return np.where(m)[0]

    def seq_view(self, idx):
        r = self.ev["seq_row"].values[idx]
        return self.ps[r], self.iat[r], self.ln[r], r

    def dns_view(self, idx):
        r = self.ev["dns_row"].values[idx]
        return self.chars[r], self.lex[r]


def bundle_views(b: Bundle, prep: Prepared, idx, flow_X=None, seq_override=None, tls=None):
    """Branch probabilities for prepared rows `idx` (with optional lossy overrides)."""
    ev = prep.ev.iloc[idx]
    n = len(idx)
    out = {}
    hf = ev["has_flow"].values.astype(bool)
    Pf = np.zeros((n, b.C), "float32")
    if hf.any() and b.lgbm is not None:
        # flow_X (optional): recomputed features aligned row-for-row with idx (e.g. after simulated loss)
        X = ev[b.flow_feats] if flow_X is None else flow_X[b.flow_feats]
        Pf[hf] = b.proba_flow(X[hf])
    out["flow"] = (Pf, hf & (b.lgbm is not None))
    hs = ev["has_seq"].values.astype(bool)
    Ps = np.zeros((n, b.C), "float32")
    if hs.any() and b.seq is not None:
        ps, iat, ln, r = prep.seq_view(idx[hs])
        if seq_override is not None:
            ps, iat, ln = seq_override(ps, iat, ln)
        Ps[hs] = b.proba_seq(ps, iat, ln, b_tls(b, prep, r))
    out["seq"] = (Ps, hs & (b.seq is not None))
    hd = ev["has_dns"].values.astype(bool)
    Pd = np.zeros((n, b.C), "float32")
    if hd.any() and b.cnn is not None:
        ch, lx = prep.dns_view(idx[hd])
        Pd[hd] = b.proba_dns(ch, lx)
    out["dns"] = (Pd, hd & (b.cnn is not None))
    return out


def b_tls(b: Bundle, prep: Prepared, seq_rows):
    return tls_features(prep.splt_meta.iloc[seq_rows], b.ja3_tab, b.ja3s_tab)
