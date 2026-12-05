#!/usr/bin/env python3
"""setup_and_run.py - one-shot builder for the M.Tech project
"RAG-Based Real-Time Network Attack Onset Forecasting on CICIoT2023".

Place this file (and requirements.txt) in a project folder whose data/raw/ holds ALL CICIoT2023 CSV files
(e.g. the 169 Kaggle part-*.csv files; sub-folders are fine), then run:
    python setup_and_run.py                       # generate project, install deps, run pipeline, report, zip
    python setup_and_run.py --skip-install        # never call pip
    python setup_and_run.py --dashboard           # also launch the Streamlit SOC dashboard at the end
    python setup_and_run.py --no-zip              # skip packaging
    python setup_and_run.py --campaigns 3000 --max-per-class 50000   # experiment size (defaults shown)
    python setup_and_run.py --rescan              # ignore the cached full-dataset sample in data/interim/

It writes:
    src/common.py, src/build_knowledge_base.py, src/rag_forecaster.py, app/streamlit_app.py,
    app/requirements.txt (Streamlit Cloud), generate_report.py, README.md, DEPLOY.md, .gitignore,
    .streamlit/config.toml
then executes  build_knowledge_base -> rag_forecaster -> generate_report  and packages everything
(except data/raw/, data/interim/ and virtual environments) into RAG_Network_Attack_Forecasting.zip.
Everything runs on CPU and fully offline (Ollama is used for triage notes only if it is running locally).
"""
from __future__ import annotations

import argparse
import importlib
import os
import subprocess
import sys
import time
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent
PROJECT_NAME = "RAG_Network_Attack_Forecasting"
ZIP_PATH = ROOT / f"{PROJECT_NAME}.zip"

# import name -> pip name, and whether the pipeline can run without it (built-in fallback exists)
DEPENDENCIES = [
    ("numpy", "numpy", True), ("pandas", "pandas", True), ("sklearn", "scikit-learn", True),
    ("joblib", "joblib", True), ("matplotlib", "matplotlib", True), ("docx", "python-docx", True),
    ("faiss", "faiss-cpu", False), ("xgboost", "xgboost", False), ("pyarrow", "pyarrow", False),
    ("streamlit", "streamlit", False), ("plotly", "plotly", False),
]
ZIP_EXCLUDE_DIRS = {".venv", "venv", "env", "__pycache__", ".git", ".ipynb_checkpoints", ".idea", ".vscode"}
ZIP_EXCLUDE_FILES = {"data/processed/train_windows.npz", "data/processed/val_windows.npz"}  # regenerable, large

REQUIREMENTS_TXT = r'''
# RAG-Based Network Attack Onset Forecasting (CICIoT2023) - CPU only
# Python 3.9 - 3.13 recommended.  Install:  pip install -r requirements.txt
numpy>=1.24
pandas>=2.0
scikit-learn>=1.3
joblib>=1.3
xgboost>=2.0
faiss-cpu>=1.9.0
pyarrow>=14.0
matplotlib>=3.7
python-docx>=1.1
streamlit>=1.37
plotly>=5.18
'''

# ============================================================================ embedded project files
PROJECT_FILES = {}

PROJECT_FILES['src/common.py'] = r'''
"""Shared configuration, label taxonomy, MITRE ATT&CK knowledge and I/O helpers.

Used by build_knowledge_base.py, rag_forecaster.py, generate_report.py and the dashboard.
"""
from __future__ import annotations

import json
import math
import os
from pathlib import Path

import numpy as np
import pandas as pd

# --------------------------------------------------------------------------- paths
ROOT = Path(__file__).resolve().parents[1]
RAW_DIR = ROOT / "data" / "raw"
INTERIM_DIR = ROOT / "data" / "interim"
PROC_DIR = ROOT / "data" / "processed"
MODELS_DIR = ROOT / "models"
RESULTS_DIR = ROOT / "results"
FIG_DIR = RESULTS_DIR / "figures"

# --------------------------------------------------------------------------- experiment config
SEED = 42
SEQ_LEN = 10            # causal window length (steps)
HORIZON = 3             # forecast attack onset within the next H steps
TOP_K = 10              # retrieved precedents per query
ALPHA = 0.05            # conformal miscoverage target (false-alarm budget)
ACI_GAMMA = 0.005       # adaptive conformal inference step size
N_CAMPAIGNS = int(os.environ.get("RAG_N_CAMPAIGNS", "3000"))      # chronological campaigns to synthesise
MAX_ROWS_PER_CLASS = int(os.environ.get("RAG_MAX_PER_CLASS", "50000"))  # uniform reservoir cap per raw label
BENIGN_CAP_MULT = 4                                                    # benign traffic dominates campaigns
SPLIT_FRACTIONS = (0.70, 0.15, 0.15)                                   # campaign split (train/val/test)
ENCODER_POOL_FRACTION = 0.30          # rows reserved (disjoint) for training the per-flow traffic encoder

FAMILIES = ["Benign", "DDoS", "DoS", "Mirai", "Recon", "Spoofing", "BruteForce", "Web"]
BURST_FAMILIES = ["DDoS", "DoS", "Mirai", "Spoofing", "BruteForce", "Web"]

# MITRE ATT&CK (Enterprise / ICS-relevant) context per macro-family
MITRE = {
    "Benign": {
        "technique_id": "-", "technique": "No adversary technique", "tactic": "-",
        "mitigation_id": "-", "mitigation": "Continue baseline monitoring.",
    },
    "Recon": {
        "technique_id": "T1595 / T1046", "technique": "Active Scanning / Network Service Discovery",
        "tactic": "Reconnaissance, Discovery",
        "mitigation_id": "M1031, M1042",
        "mitigation": "Rate-limit and block the scanning source at the IPS; disable unused services/ports on exposed IoT hosts.",
    },
    "DDoS": {
        "technique_id": "T1498", "technique": "Network Denial of Service", "tactic": "Impact",
        "mitigation_id": "M1037",
        "mitigation": "Enable upstream scrubbing / SYN cookies, apply ACLs and rate limits on the targeted segment, coordinate with ISP.",
    },
    "DoS": {
        "technique_id": "T1499", "technique": "Endpoint Denial of Service", "tactic": "Impact",
        "mitigation_id": "M1037",
        "mitigation": "Throttle per-source connections, tune server timeouts, filter malformed floods at the edge firewall.",
    },
    "Mirai": {
        "technique_id": "T1110.001 / T1498", "technique": "Default-credential guessing + botnet flooding",
        "tactic": "Credential Access, Impact",
        "mitigation_id": "M1027, M1037",
        "mitigation": "Change default IoT credentials, block Telnet (23/2323) at the perimeter, quarantine infected devices.",
    },
    "Spoofing": {
        "technique_id": "T1557.002 / T1557", "technique": "ARP Cache Poisoning / Adversary-in-the-Middle",
        "tactic": "Credential Access, Collection",
        "mitigation_id": "M1037, M1041",
        "mitigation": "Enable Dynamic ARP Inspection and DHCP snooping, enforce DNSSEC, encrypt sensitive traffic (TLS).",
    },
    "BruteForce": {
        "technique_id": "T1110", "technique": "Brute Force (Password Guessing)", "tactic": "Credential Access",
        "mitigation_id": "M1032, M1036",
        "mitigation": "Enforce MFA and account lockout, block the offending source, rotate exposed credentials.",
    },
    "Web": {
        "technique_id": "T1190", "technique": "Exploit Public-Facing Application", "tactic": "Initial Access",
        "mitigation_id": "M1048, M1050, M1016",
        "mitigation": "Enable WAF rules (SQLi/XSS/command injection), patch the web app, isolate the service and scan for webshells.",
    },
}


def map_family(label: str) -> str:
    """Map one of the 34 CICIoT2023 labels to one of 8 macro-families."""
    s = str(label).strip().upper().replace(" ", "")
    if "BENIGN" in s:
        return "Benign"
    if s.startswith("DDOS"):
        return "DDoS"
    if s.startswith("DOS"):
        return "DoS"
    if "MIRAI" in s:
        return "Mirai"
    if s.startswith("RECON") or "VULNERABILITYSCAN" in s or "PORTSCAN" in s or "PINGSWEEP" in s \
            or "OSSCAN" in s or "HOSTDISCOVERY" in s:
        return "Recon"
    if "SPOOF" in s or "MITM" in s:
        return "Spoofing"
    if "BRUTE" in s or "DICTIONARY" in s:
        return "BruteForce"
    if any(k in s for k in ("XSS", "SQL", "COMMAND", "UPLOAD", "BACKDOOR", "BROWSER", "HIJACK")):
        return "Web"
    return "Unmapped"


def encoder_class(label: str) -> str:
    """Per-flow encoder target: macro-family, except Recon keeps its probe sub-type (needed for kill-chain cues)."""
    fam = map_family(label)
    return str(label).strip() if fam == "Recon" else fam


def window_embedding(P: np.ndarray, recon_idx, benign_idx) -> np.ndarray:
    """Semantic trajectory embedding of causal windows.

    P: (n, SEQ_LEN, C) per-flow encoder class probabilities for each step of each window.
    Returns (n, D) float32 = [probability sequence | mean of last 3 steps | window mean |
                              recon-intensity trend features].
    """
    n, L, C = P.shape
    recon = P[:, :, recon_idx].sum(-1) if len(recon_idx) else np.zeros((n, L))
    benign = P[:, :, benign_idx].sum(-1) if len(benign_idx) else np.zeros((n, L))
    attack = np.clip(1.0 - recon - benign, 0.0, 1.0)
    tt = np.arange(L) - (L - 1) / 2.0
    slope = (recon * tt).sum(1) / (tt ** 2).sum()                  # least-squares trend of probe intensity
    trend = np.stack([recon[:, -3:].mean(1), recon.mean(1), recon.max(1), (recon > 0.5).mean(1),
                      slope * L, attack.max(1), benign[:, -1]], axis=1)
    # block weights tuned for k-NN distance: recency-weighted sequence, x2 summaries, x3 trend features
    rec_w = np.sqrt(0.75 ** np.arange(L - 1, -1, -1))[None, :, None]
    emb = np.concatenate([(P * rec_w).reshape(n, L * C), 2.0 * P[:, -3:].mean(1), 2.0 * P.mean(1), 3.0 * trend],
                         axis=1)
    return np.ascontiguousarray(emb, dtype=np.float32)


def ensure_dirs() -> None:
    for d in (INTERIM_DIR, PROC_DIR, MODELS_DIR, RESULTS_DIR, FIG_DIR):
        d.mkdir(parents=True, exist_ok=True)


def signed_log1p(x: np.ndarray) -> np.ndarray:
    """Variance-stabilising transform for heavy-tailed flow statistics."""
    return np.sign(x) * np.log1p(np.abs(x))


def conformal_threshold(sorted_scores: np.ndarray, alpha: float) -> float:
    """Split-conformal (1-alpha) quantile of calibration nonconformity scores (finite-sample corrected)."""
    n = len(sorted_scores)
    if n == 0:
        return float("inf")
    k = int(math.ceil((n + 1) * (1.0 - alpha)))
    if k > n:
        return float(sorted_scores[-1])
    return float(sorted_scores[max(k, 1) - 1])


def write_json(obj, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(obj, f, indent=2, default=_json_default)


def read_json(path: Path):
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def _json_default(o):
    if isinstance(o, (np.integer,)):
        return int(o)
    if isinstance(o, (np.floating,)):
        return float(o)
    if isinstance(o, np.ndarray):
        return o.tolist()
    return str(o)


def write_table(df: pd.DataFrame, parquet_path: Path) -> Path:
    """Write parquet; fall back to CSV next to it if pyarrow/fastparquet is unavailable."""
    try:
        df.to_parquet(parquet_path, index=False)
        return parquet_path
    except Exception as exc:  # pragma: no cover - only when no parquet engine
        alt = parquet_path.with_suffix(".csv")
        df.to_csv(alt, index=False)
        print(f"[warn] parquet engine unavailable ({type(exc).__name__}); wrote {alt.name} instead")
        return alt


def read_table(parquet_path: Path) -> pd.DataFrame:
    if parquet_path.exists():
        try:
            return pd.read_parquet(parquet_path)
        except Exception:
            pass
    alt = parquet_path.with_suffix(".csv")
    if alt.exists():
        return pd.read_csv(alt)
    raise FileNotFoundError(f"Neither {parquet_path.name} nor {alt.name} found - run build_knowledge_base.py first.")


# --------------------------------------------------------------------------- vector index
class VectorIndex:
    """Exact L2 nearest-neighbour index. Uses faiss-cpu (IndexFlatL2); falls back to NumPy if faiss is missing."""

    def __init__(self, dim: int):
        self.dim = dim
        self.backend = "faiss"
        self._xb = None
        try:
            import faiss  # noqa: F401
            self._faiss = faiss
            self.index = faiss.IndexFlatL2(dim)
        except Exception:
            self.backend = "numpy-exact"
            self._faiss = None
            self.index = None

    @property
    def ntotal(self) -> int:
        return int(self.index.ntotal) if self.backend == "faiss" else (0 if self._xb is None else len(self._xb))

    def add(self, x: np.ndarray) -> None:
        x = np.ascontiguousarray(x, dtype=np.float32)
        if self.backend == "faiss":
            self.index.add(x)
        else:
            self._xb = x if self._xb is None else np.vstack([self._xb, x])

    def search(self, q: np.ndarray, k: int, batch: int = 512):
        """Return (L2 distances, indices), both shape (n, k)."""
        q = np.ascontiguousarray(q, dtype=np.float32)
        if self.backend == "faiss":
            d2, idx = self.index.search(q, k)
            return np.sqrt(np.maximum(d2, 0.0)), idx.astype(np.int64)
        xb = self._xb
        xb_sq = (xb.astype(np.float64) ** 2).sum(1)
        out_d = np.empty((len(q), k), dtype=np.float32)
        out_i = np.empty((len(q), k), dtype=np.int64)
        for s in range(0, len(q), batch):
            qb = q[s:s + batch].astype(np.float64)
            d2 = (qb ** 2).sum(1)[:, None] + xb_sq[None, :] - 2.0 * qb @ xb.T.astype(np.float64)
            part = np.argpartition(d2, kth=min(k, d2.shape[1] - 1), axis=1)[:, :k]
            pd2 = np.take_along_axis(d2, part, axis=1)
            order = np.argsort(pd2, axis=1)
            out_i[s:s + batch] = np.take_along_axis(part, order, axis=1)
            out_d[s:s + batch] = np.sqrt(np.maximum(np.take_along_axis(pd2, order, axis=1), 0.0))
        return out_d, out_i

    def save(self, path: Path) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        if self.backend == "faiss":
            self._faiss.write_index(self.index, str(path))
        else:
            with open(path, "wb") as f:
                np.save(f, self._xb)
        write_json({"backend": self.backend, "dim": self.dim, "ntotal": self.ntotal},
                   path.with_name("index_info.json"))

    @classmethod
    def load(cls, path: Path) -> "VectorIndex":
        info = read_json(path.with_name("index_info.json"))
        obj = cls(info["dim"])
        if info["backend"] == "faiss" and obj.backend == "faiss":
            obj.index = obj._faiss.read_index(str(path))
        else:
            if info["backend"] == "faiss":
                raise RuntimeError("Index was built with faiss but faiss-cpu is not importable now. "
                                   "Install faiss-cpu or rebuild the knowledge base.")
            obj.backend = "numpy-exact"
            with open(path, "rb") as f:
                obj._xb = np.load(f)
        return obj
'''

PROJECT_FILES['src/build_knowledge_base.py'] = r'''
"""STEP 1 - Full-dataset audit, traffic encoder, chronological campaigns, causal windows, FAISS knowledge base.

Inputs : data/raw/**/*.csv   (ALL CICIoT2023 CSV parts, e.g. the 169 Kaggle `part-*.csv` files or p01..p06)
Outputs: data/interim/sample_pool.npz + scan_cache.json (cached uniform per-class sample of the full dataset)
         models/traffic_encoder.joblib, models/scaler.joblib
         models/faiss_index.bin, models/index_info.json, models/kb_metadata.parquet
         data/processed/{train,val}_windows.npz, data/processed/test_stream.npz, data/processed/campaigns.csv
         results/dataset_audit.json, results/encoder_report.json

Environment overrides: RAG_MAX_PER_CLASS (default 50000), RAG_N_CAMPAIGNS (default 3000), RAG_RESCAN=1.
"""
from __future__ import annotations

import os
import sys
import time
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from numpy.lib.stride_tricks import sliding_window_view
from sklearn.metrics import accuracy_score, classification_report, f1_score
from sklearn.preprocessing import StandardScaler

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import (ACI_GAMMA, ALPHA, BENIGN_CAP_MULT, BURST_FAMILIES, ENCODER_POOL_FRACTION, FAMILIES,  # noqa
                    HORIZON, INTERIM_DIR, MAX_ROWS_PER_CLASS, MITRE, MODELS_DIR, N_CAMPAIGNS, PROC_DIR, RAW_DIR,
                    RESULTS_DIR, SEED, SEQ_LEN, SPLIT_FRACTIONS, TOP_K, VectorIndex, encoder_class, ensure_dirs,
                    map_family, read_json, signed_log1p, window_embedding, write_json, write_table)

try:
    from xgboost import XGBClassifier
    HAS_XGB = True
except Exception:  # pragma: no cover
    from sklearn.ensemble import HistGradientBoostingClassifier
    HAS_XGB = False

POOLS = ("encoder", "train", "val", "test")
CAMPAIGN_SPLITS = ("train", "val", "test")
ENCODER_ROWS_PER_CLASS = 25000
N_JOBS = int(os.environ.get("RAG_N_JOBS", "-1"))
# Precursor probe most often observed before each attack family (sub-string of the CICIoT2023 recon label)
KILL_CHAIN_PRECURSOR = {"DDoS": "PINGSWEEP", "DoS": "OSSCAN", "Mirai": "PORTSCAN", "Spoofing": "HOSTDISCOVERY",
                        "BruteForce": "PORTSCAN", "Web": "VULNERABILITYSCAN"}


# ============================================================================ 1. full-dataset scan
def _read_csv(path: Path) -> pd.DataFrame:
    try:
        return pd.read_csv(path, engine="pyarrow")
    except Exception:
        return pd.read_csv(path, low_memory=False)


def scan_full_dataset(rng: np.random.Generator):
    """Stream every CSV once: exact audit counts over ALL rows + a uniform random sample per raw label
    (bottom-k random keys == reservoir sampling), capped at MAX_ROWS_PER_CLASS (benign x BENIGN_CAP_MULT)."""
    files = sorted(p for p in RAW_DIR.rglob("*.csv") if p.is_file())
    if not files:
        raise SystemExit(f"[error] No CSV files found under {RAW_DIR}. Put the CICIoT2023 CSV parts there.")
    signature = [[str(p.relative_to(RAW_DIR)).replace("\\", "/"), p.stat().st_size] for p in files]
    cache_npz, cache_js = INTERIM_DIR / "sample_pool.npz", INTERIM_DIR / "scan_cache.json"
    if cache_npz.exists() and cache_js.exists() and os.environ.get("RAG_RESCAN", "0") != "1":
        meta = read_json(cache_js)
        if meta.get("signature") == signature and meta.get("cap") == MAX_ROWS_PER_CLASS:
            d = np.load(cache_npz, allow_pickle=False)
            print(f"  using cached sample ({len(d['labels']):,} rows) of {meta['total_rows']:,} scanned rows "
                  f"- set RAG_RESCAN=1 to rescan")
            return d["X"], d["labels"].astype(object), meta

    feat_cols, label_col = None, None
    res_X, res_k = {}, {}
    class_counts, per_file = {}, {}
    n_null = n_inf = total = 0
    t0 = time.time()
    for fi, path in enumerate(files, 1):
        ts = time.time()
        df = _read_csv(path)
        lc = next((c for c in df.columns if str(c).strip().lower() == "label"), None)
        if lc is None:
            print(f"  [warn] {path.name}: no `label` column - skipped")
            continue
        if feat_cols is None:
            label_col = lc
            feat_cols = [c for c in df.columns if c != lc]
        missing = [c for c in feat_cols if c not in df.columns]
        if missing:
            print(f"  [warn] {path.name}: missing {len(missing)} feature columns - skipped")
            continue
        labels = df[lc].astype(str).str.strip().to_numpy()
        X = df[feat_cols].to_numpy(dtype=np.float32, copy=True)
        n_null += int(df[feat_cols].isna().to_numpy().sum()) + int(df[lc].isna().sum())
        del df
        bad = ~np.isfinite(X)
        if bad.any():
            n_inf += int(np.isinf(X).sum())
            X[bad] = 0.0
        total += len(labels)
        per_file[signature[fi - 1][0]] = int(len(labels))
        uniq, inv = np.unique(labels, return_inverse=True)
        order = np.argsort(inv, kind="stable")
        bounds = np.searchsorted(inv[order], np.arange(len(uniq) + 1))
        for li, lab in enumerate(uniq):
            idx = order[bounds[li]:bounds[li + 1]]
            class_counts[lab] = class_counts.get(lab, 0) + len(idx)
            cap = MAX_ROWS_PER_CLASS * (BENIGN_CAP_MULT if map_family(lab) == "Benign" else 1)
            keys = rng.random(len(idx))
            if lab in res_X:
                Xc = np.concatenate([res_X[lab], X[idx]])
                kc = np.concatenate([res_k[lab], keys])
            else:
                Xc, kc = X[idx], keys
            if len(kc) > cap:
                keep = np.argpartition(kc, cap - 1)[:cap]
                Xc, kc = Xc[keep], kc[keep]
            res_X[lab], res_k[lab] = np.ascontiguousarray(Xc), kc
        print(f"  [{fi:>3}/{len(files)}] {path.name[:48]:<48} {len(labels):>9,} rows  ({time.time() - ts:4.1f}s)  "
              f"total {total:,}", flush=True)
    if feat_cols is None:
        raise SystemExit("[error] No readable CSV with a `label` column was found.")
    labs = sorted(res_X)
    Xs = np.concatenate([res_X[l] for l in labs]).astype(np.float32)
    ls = np.concatenate([np.full(len(res_X[l]), l, dtype=object) for l in labs])
    meta = dict(signature=signature, cap=MAX_ROWS_PER_CLASS, total_rows=int(total), feature_names=feat_cols,
                label_column=label_col, null_values=int(n_null), infinite_values=int(n_inf),
                class_counts={k: int(class_counts[k]) for k in sorted(class_counts, key=lambda k: -class_counts[k])},
                per_file=per_file, scan_seconds=round(time.time() - t0, 1))
    np.savez(cache_npz, X=Xs, labels=ls.astype("U48"))
    write_json(meta, cache_js)
    print(f"  scanned {total:,} rows in {len(per_file)} files ({time.time() - t0:.0f}s); sample={len(ls):,} rows")
    return Xs, ls, meta


# ============================================================================ 2. disjoint row pools
class RowPools:
    """Rows of every raw label are shuffled and partitioned into DISJOINT pools:
    encoder (trains the per-flow encoder) | train | val | test (campaign splits). No row is shared."""

    def __init__(self, labels: np.ndarray, rng: np.random.Generator):
        self.pools, self.ptr, self.by_family = {}, {}, {}
        self.wraps = {s: 0 for s in POOLS}
        rest = 1.0 - ENCODER_POOL_FRACTION
        fr = [ENCODER_POOL_FRACTION] + [rest * f for f in SPLIT_FRACTIONS]
        uniq, inv = np.unique(labels, return_inverse=True)
        order = np.argsort(inv, kind="stable")
        bounds = np.searchsorted(inv[order], np.arange(len(uniq) + 1))
        for li, lab in enumerate(uniq):
            idx = order[bounds[li]:bounds[li + 1]].copy()
            rng.shuffle(idx)
            cuts = np.round(np.cumsum(fr) * len(idx)).astype(int)
            parts = np.split(idx, cuts[:-1])
            fam = map_family(lab)
            for s, p in zip(POOLS, parts):
                if len(p):
                    self.pools[(lab, s)] = p
                    self.ptr[(lab, s)] = 0
                    self.by_family.setdefault((fam, s), []).append(lab)

    def labels_for(self, family: str, split: str) -> list:
        return self.by_family.get((family, split), [])

    def rows(self, label: str, split: str) -> np.ndarray:
        return self.pools.get((label, split), np.empty(0, dtype=np.int64))

    def draw(self, label: str, split: str, n: int) -> np.ndarray:
        pool = self.pools[(label, split)]
        p = self.ptr[(label, split)]
        take = np.take(pool, np.arange(p, p + n), mode="wrap")
        if p + n > len(pool):
            self.wraps[split] += 1
        self.ptr[(label, split)] = (p + n) % len(pool)
        return take


# ============================================================================ 3. campaign synthesis
def synthesize_campaigns(pools: RowPools, rng: np.random.Generator):
    """Benign baseline -> Recon/probe escalation -> attack burst, plus benign-only sessions and decoy scans."""
    n_tr = int(round(N_CAMPAIGNS * SPLIT_FRACTIONS[0]))
    n_va = int(round(N_CAMPAIGNS * SPLIT_FRACTIONS[1]))
    camp_rows, rows = [], []
    for cid in range(N_CAMPAIGNS):
        split = "train" if cid < n_tr else ("val" if cid < n_tr + n_va else "test")
        benign_labels = pools.labels_for("Benign", split)
        recon_labels = pools.labels_for("Recon", split)
        if not benign_labels:
            raise SystemExit(f"[error] No Benign rows available for the {split} split.")
        avail_burst = [f for f in BURST_FAMILIES if pools.labels_for(f, split)]
        r = rng.random()
        ctype = "attack" if r < 0.70 else ("benign" if r < 0.90 else "decoy")
        if not recon_labels and ctype != "benign":
            ctype = "attack_no_recon" if avail_burst else "benign"
        if ctype.startswith("attack") and not avail_burst:
            ctype = "benign"

        benign_lab = benign_labels[int(rng.integers(len(benign_labels)))]
        b_len = int(rng.integers(20, 41))
        seg_labels, seg_phase = [benign_lab] * b_len, ["BENIGN"] * b_len
        recon_lab, attack_lab, fam, onset, recon_start = "", "", "Benign", -1, -1
        if ctype.startswith("attack"):
            fam = avail_burst[int(rng.integers(len(avail_burst)))]
        if ctype in ("attack", "decoy"):
            pref = [l for l in recon_labels if KILL_CHAIN_PRECURSOR.get(fam, "#") in l.upper().replace("-", "")]
            if ctype == "attack" and pref and rng.random() < 0.70:
                recon_lab = pref[int(rng.integers(len(pref)))]
            else:
                recon_lab = recon_labels[int(rng.integers(len(recon_labels)))]
            r_len = int(rng.integers(4, 13))
            recon_start = len(seg_labels)
            p0 = rng.uniform(0.25, 0.5)
            for j in range(r_len):
                p = p0 + (1.0 - p0) * (j + 1) / r_len
                seg_labels.append(recon_lab if (rng.random() < p or j == r_len - 1) else benign_lab)
                seg_phase.append("ESCALATION")
        if ctype.startswith("attack"):
            fam_labels = pools.labels_for(fam, split)
            attack_lab = fam_labels[int(rng.integers(len(fam_labels)))]
            a_len = int(rng.integers(8, 21))
            onset = len(seg_labels)
            seg_labels += [attack_lab] * a_len
            seg_phase += ["ATTACK"] * a_len
        elif ctype == "decoy":
            fam = "Recon"
            tail = int(rng.integers(8, 21))
            seg_labels += [benign_lab] * tail
            seg_phase += ["COOLDOWN"] * tail
        else:
            tail = int(rng.integers(12, 33))
            seg_labels += [benign_lab] * tail
            seg_phase += ["BENIGN"] * tail

        seg_labels = np.array(seg_labels, dtype=object)
        row_idx = np.empty(len(seg_labels), dtype=np.int64)
        for lab in np.unique(seg_labels):
            m = seg_labels == lab
            row_idx[m] = pools.draw(lab, split, int(m.sum()))
        for t in range(len(seg_labels)):
            rows.append((cid, t, int(row_idx[t]), seg_phase[t], seg_labels[t]))
        camp_rows.append(dict(campaign_id=cid, split=split, campaign_type=ctype, campaign_family=fam,
                              benign_label=benign_lab, recon_label=recon_lab, attack_label=attack_lab,
                              recon_start=recon_start, onset=onset, length=len(seg_labels)))
    camps = pd.DataFrame(camp_rows)
    rows = pd.DataFrame(rows, columns=["campaign_id", "t", "row_idx", "phase", "raw_label"])
    rows["split"] = camps.set_index("campaign_id").loc[rows["campaign_id"], "split"].to_numpy()
    camps["stream_start"] = np.concatenate([[0], np.cumsum(camps["length"].to_numpy())[:-1]])
    return camps, rows


# ============================================================================ 4. per-flow traffic encoder
def train_encoder(X_s, labels, pools: RowPools, scaler, rng):
    """Gradient-boosted per-flow classifier over 12 encoder classes (7 families + 5 probe sub-types),
    trained ONLY on the encoder pool; evaluated on test-pool rows."""
    enc_lab = np.array([encoder_class(l) for l in labels], dtype=object)
    classes = sorted(set(enc_lab))
    cidx = {c: i for i, c in enumerate(classes)}

    def collect(pool_name, per_class):
        out = []
        for c in classes:
            idx = np.concatenate([pools.rows(l, pool_name) for l in np.unique(labels[enc_lab == c])] or
                                 [np.empty(0, dtype=np.int64)])
            if len(idx) > per_class:
                idx = rng.choice(idx, per_class, replace=False)
            out.append(idx)
        return np.concatenate(out).astype(np.int64)

    tr_idx = collect("encoder", ENCODER_ROWS_PER_CLASS)
    te_idx = collect("test", 3000)
    Xtr = scaler.transform(signed_log1p(X_s[tr_idx].astype(np.float64))).astype(np.float32)
    ytr = np.array([cidx[c] for c in enc_lab[tr_idx]])
    if HAS_XGB:
        model = XGBClassifier(n_estimators=150, max_depth=8, learning_rate=0.2, subsample=0.9,
                              colsample_bytree=0.8, tree_method="hist", n_jobs=N_JOBS, random_state=SEED)
        backend = "XGBoost"
    else:
        model = HistGradientBoostingClassifier(max_iter=250, learning_rate=0.15, random_state=SEED)
        backend = "HistGradientBoosting (xgboost not installed)"
    model.fit(Xtr, ytr)
    Xte = scaler.transform(signed_log1p(X_s[te_idx].astype(np.float64))).astype(np.float32)
    yte = np.array([cidx[c] for c in enc_lab[te_idx]])
    pred = model.predict(Xte).astype(int)
    rep = classification_report(yte, pred, labels=list(range(len(classes))), target_names=classes,
                                output_dict=True, zero_division=0)
    report = dict(backend=backend, classes=classes, train_rows=int(len(tr_idx)), test_rows=int(len(te_idx)),
                  accuracy=float(accuracy_score(yte, pred)), macro_f1=float(f1_score(yte, pred, average="macro")),
                  per_class={c: {k: float(rep[c][k]) for k in ("precision", "recall", "f1-score", "support")}
                             for c in classes})
    return model, classes, report


# ============================================================================ 5. causal windows
def build_windows(Pr, rows, camps, split, pre_onset_only, recon_idx, benign_idx):
    """Window ending at t uses steps t-SEQ_LEN+1..t only (causal). Target: attack onset within (t, t+H]."""
    E_list, P_list, meta = [], [], []
    cset = camps[camps["split"] == split]
    grp = rows.groupby("campaign_id").indices
    phase_arr, label_arr = rows["phase"].to_numpy(), rows["raw_label"].to_numpy()
    for c in cset.itertuples(index=False):
        idx = grp[c.campaign_id]
        Pc = Pr[idx]
        L = len(Pc)
        if L < SEQ_LEN:
            continue
        W = sliding_window_view(Pc, (SEQ_LEN, Pc.shape[1]))[:, 0]
        ts = np.arange(SEQ_LEN - 1, L)
        onset = int(c.onset)
        if onset >= 0:
            sto = onset - ts
            y = ((sto >= 1) & (sto <= HORIZON)).astype(np.int8)
            eval_mask = ts < onset
        else:
            sto = np.full(len(ts), -1)
            y = np.zeros(len(ts), dtype=np.int8)
            eval_mask = np.ones(len(ts), dtype=bool)
        keep = eval_mask if pre_onset_only else np.ones(len(ts), dtype=bool)
        Wk = np.ascontiguousarray(W[keep], dtype=np.float32)
        P_list.append(Wk)
        E_list.append(window_embedding(Wk, recon_idx, benign_idx))
        phases, labs = phase_arr[idx][ts], label_arr[idx][ts]
        for k in np.flatnonzero(keep):
            meta.append((c.campaign_id, int(ts[k]), phases[k], labs[k], map_family(labs[k]), int(y[k]),
                         int(sto[k]), bool(eval_mask[k]), c.campaign_type, c.campaign_family,
                         int(c.stream_start + ts[k])))
    meta = pd.DataFrame(meta, columns=["campaign_id", "t", "phase", "current_label", "current_family", "y_onset",
                                       "steps_to_onset", "eval_mask", "campaign_type", "campaign_family",
                                       "global_step"])
    return np.concatenate(E_list), np.concatenate(P_list), meta


def main():
    t_start = time.time()
    ensure_dirs()
    rng = np.random.default_rng(SEED)

    print(f"[1/7] Scanning the FULL dataset under data/raw (cap {MAX_ROWS_PER_CLASS:,} rows/class) ...")
    X_s, lab_s, scan = scan_full_dataset(rng)
    feat_cols = scan["feature_names"]
    fam_of = {lab: map_family(lab) for lab in scan["class_counts"]}
    unmapped = [l for l, f in fam_of.items() if f == "Unmapped"]
    if unmapped:
        print(f"  [warn] unmapped labels ignored: {unmapped}")
    fam_counts = {}
    for lab, cnt in scan["class_counts"].items():
        fam_counts[fam_of[lab]] = fam_counts.get(fam_of[lab], 0) + cnt
    print(f"  full dataset: {scan['total_rows']:,} rows | {len(scan['per_file'])} files | "
          f"{len(scan['class_counts'])} classes | nulls={scan['null_values']} inf={scan['infinite_values']}")

    print("[2/7] Disjoint row pools (encoder | train | val | test) + chronological campaigns ...")
    keep = np.array([fam_of.get(l, "Unmapped") != "Unmapped" for l in lab_s])
    X_s, lab_s = X_s[keep], lab_s[keep]
    pools = RowPools(lab_s, rng)
    camps, rows = synthesize_campaigns(pools, rng)
    print(f"  campaigns={len(camps):,} rows used={len(rows):,} types={camps['campaign_type'].value_counts().to_dict()}")

    print("[3/7] StandardScaler fitted on TRAIN-campaign rows only (after the split) ...")
    tr_rows = rows.loc[rows["split"] == "train", "row_idx"].to_numpy()
    scaler = StandardScaler().fit(signed_log1p(X_s[tr_rows].astype(np.float64)))

    print("[4/7] Training the per-flow traffic encoder on the disjoint encoder pool ...")
    t_enc = time.time()
    encoder, enc_classes, enc_report = train_encoder(X_s, lab_s, pools, scaler, rng)
    recon_idx = [i for i, c in enumerate(enc_classes) if map_family(c) == "Recon"]
    benign_idx = [i for i, c in enumerate(enc_classes) if c == "Benign"]
    print(f"  {enc_report['backend']}: {len(enc_classes)} classes, accuracy={enc_report['accuracy']:.4f}, "
          f"macro-F1={enc_report['macro_f1']:.4f} on {enc_report['test_rows']:,} held-out test-pool flows "
          f"({time.time() - t_enc:.0f}s)")
    joblib.dump({"scaler": scaler, "feature_names": feat_cols, "transform": "signed_log1p"},
                MODELS_DIR / "scaler.joblib")
    joblib.dump({"model": encoder, "classes": enc_classes, "recon_idx": recon_idx, "benign_idx": benign_idx},
                MODELS_DIR / "traffic_encoder.joblib")
    write_json(enc_report, RESULTS_DIR / "encoder_report.json")

    Z = scaler.transform(signed_log1p(X_s[rows["row_idx"].to_numpy()].astype(np.float64))).astype(np.float32)
    Pr = encoder.predict_proba(Z).astype(np.float32)
    del Z

    print(f"[5/7] Causal windows (seq_len={SEQ_LEN}, horizon={HORIZON}) -> semantic trajectory embeddings ...")
    Etr, Ptr, mtr = build_windows(Pr, rows, camps, "train", True, recon_idx, benign_idx)
    Eva, Pva, mva = build_windows(Pr, rows, camps, "val", True, recon_idx, benign_idx)
    Ete, Pte, mte = build_windows(Pr, rows, camps, "test", False, recon_idx, benign_idx)
    assert np.all(np.diff(mte["global_step"].to_numpy()) > 0), "test stream must be chronological"
    print(f"  train={len(Etr):,} (pos={int(mtr.y_onset.sum()):,})  val={len(Eva):,} (pos={int(mva.y_onset.sum()):,})"
          f"  test stream={len(Ete):,} (eval={int(mte.eval_mask.sum()):,}, "
          f"pos={int(mte.y_onset[mte.eval_mask].sum()):,})  dim={Etr.shape[1]}")

    print("[6/7] Indexing pre-attack trajectories + MITRE ATT&CK metadata into FAISS ...")
    index = VectorIndex(Etr.shape[1])
    index.add(Etr)
    index.save(MODELS_DIR / "faiss_index.bin")
    kb = mtr.drop(columns=["eval_mask"]).copy()
    kb.insert(0, "kb_id", np.arange(len(kb)))
    for col in ("technique_id", "technique", "tactic", "mitigation_id", "mitigation"):
        kb["mitre_" + col] = kb["campaign_family"].map(lambda f: MITRE.get(f, MITRE["Benign"])[col])
    kb_path = write_table(kb, MODELS_DIR / "kb_metadata.parquet")
    print(f"  backend={index.backend}  vectors={index.ntotal:,}  meta={kb_path.name}")

    print("[7/7] Saving processed splits + dataset audit ...")

    def pack(meta, P):
        last = P[:, -1, :]
        return dict(y=meta["y_onset"].to_numpy(np.int8), eval_mask=meta["eval_mask"].to_numpy(bool),
                    campaign_id=meta["campaign_id"].to_numpy(np.int32), t=meta["t"].to_numpy(np.int32),
                    steps_to_onset=meta["steps_to_onset"].to_numpy(np.int32),
                    global_step=meta["global_step"].to_numpy(np.int64),
                    phase=meta["phase"].to_numpy().astype("U12"),
                    current_label=meta["current_label"].to_numpy().astype("U48"),
                    campaign_family=meta["campaign_family"].to_numpy().astype("U12"),
                    campaign_type=meta["campaign_type"].to_numpy().astype("U16"),
                    enc_top_class=np.array(enc_classes, dtype="U48")[last.argmax(1)],
                    enc_top_prob=last.max(1).astype(np.float32),
                    enc_recon_prob=last[:, recon_idx].sum(1).astype(np.float32) if recon_idx
                    else np.zeros(len(last), np.float32),
                    encoder_classes=np.array(enc_classes, dtype="U48"),
                    feature_names=np.array(feat_cols, dtype="U48"))
    np.savez_compressed(PROC_DIR / "test_stream.npz", X=Ete, P=Pte, **pack(mte, Pte))
    np.savez_compressed(PROC_DIR / "train_windows.npz", X=Etr, **pack(mtr, Ptr))
    np.savez_compressed(PROC_DIR / "val_windows.npz", X=Eva, **pack(mva, Pva))
    camps.to_csv(PROC_DIR / "campaigns.csv", index=False)

    sampled_counts = pd.Series(lab_s).value_counts()
    split_tbl = {}
    for s, m in (("train", mtr), ("val", mva), ("test", mte)):
        cs = camps[camps.split == s]
        ev = m[m.eval_mask]
        split_tbl[s] = dict(campaigns=int(len(cs)), rows=int(cs["length"].sum()),
                            attack_campaigns=int(cs.campaign_type.str.startswith("attack").sum()),
                            benign_campaigns=int((cs.campaign_type == "benign").sum()),
                            decoy_campaigns=int((cs.campaign_type == "decoy").sum()),
                            windows_total=int(len(m)), forecast_windows=int(len(ev)),
                            positive_windows=int(ev.y_onset.sum()),
                            positive_rate=float(ev.y_onset.mean()) if len(ev) else 0.0,
                            family_mix=cs.campaign_family.value_counts().to_dict())
    fsz = list(scan["per_file"].values())
    audit = {
        "dataset": "CICIoT2023 (complete local copy)",
        "files": scan["per_file"],
        "n_files": len(scan["per_file"]),
        "rows_per_file": dict(min=int(min(fsz)), max=int(max(fsz)), mean=float(np.mean(fsz))),
        "total_rows": int(scan["total_rows"]),
        "n_features": len(feat_cols),
        "feature_names": feat_cols,
        "label_column": scan["label_column"],
        "null_values": int(scan["null_values"]),
        "infinite_values": int(scan["infinite_values"]),
        "n_classes": len(scan["class_counts"]),
        "class_counts": scan["class_counts"],
        "class_to_family": fam_of,
        "family_counts": {f: int(fam_counts[f]) for f in FAMILIES + ["Unmapped"] if fam_counts.get(f)},
        "unmapped_labels": unmapped,
        "sampling": {
            "method": "single streaming pass over every CSV; uniform random sample per raw label "
                      "(bottom-k random keys = reservoir sampling)",
            "cap_per_class": MAX_ROWS_PER_CLASS, "benign_cap": MAX_ROWS_PER_CLASS * BENIGN_CAP_MULT,
            "sampled_rows": int(len(lab_s)),
            "sampled_class_counts": {k: int(v) for k, v in sampled_counts.items()},
            "classes_fully_kept": int(sum(1 for k, v in sampled_counts.items()
                                          if v >= scan["class_counts"].get(k, 0))),
            "scan_seconds": scan.get("scan_seconds"),
        },
        "pools": {"fractions": {"encoder": ENCODER_POOL_FRACTION,
                                **{s: round((1 - ENCODER_POOL_FRACTION) * f, 4)
                                   for s, f in zip(CAMPAIGN_SPLITS, SPLIT_FRACTIONS)}},
                  "wraparounds": pools.wraps},
        "encoder": {k: enc_report[k] for k in ("backend", "classes", "train_rows", "test_rows", "accuracy",
                                               "macro_f1")},
        "campaigns": {
            "n_campaigns": int(len(camps)), "rows_used": int(len(rows)),
            "type_counts": camps.campaign_type.value_counts().to_dict(),
            "mean_length": float(camps["length"].mean()),
            "design": "Benign baseline (20-40 steps) -> Recon/probe escalation (4-12 steps, rising probe "
                      "intensity) -> attack burst (8-20 steps). 20% benign-only sessions, 10% decoy scans "
                      "that never escalate. Kill-chain prior: in 70% of attack campaigns the probe technique "
                      "matches the follow-on family (e.g. HostDiscovery->Spoofing, VulnerabilityScan->Web).",
            "kill_chain_precursor": KILL_CHAIN_PRECURSOR,
        },
        "split": {"method": "chronological by campaign, 70/15/15, disjoint row pools per split (plus a separate "
                            "encoder pool); StandardScaler fitted on train rows only after the split",
                  **split_tbl},
        "config": dict(seed=SEED, seq_len=SEQ_LEN, horizon=HORIZON, top_k=TOP_K, alpha=ALPHA, aci_gamma=ACI_GAMMA,
                       transform="signed log1p + StandardScaler -> traffic encoder probabilities",
                       embedding="semantic trajectory embedding (encoder probability sequence + probe-intensity "
                                 "trend features)",
                       vector_dim=int(Etr.shape[1]), index_backend=index.backend, kb_vectors=int(index.ntotal),
                       n_campaigns=N_CAMPAIGNS),
        "leakage_controls": [
            "Every sampled flow belongs to exactly one pool (encoder/train/val/test) - no record reuse across them.",
            "The traffic encoder is trained only on the encoder pool, never on campaign rows.",
            "Campaigns are split chronologically (first 70% train, next 15% validation, last 15% test).",
            "StandardScaler is fitted on training rows only, after the split.",
            "Windows are causal: the window ending at t uses only steps t-9..t; the label looks at t+1..t+3.",
            "Knowledge base contains training windows only; validation is used only for conformal calibration.",
        ],
        "runtime_seconds": round(time.time() - t_start, 1),
    }
    write_json(audit, RESULTS_DIR / "dataset_audit.json")
    print(f"Done in {time.time() - t_start:.1f}s -> results/dataset_audit.json")


if __name__ == "__main__":
    main()
'''

PROJECT_FILES['src/rag_forecaster.py'] = r'''
"""STEP 2 - Retrieval-Augmented attack-onset forecaster with Adaptive Conformal alarms, benchmarked against
XGBoost and Random Forest on the identical chronological test split.

Inputs : models/faiss_index.bin (semantic trajectory embeddings), models/kb_metadata.parquet,
         data/processed/{train,val}_windows.npz,
         data/processed/test_stream.npz, data/processed/campaigns.csv
Outputs: results/model_comparison.csv, results/test_stream_predictions.csv, results/lead_times.csv,
         results/rag_config.json, models/xgboost_onset.joblib, models/random_forest_onset.joblib
"""
from __future__ import annotations

import json
import os
import sys
import time
import urllib.request
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (average_precision_score, f1_score, precision_score, recall_score,
                             roc_auc_score)
from sklearn.preprocessing import LabelEncoder

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import (ACI_GAMMA, ALPHA, BURST_FAMILIES, FAMILIES, HORIZON, MITRE, MODELS_DIR, PROC_DIR,  # noqa
                    RESULTS_DIR, SEED, SEQ_LEN, TOP_K, VectorIndex, conformal_threshold, ensure_dirs,
                    read_table, write_json)

try:
    from xgboost import XGBClassifier
    HAS_XGB = True
except Exception:  # pragma: no cover
    from sklearn.ensemble import HistGradientBoostingClassifier
    HAS_XGB = False

OLLAMA_URL = os.environ.get("OLLAMA_URL", "http://localhost:11434")
OLLAMA_MODEL = os.environ.get("OLLAMA_MODEL", "llama3.2")
OLLAMA_MAX_CALLS = int(os.environ.get("OLLAMA_MAX_CALLS", "40"))
DISABLE_LLM = os.environ.get("RAG_DISABLE_LLM", "0") == "1"
N_JOBS = int(os.environ.get("RAG_N_JOBS", "-1"))
HYBRID_NAME = "RAG-Hybrid (Boosting + Retrieved Evidence, Adaptive Conformal)"


# ============================================================================ data
def load_npz(name):
    d = np.load(PROC_DIR / name, allow_pickle=False)
    return {k: d[k] for k in d.files}


def flat(X):
    return np.ascontiguousarray(X.reshape(len(X), -1), dtype=np.float32)


# ============================================================================ RAG core
class RAGForecaster:
    def __init__(self, index: VectorIndex, kb: pd.DataFrame, k: int = TOP_K):
        self.index, self.kb, self.k = index, kb, k
        self.kb_y = kb["y_onset"].to_numpy(np.float64)
        self.kb_sto = kb["steps_to_onset"].to_numpy(np.float64)
        self.fam_names = FAMILIES
        fam_to_code = {f: i for i, f in enumerate(FAMILIES)}
        self.kb_fam = kb["campaign_family"].map(fam_to_code).fillna(0).to_numpy(np.int64)
        self.kb_is_attack = kb["campaign_family"].isin(BURST_FAMILIES).to_numpy()

    def retrieve(self, vectors):
        return self.index.search(vectors, self.k)

    def score(self, D, I):
        """Distance-weighted onset risk, family vote and ETA from the Top-K precedents."""
        w = 1.0 / (D.astype(np.float64) + 1e-6)
        w = w / w.sum(axis=1, keepdims=True)
        y_nb = self.kb_y[I]
        risk = (w * y_nb).sum(axis=1)

        fam_nb = self.kb_fam[I]
        pos_mask = y_nb > 0
        att_mask = self.kb_is_attack[I]
        # vote among positive precedents; else among attack-campaign precedents; else all precedents
        use = np.where(pos_mask.any(1, keepdims=True), pos_mask,
                       np.where(att_mask.any(1, keepdims=True), att_mask, np.ones_like(pos_mask)))
        votes = np.zeros((len(I), len(self.fam_names)))
        rows = np.repeat(np.arange(len(I)), I.shape[1])
        np.add.at(votes, (rows, fam_nb.ravel()), (w * use).ravel())
        fam_pred = np.array(self.fam_names, dtype=object)[votes.argmax(1)]
        fam_conf = votes.max(1) / np.maximum(votes.sum(1), 1e-12)

        sto_nb = self.kb_sto[I]
        wp = w * pos_mask
        eta = np.where(wp.sum(1) > 0, (wp * sto_nb).sum(1) / np.maximum(wp.sum(1), 1e-12), np.nan)
        n_pos = pos_mask.sum(1)
        return risk, fam_pred, fam_conf, eta, n_pos


def retrieval_evidence(D, I, kb_y, kb_sto):
    """Retrieved-precedent evidence used as extra features by the RAG-Hybrid model."""
    w = 1.0 / (D.astype(np.float64) + 1e-6)
    w = w / w.sum(1, keepdims=True)
    y = kb_y[I]
    s = kb_sto[I]
    near = ((s >= 1) & (s <= 2 * HORIZON)).astype(np.float64)
    return np.stack([(w * y).sum(1), y.mean(1), (w * near).sum(1), D.mean(1), D[:, 0], y[:, :3].mean(1)],
                    axis=1).astype(np.float32)


def leave_campaign_out_search(index, X, campaigns, k, extra=40):
    """Top-K for KB members themselves, excluding neighbours from the same campaign (prevents self-leakage)."""
    D, I = index.search(X, k + extra)
    keep = campaigns[I] != campaigns[:, None]
    Dn = np.empty((len(X), k), dtype=np.float32)
    In = np.empty((len(X), k), dtype=np.int64)
    for r in range(len(X)):
        sel = np.flatnonzero(keep[r])[:k]
        if len(sel) < k:                                  # extremely rare: pad with farthest available
            sel = np.concatenate([sel, np.full(k - len(sel), sel[-1] if len(sel) else 0)])
        Dn[r], In[r] = D[r, sel], I[r, sel]
    return Dn, In


def adaptive_conformal(scores, y, eval_mask, cal_sorted, alpha=ALPHA, gamma=ACI_GAMMA, delay=HORIZON):
    """Adaptive Conformal Inference (Gibbs & Candes, 2021) with delayed feedback.
    The true label of the window at stream step i is only known at step i+H; when a revealed window was a
    true negative, alpha_t <- alpha_t + gamma * (alpha - 1[false alarm])."""
    n = len(scores)
    thr = np.empty(n)
    alpha_hist = np.empty(n)
    alarm = np.zeros(n, dtype=bool)
    a_t = alpha
    for i in range(n):
        j = i - delay
        if j >= 0 and eval_mask[j] and y[j] == 0:
            a_t = float(np.clip(a_t + gamma * (alpha - float(alarm[j])), 1e-3, 0.5))
        thr[i] = conformal_threshold(cal_sorted, a_t)
        alpha_hist[i] = a_t
        alarm[i] = scores[i] > thr[i]
    return alarm, thr, alpha_hist


# ============================================================================ evaluation
def lead_times(model_name, alarm, test, camps):
    recs = []
    cid_arr, t_arr = test["campaign_id"], test["t"]
    att = camps[(camps.split == "test") & camps.campaign_type.str.startswith("attack")]
    for c in att.itertuples(index=False):
        start = c.recon_start if c.recon_start >= 0 else c.onset - HORIZON
        m = (cid_arr == c.campaign_id) & (t_arr >= start) & (t_arr < c.onset)
        hits = t_arr[m & alarm]
        first = int(hits.min()) if len(hits) else -1
        recs.append(dict(model=model_name, campaign_id=int(c.campaign_id), family=c.campaign_family,
                         recon_start=int(c.recon_start), onset=int(c.onset), first_alarm_t=first,
                         lead_time=(int(c.onset) - first) if first >= 0 else np.nan, detected=first >= 0))
    return pd.DataFrame(recs)


def metrics_row(name, y, score, alarm, fam_pred, fam_true, lt: pd.DataFrame, thr_desc, latency_ms):
    pos = y == 1
    neg = ~pos
    tp = pos & alarm                      # family accuracy is measured on correctly raised alarms
    fam_acc = float((fam_pred[tp] == fam_true[tp]).mean()) if tp.any() else float("nan")
    return {
        "Model": name,
        "Precision": precision_score(y, alarm, zero_division=0),
        "Recall": recall_score(y, alarm, zero_division=0),
        "F1": f1_score(y, alarm, zero_division=0),
        "ROC_AUC": roc_auc_score(y, score) if len(np.unique(y)) > 1 else float("nan"),
        "PR_AUC": average_precision_score(y, score) if pos.any() else float("nan"),
        "FPR": float(alarm[neg].mean()) if neg.any() else float("nan"),
        "Alpha_Target": ALPHA,
        "Threshold": thr_desc,
        "Early_Warning_Rate": float(lt["detected"].mean()) if len(lt) else float("nan"),
        "Mean_Lead_Time_Steps": float(lt["lead_time"].mean()) if lt["detected"].any() else float("nan"),
        "Median_Lead_Time_Steps": float(lt["lead_time"].median()) if lt["detected"].any() else float("nan"),
        "Family_Accuracy": fam_acc,
        "Latency_ms_per_window": latency_ms,
        "Test_Windows": int(len(y)),
        "Test_Positives": int(pos.sum()),
    }


# ============================================================================ explanations
def ollama_model():
    if DISABLE_LLM:
        return None
    try:
        with urllib.request.urlopen(OLLAMA_URL + "/api/tags", timeout=1.5) as r:
            tags = json.loads(r.read().decode("utf-8"))
        names = [m.get("name", "") for m in tags.get("models", [])]
        if not names:
            return None
        for n in names:
            if n == OLLAMA_MODEL or n.split(":")[0] == OLLAMA_MODEL.split(":")[0]:
                return n
        return names[0]
    except Exception:
        return None


def ollama_generate(model, prompt, timeout=90):
    body = json.dumps({"model": model, "prompt": prompt, "stream": False,
                       "options": {"temperature": 0.1, "num_predict": 180}}).encode("utf-8")
    req = urllib.request.Request(OLLAMA_URL + "/api/generate", data=body,
                                 headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return json.loads(r.read().decode("utf-8")).get("response", "").strip()


def severity(risk, thr, alarm):
    if alarm and risk >= 0.8:
        return "CRITICAL"
    if alarm:
        return "HIGH"
    if np.isfinite(thr) and risk > 0.5 * thr and risk > 0:
        return "ELEVATED"
    return "LOW"


def template_explanation(r):
    return (f"Encoder reads the latest flow as {r['enc_top_class']} (p={r['enc_top_prob']:.2f}, probe intensity "
            f"{r['enc_recon_prob']:.2f}). " + _template_core(r))


def _template_core(r):
    fam = r["pred_family"]
    mt = MITRE.get(fam, MITRE["Benign"])
    prec = (f"nearest precedent KB#{r['p1_kb_id']} (training campaign {r['p1_campaign']}, "
            f"{r['p1_family']}, distance {r['p1_dist']:.2f}"
            + (f", onset {int(r['p1_steps_to_onset'])} step(s) later)" if r["p1_steps_to_onset"] > 0 else ")"))
    if r["rag_alarm"]:
        eta = f"~{r['eta_steps']:.1f} step(s)" if np.isfinite(r["eta_steps"]) else f"<= {HORIZON} steps"
        return (f"[{r['severity']}] Onset risk {r['rag_risk']:.2f} exceeds the adaptive conformal threshold "
                f"{r['aci_threshold']:.2f} (alpha_t={r['alpha_t']:.3f}). {int(r['n_pos_precedents'])}/{TOP_K} "
                f"retrieved pre-attack trajectories escalated within {HORIZON} steps; {prec}. "
                f"Forecast: {fam} attack in {eta}. MITRE ATT&CK {mt['technique_id']} - {mt['technique']} "
                f"({mt['tactic']}). Recommended action ({mt['mitigation_id']}): {mt['mitigation']}")
    if r["severity"] == "ELEVATED":
        return (f"[ELEVATED] Risk {r['rag_risk']:.2f} is below the alarm threshold {r['aci_threshold']:.2f} but "
                f"{int(r['n_pos_precedents'])}/{TOP_K} precedents preceded an attack; {prec}. Keep watching "
                f"the source for probe activity.")
    return (f"[LOW] Traffic matches baseline precedents (risk {r['rag_risk']:.2f} < threshold "
            f"{r['aci_threshold']:.2f}); {prec}. No action required.")


def llm_prompt(r):
    fam = r["pred_family"]
    mt = MITRE.get(fam, MITRE["Benign"])
    return (
        "You are a SOC analyst. Write a concise triage note (max 90 words, 3 sentences) using ONLY the facts "
        "below. Do not invent IPs, hosts or numbers.\n"
        f"- Forecast horizon: {HORIZON} steps; window length {SEQ_LEN} steps\n"
        f"- Onset risk: {r['rag_risk']:.2f}; adaptive conformal threshold: {r['aci_threshold']:.2f}\n"
        f"- Traffic encoder reading of the latest flow: {r['enc_top_class']} (p={r['enc_top_prob']:.2f})\n"
        f"- {int(r['n_pos_precedents'])} of {TOP_K} retrieved historical windows escalated to an attack\n"
        f"- Top precedents: 1) {r['p1_family']} d={r['p1_dist']:.2f}; 2) {r['p2_family']} d={r['p2_dist']:.2f}; "
        f"3) {r['p3_family']} d={r['p3_dist']:.2f}\n"
        f"- Predicted family: {fam}; MITRE {mt['technique_id']} {mt['technique']} ({mt['tactic']})\n"
        f"- Mitigation {mt['mitigation_id']}: {mt['mitigation']}\n"
    )


# ============================================================================ main
def main():
    t0 = time.time()
    ensure_dirs()
    rng_seed = SEED
    print("[1/6] Loading knowledge base and splits ...")
    index = VectorIndex.load(MODELS_DIR / "faiss_index.bin")
    kb = read_table(MODELS_DIR / "kb_metadata.parquet")
    tr, va, te = load_npz("train_windows.npz"), load_npz("val_windows.npz"), load_npz("test_stream.npz")
    camps = pd.read_csv(PROC_DIR / "campaigns.csv")
    Xtr, Xva, Xte = flat(tr["X"]), flat(va["X"]), flat(te["X"])
    ytr, yva, yte = tr["y"].astype(int), va["y"].astype(int), te["y"].astype(int)
    ev = te["eval_mask"]
    print(f"  KB={index.ntotal:,} vectors ({index.backend})  val={len(Xva):,}  test stream={len(Xte):,}")

    # ------------------------------------------------------------------ RAG
    print(f"[2/6] RAG retrieval (Top-{TOP_K}) for validation + test windows ...")
    rag = RAGForecaster(index, kb)
    Dva, Iva = rag.retrieve(Xva)
    risk_va = rag.score(Dva, Iva)[0]
    t1 = time.time()
    Dte, Ite = rag.retrieve(Xte)
    risk_te, fam_te, famconf_te, eta_te, npos_te = rag.score(Dte, Ite)
    rag_lat = (time.time() - t1) * 1000 / len(Xte)

    cal_sorted = np.sort(risk_va[yva == 0])
    static_thr = conformal_threshold(cal_sorted, ALPHA)
    alarm_aci, thr_aci, alpha_hist = adaptive_conformal(risk_te, yte, ev, cal_sorted)
    alarm_static = risk_te > static_thr
    print(f"  static conformal threshold={static_thr:.3f}  ACI final alpha={alpha_hist[-1]:.4f}  "
          f"latency={rag_lat:.2f} ms/window")

    # ------------------------------------------------------------------ baselines
    print("[3/6] Training XGBoost and Random Forest on the identical training embeddings ...")
    n_pos, n_neg = int(ytr.sum()), int((ytr == 0).sum())
    if HAS_XGB:
        xgb = XGBClassifier(n_estimators=300, max_depth=6, learning_rate=0.08, subsample=0.8,
                            colsample_bytree=0.5, tree_method="hist", n_jobs=N_JOBS, random_state=rng_seed,
                            scale_pos_weight=n_neg / max(n_pos, 1), eval_metric="logloss")
        xgb_name = "XGBoost"
    else:
        xgb = HistGradientBoostingClassifier(max_iter=300, learning_rate=0.08, class_weight="balanced",
                                             random_state=rng_seed)
        xgb_name = "XGBoost (fallback: HistGradientBoosting)"
    xgb.fit(Xtr, ytr)
    rf = RandomForestClassifier(n_estimators=200, min_samples_leaf=2, max_features="sqrt",
                                class_weight="balanced_subsample", n_jobs=N_JOBS, random_state=rng_seed)
    rf.fit(Xtr, ytr)

    # family heads trained on positive (pre-onset) training windows
    fam_tr = tr["campaign_family"][ytr == 1]
    le = LabelEncoder().fit(fam_tr)
    if HAS_XGB:
        xgb_fam = XGBClassifier(n_estimators=200, max_depth=5, learning_rate=0.1, tree_method="hist",
                                n_jobs=N_JOBS, random_state=rng_seed)
    else:
        xgb_fam = HistGradientBoostingClassifier(max_iter=200, random_state=rng_seed)
    if len(le.classes_) > 1:
        xgb_fam.fit(Xtr[ytr == 1], le.transform(fam_tr))
    rf_fam = RandomForestClassifier(n_estimators=200, n_jobs=N_JOBS, random_state=rng_seed)
    rf_fam.fit(Xtr[ytr == 1], fam_tr)

    def predict_baseline(model, fam_model, is_xgb):
        p_va = model.predict_proba(Xva)[:, 1]
        thr = conformal_threshold(np.sort(p_va[yva == 0]), ALPHA)
        s = time.time()
        p_te = model.predict_proba(Xte)[:, 1]
        lat = (time.time() - s) * 1000 / len(Xte)
        if is_xgb:
            fam = (le.inverse_transform(fam_model.predict(Xte).astype(int)) if len(le.classes_) > 1
                   else np.full(len(Xte), le.classes_[0]))
        else:
            fam = fam_model.predict(Xte)
        alarm = p_te > thr
        fam = np.where(alarm, fam, "Benign")
        return p_te, alarm, thr, fam.astype(object), lat

    # ---------------------------------------------------------- RAG-Hybrid: boosting over embedding + evidence
    print("  training RAG-Hybrid (gradient boosting over embedding + retrieved-precedent evidence) ...")
    kb_y = kb["y_onset"].to_numpy(np.float64)
    kb_sto = kb["steps_to_onset"].to_numpy(np.float64)
    Dtr_l, Itr_l = leave_campaign_out_search(index, Xtr, tr["campaign_id"], TOP_K)
    Htr = np.hstack([Xtr, retrieval_evidence(Dtr_l, Itr_l, kb_y, kb_sto)])
    Hva = np.hstack([Xva, retrieval_evidence(Dva, Iva, kb_y, kb_sto)])
    Hte = np.hstack([Xte, retrieval_evidence(Dte, Ite, kb_y, kb_sto)])
    if HAS_XGB:
        hyb = XGBClassifier(n_estimators=300, max_depth=6, learning_rate=0.08, subsample=0.8,
                            colsample_bytree=0.6, tree_method="hist", n_jobs=N_JOBS, random_state=rng_seed,
                            scale_pos_weight=n_neg / max(n_pos, 1), eval_metric="logloss")
    else:
        hyb = HistGradientBoostingClassifier(max_iter=300, learning_rate=0.08, class_weight="balanced",
                                             random_state=rng_seed)
    hyb.fit(Htr, ytr)
    hyb_cal = np.sort(hyb.predict_proba(Hva)[:, 1][yva == 0])
    s_h = time.time()
    p_hyb = hyb.predict_proba(Hte)[:, 1]
    lat_hyb = rag_lat + (time.time() - s_h) * 1000 / len(Hte)
    a_hyb, thr_hyb, alpha_hyb = adaptive_conformal(p_hyb, yte, ev, hyb_cal)
    fam_hyb = np.where(a_hyb, fam_te, "Benign").astype(object)
    joblib.dump(hyb, MODELS_DIR / "rag_hybrid.joblib")

    p_xgb, a_xgb, thr_xgb, fam_xgb, lat_xgb = predict_baseline(xgb, xgb_fam, True)
    p_rf, a_rf, thr_rf, fam_rf, lat_rf = predict_baseline(rf, rf_fam, False)
    joblib.dump(xgb, MODELS_DIR / "xgboost_onset.joblib")
    joblib.dump(rf, MODELS_DIR / "random_forest_onset.joblib")

    # ------------------------------------------------------------------ metrics
    print("[4/6] Computing metrics on the identical test split (pre-onset forecasting windows) ...")
    fam_true = te["campaign_family"]
    fam_rag = np.where(alarm_aci, fam_te, "Benign").astype(object)
    fam_rag_static = np.where(alarm_static, fam_te, "Benign").astype(object)
    lt_tables, rows = [], []
    for name, score, alarm, fam, thr_desc, lat in [
        ("RAG-Forecaster (Adaptive Conformal)", risk_te, alarm_aci, fam_rag,
         f"adaptive ({thr_aci[ev].min():.3f}-{thr_aci[ev].max():.3f})", rag_lat),
        ("RAG-Forecaster (Static Conformal)", risk_te, alarm_static, fam_rag_static, f"{static_thr:.3f}", rag_lat),
        (HYBRID_NAME, p_hyb, a_hyb, fam_hyb, f"adaptive ({thr_hyb[ev].min():.3f}-{thr_hyb[ev].max():.3f})",
         lat_hyb),
        (xgb_name, p_xgb, a_xgb, fam_xgb, f"{thr_xgb:.3f}", lat_xgb),
        ("Random Forest", p_rf, a_rf, fam_rf, f"{thr_rf:.3f}", lat_rf),
    ]:
        lt = lead_times(name, alarm, te, camps)
        lt_tables.append(lt)
        rows.append(metrics_row(name, yte[ev], score[ev], alarm[ev], fam[ev], fam_true[ev], lt, thr_desc, lat))
    comp = pd.DataFrame(rows)
    num_cols = comp.select_dtypes(include=[np.number]).columns
    comp[num_cols] = comp[num_cols].round(4)
    comp.to_csv(RESULTS_DIR / "model_comparison.csv", index=False)
    pd.concat(lt_tables, ignore_index=True).to_csv(RESULTS_DIR / "lead_times.csv", index=False)
    with pd.option_context("display.width", 200, "display.max_columns", 20):
        print(comp[["Model", "Precision", "Recall", "F1", "ROC_AUC", "PR_AUC", "FPR", "Early_Warning_Rate",
                    "Mean_Lead_Time_Steps", "Family_Accuracy"]].to_string(index=False))

    # ------------------------------------------------------------------ predictions + triage
    print("[5/6] Writing step-by-step predictions and RAG triage explanations ...")
    kb_cols = kb.set_index("kb_id")
    pred = pd.DataFrame({
        "stream_idx": np.arange(len(Xte)),
        "global_step": te["global_step"],
        "campaign_id": te["campaign_id"],
        "t": te["t"],
        "phase": te["phase"],
        "current_label": te["current_label"],
        "campaign_family": te["campaign_family"],
        "campaign_type": te["campaign_type"],
        "steps_to_onset": te["steps_to_onset"],
        "enc_top_class": te["enc_top_class"],
        "enc_top_prob": np.round(te["enc_top_prob"], 4),
        "enc_recon_prob": np.round(te["enc_recon_prob"], 4),
        "y_onset_within_H": yte,
        "eval_mask": ev,
        "rag_risk": risk_te.round(5),
        "aci_threshold": thr_aci.round(5),
        "alpha_t": alpha_hist.round(5),
        "static_threshold": round(static_thr, 5),
        "rag_alarm": alarm_aci,
        "pred_family": np.where(alarm_aci, fam_te, np.where(risk_te > 0, fam_te, "Benign")),
        "family_confidence": famconf_te.round(4),
        "eta_steps": np.round(eta_te, 3),
        "n_pos_precedents": npos_te,
        "hybrid_prob": p_hyb.round(5), "hybrid_threshold": thr_hyb.round(5), "hybrid_alarm": a_hyb,
        "xgb_prob": p_xgb.round(5), "xgb_threshold": round(thr_xgb, 5), "xgb_alarm": a_xgb,
        "rf_prob": p_rf.round(5), "rf_threshold": round(thr_rf, 5), "rf_alarm": a_rf,
    })
    for r in range(3):
        ids = Ite[:, r]
        sub = kb_cols.loc[ids]
        pred[f"p{r + 1}_kb_id"] = ids
        pred[f"p{r + 1}_campaign"] = sub["campaign_id"].to_numpy()
        pred[f"p{r + 1}_family"] = sub["campaign_family"].to_numpy()
        pred[f"p{r + 1}_label"] = sub["current_label"].to_numpy()
        pred[f"p{r + 1}_dist"] = Dte[:, r].round(4)
        pred[f"p{r + 1}_steps_to_onset"] = sub["steps_to_onset"].to_numpy()
        pred[f"p{r + 1}_y"] = sub["y_onset"].to_numpy()
    for col in ("technique_id", "technique", "tactic", "mitigation_id", "mitigation"):
        pred["mitre_" + col] = pred["pred_family"].map(lambda f: MITRE.get(f, MITRE["Benign"])[col])
    pred["severity"] = [severity(r, t, a) for r, t, a in zip(risk_te, thr_aci, alarm_aci)]
    pred["triage_explanation"] = pred.apply(template_explanation, axis=1)
    pred["explanation_source"] = "template"

    llm = ollama_model()
    n_llm = 0
    if llm:
        first_alarm = pred[pred.rag_alarm].groupby("campaign_id").head(1).index[:OLLAMA_MAX_CALLS]
        print(f"  Ollama model '{llm}' detected -> generating {len(first_alarm)} LLM triage notes ...")
        for i in first_alarm:
            try:
                txt = ollama_generate(llm, llm_prompt(pred.loc[i]))
                if txt:
                    pred.at[i, "triage_explanation"] = txt
                    pred.at[i, "explanation_source"] = f"ollama:{llm}"
                    n_llm += 1
            except Exception as exc:
                print(f"  [warn] Ollama call failed ({type(exc).__name__}); keeping grounded template.")
                break
    else:
        print("  Ollama not reachable -> deterministic grounded templates used (fully offline).")
    pred.to_csv(RESULTS_DIR / "test_stream_predictions.csv", index=False)

    print("[6/6] Saving run configuration ...")
    write_json({
        "top_k": TOP_K, "seq_len": SEQ_LEN, "horizon": HORIZON, "alpha": ALPHA, "aci_gamma": ACI_GAMMA,
        "distance_weighting": "w_i = 1/(d_i + 1e-6), normalised over Top-K",
        "representation": "semantic trajectory embedding shared by RAG, XGBoost and Random Forest",
        "index_backend": index.backend, "kb_vectors": int(index.ntotal), "vector_dim": int(Xtr.shape[1]),
        "calibration_negatives": int(len(cal_sorted)), "static_conformal_threshold": static_thr,
        "aci_final_alpha": float(alpha_hist[-1]), "aci_threshold_min": float(thr_aci.min()),
        "aci_threshold_max": float(thr_aci.max()),
        "xgb_threshold": thr_xgb, "rf_threshold": thr_rf, "xgb_backend": xgb_name,
        "hybrid_name": HYBRID_NAME, "hybrid_features": "embedding + 6 retrieved-precedent evidence features "
        "(weighted risk, positive share, near-onset share, mean/min distance, top-3 positive share); "
        "training rows retrieve with same-campaign neighbours excluded",
        "hybrid_threshold_min": float(thr_hyb.min()), "hybrid_threshold_max": float(thr_hyb.max()),
        "llm_model": llm or "none (grounded template)", "llm_explanations": n_llm,
        "runtime_seconds": round(time.time() - t0, 1),
    }, RESULTS_DIR / "rag_config.json")
    print(f"Done in {time.time() - t0:.1f}s -> results/model_comparison.csv")


if __name__ == "__main__":
    main()
'''

PROJECT_FILES['app/streamlit_app.py'] = r'''
"""Executive SOC dashboard for RAG-based network attack onset forecasting (CICIoT2023).

Run:  streamlit run app/streamlit_app.py
Reads only the artefacts written by src/build_knowledge_base.py and src/rag_forecaster.py.
"""
from __future__ import annotations

import inspect
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st
from sklearn.metrics import precision_recall_curve, roc_curve

ROOT = Path(__file__).resolve().parents[1]
RES = ROOT / "results"

st.set_page_config(page_title="RAG Attack Forecasting SOC", page_icon="🛡️", layout="wide")

# fixed categorical order (identity follows the model, never its rank)
MODEL_COLORS = {
    "RAG-Forecaster (Adaptive Conformal)": "#257de0",
    "XGBoost": "#f47230",
    "Random Forest": "#00b894",
    "RAG-Forecaster (Static Conformal)": "#f2a600",
    "RAG-Hybrid": "#6a4ce2",
}
CRITICAL = "#dc3c3d"
WARNING = "#fbb315"
MUTED = "#8a8a8a"
WINDOW = 150  # steps visible in the live replay chart


def _wide(fn) -> dict:
    """Full-width kwargs: `use_container_width=True` where supported, `width="stretch"` on newer Streamlit."""
    try:
        params = inspect.signature(fn).parameters
    except (TypeError, ValueError):
        return {"use_container_width": True}
    w = params.get("width")
    if w is not None and isinstance(w.default, str):
        return {"width": "stretch"}
    return {"use_container_width": True} if "use_container_width" in params else {}


W_CHART, W_TABLE, W_BTN, W_GV = _wide(st.plotly_chart), _wide(st.dataframe), _wide(st.button), _wide(st.graphviz_chart)


def show_chart(fig):
    st.plotly_chart(fig, **W_CHART)


def model_color(name: str) -> str:
    for k, v in MODEL_COLORS.items():
        if name.startswith(k):
            return v
    return "#6a4ce2"


def style(fig: go.Figure, height: int = 380) -> go.Figure:
    fig.update_layout(height=height, margin=dict(l=10, r=10, t=40, b=10), template="plotly_white",
                      legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="left", x=0),
                      hovermode="x unified")
    fig.update_xaxes(showgrid=False)
    fig.update_yaxes(gridcolor="rgba(128,128,128,0.15)")
    return fig


# ============================================================================ data
@st.cache_data(show_spinner=False)
def load_artifacts():
    need = ["test_stream_predictions.csv", "model_comparison.csv", "dataset_audit.json", "lead_times.csv",
            "rag_config.json"]
    missing = [n for n in need if not (RES / n).exists()]
    if missing:
        return None, missing
    preds = pd.read_csv(RES / "test_stream_predictions.csv")
    comp = pd.read_csv(RES / "model_comparison.csv")
    lead = pd.read_csv(RES / "lead_times.csv")
    with open(RES / "dataset_audit.json", encoding="utf-8") as f:
        audit = json.load(f)
    with open(RES / "rag_config.json", encoding="utf-8") as f:
        cfg = json.load(f)
    enc = None
    if (RES / "encoder_report.json").exists():
        with open(RES / "encoder_report.json", encoding="utf-8") as f:
            enc = json.load(f)
    return dict(preds=preds, comp=comp, lead=lead, audit=audit, cfg=cfg, enc=enc), []


data, missing = load_artifacts()
if data is None:
    st.error("Missing pipeline outputs: " + ", ".join(missing) + ". Run `python setup_and_run.py` first.")
    st.stop()

P, COMP, LEAD, AUDIT, CFG, ENC = (data["preds"], data["comp"], data["lead"], data["audit"], data["cfg"],
                                  data["enc"])
N = len(P)
RAG_NAME = "RAG-Forecaster (Adaptive Conformal)"
rag_row = COMP[COMP["Model"] == RAG_NAME].iloc[0]
XGB_NAME = next(m for m in COMP["Model"] if m.startswith("XGBoost"))
HYB_NAME = next((m for m in COMP["Model"] if m.startswith("RAG-Hybrid")), None)
HAS_HYB = HYB_NAME is not None and "hybrid_prob" in P.columns

ss = st.session_state
ss.setdefault("ptr", 0)
ss.setdefault("running", False)
ss.setdefault("speed", 1)

# ============================================================================ header
st.title("🛡️ RAG Network Attack Onset Forecasting — SOC Console")
sampled = AUDIT.get("sampling", {}).get("sampled_rows")
st.caption(f"CICIoT2023 · {AUDIT['total_rows']:,} flows scanned in {AUDIT['n_files']} files"
           + (f" ({sampled:,} sampled)" if sampled else "") + f" · {AUDIT['campaigns']['n_campaigns']:,} chronological "
           f"campaigns · window={CFG['seq_len']} steps · horizon H={CFG['horizon']} · Top-K={CFG['top_k']} "
           f"precedents ({CFG['index_backend']}) · α={CFG['alpha']} · explanations: {CFG['llm_model']}")

kpi_models = [m for m in COMP["Model"] if m.startswith("RAG")] + [m for m in COMP["Model"] if not m.startswith("RAG")]
kpi_default = kpi_models.index(HYB_NAME) if HAS_HYB else 0
kpi_name = st.selectbox("KPI model", kpi_models, index=kpi_default)
kr = COMP[COMP["Model"] == kpi_name].iloc[0]
k = st.columns(6)
k[0].metric("Recall (onset ≤ H)", f"{kr['Recall']:.1%}")
k[1].metric("Precision", f"{kr['Precision']:.1%}")
k[2].metric("F1", f"{kr['F1']:.3f}")
k[3].metric("False-alarm rate", f"{kr['FPR']:.2%}", delta=f"target ≤ {CFG['alpha']:.0%}", delta_color="off")
k[4].metric("Early-warning rate", f"{kr['Early_Warning_Rate']:.1%}")
k[5].metric("Mean lead time", f"{kr['Mean_Lead_Time_Steps']:.2f} steps")

tab1, tab2, tab3, tab4 = st.tabs(["📡 Live RAG Telemetry Replay", "⏱️ Attack Onset & Lead Time",
                                  "📊 RAG vs XGBoost & Random Forest", "🏗️ Architecture & Dataset Audit"])


# ============================================================================ TAB 1 - replay
def phase_segments(df: pd.DataFrame, phase: str):
    m = (df["phase"] == phase).to_numpy()
    x = df["stream_idx"].to_numpy()
    segs, start = [], None
    for i, flag in enumerate(m):
        if flag and start is None:
            start = x[i]
        if start is not None and (not flag or i == len(m) - 1):
            end = x[i] if flag else x[i - 1]
            segs.append((start, end))
            start = None
    return segs


def render_replay():
    if ss.running:
        ss.ptr = min(ss.ptr + int(ss.speed), N - 1)
        if ss.ptr >= N - 1:
            ss.running = False
    i = int(ss.ptr)
    row = P.iloc[i]
    view = P.iloc[max(0, i - WINDOW + 1): i + 1]

    st.progress((i + 1) / N, text=f"Stream step {i + 1:,} / {N:,} · campaign {int(row['campaign_id'])} · "
                                  f"t={int(row['t'])} · {'▶ replaying' if ss.running else '⏸ paused'}")
    m = st.columns(6)
    alarm = bool(row["rag_alarm"])
    m[0].metric("Onset risk", f"{row['rag_risk']:.3f}", delta=f"{row['rag_risk'] - row['aci_threshold']:+.3f} vs thr",
                delta_color="inverse")
    m[1].metric("Adaptive threshold", f"{row['aci_threshold']:.3f}", delta=f"α_t={row['alpha_t']:.3f}",
                delta_color="off")
    m[2].metric("Status", "🔴 ALERT" if alarm else "🟢 Normal")
    m[3].metric("Forecast family", row["pred_family"] if alarm else "—")
    eta = row["eta_steps"]
    m[4].metric("ETA to onset", f"{eta:.1f} steps" if alarm and pd.notna(eta) else "—")
    m[5].metric("Ground-truth phase", str(row["phase"]))

    fig = go.Figure()
    for s, e in phase_segments(view, "ESCALATION"):
        fig.add_vrect(x0=s - 0.5, x1=e + 0.5, fillcolor=WARNING, opacity=0.12, line_width=0)
    for s, e in phase_segments(view, "ATTACK"):
        fig.add_vrect(x0=s - 0.5, x1=e + 0.5, fillcolor=CRITICAL, opacity=0.12, line_width=0)
    fig.add_trace(go.Scatter(x=view["stream_idx"], y=view["rag_risk"], name="RAG onset risk",
                             line=dict(color=MODEL_COLORS[RAG_NAME], width=2)))
    fig.add_trace(go.Scatter(x=view["stream_idx"], y=view["aci_threshold"], name="Adaptive conformal threshold",
                             line=dict(color=MUTED, width=2, dash="dash")))
    al = view[view["rag_alarm"]]
    fig.add_trace(go.Scatter(x=al["stream_idx"], y=al["rag_risk"], mode="markers", name="Alarm",
                             marker=dict(color=CRITICAL, size=8, line=dict(color="white", width=2))))
    fig.update_yaxes(range=[-0.02, 1.05], title="risk")
    fig.update_xaxes(title="stream step (amber = probe escalation, red = attack burst)")
    show_chart(style(fig, 360))

    with st.container(border=True):
        sev_icon = {"CRITICAL": "🟥", "HIGH": "🟧", "ELEVATED": "🟨", "LOW": "🟩"}.get(row["severity"], "⬜")
        st.markdown(f"#### {sev_icon} RAG Analyst Triage Card — {row['severity']}")
        c1, c2 = st.columns([3, 2])
        with c1:
            st.markdown(row["triage_explanation"])
            enc_txt = (f" · encoder: {row['enc_top_class']} (p={row['enc_top_prob']:.2f})"
                       if "enc_top_class" in row.index else "")
            st.caption(f"Explanation source: {row['explanation_source']} · ground-truth traffic: "
                       f"{row['current_label']}{enc_txt}")
            prec = pd.DataFrame([{
                "Rank": r,
                "KB id": int(row[f"p{r}_kb_id"]),
                "Train campaign": int(row[f"p{r}_campaign"]),
                "Campaign family": row[f"p{r}_family"],
                "Observed label": row[f"p{r}_label"],
                "L2 distance": float(row[f"p{r}_dist"]),
                "Onset within H": "yes" if int(row[f"p{r}_y"]) == 1 else "no",
                "Steps to onset": int(row[f"p{r}_steps_to_onset"]) if int(row[f"p{r}_steps_to_onset"]) > 0 else None,
            } for r in (1, 2, 3)])
            st.dataframe(prec, hide_index=True, **W_TABLE)
        with c2:
            st.markdown("**MITRE ATT&CK context**")
            st.markdown(f"- **Technique:** {row['mitre_technique_id']} — {row['mitre_technique']}\n"
                        f"- **Tactic:** {row['mitre_tactic']}\n"
                        f"- **Mitigation ({row['mitre_mitigation_id']}):** {row['mitre_mitigation']}")
            st.markdown("**Other models at this step**")
            if HAS_HYB:
                st.markdown(f"- RAG-Hybrid p={row['hybrid_prob']:.3f} (thr {row['hybrid_threshold']:.3f}) → "
                            f"{'ALERT' if row['hybrid_alarm'] else 'normal'}")
            st.markdown(f"- XGBoost p={row['xgb_prob']:.3f} → {'ALERT' if row['xgb_alarm'] else 'normal'}\n"
                        f"- Random Forest p={row['rf_prob']:.3f} → {'ALERT' if row['rf_alarm'] else 'normal'}")


with tab1:
    b = st.columns([1, 1, 1, 3])
    if b[0].button("▶ Start", **W_BTN):
        ss.running = True
    if b[1].button("⏸ Pause", **W_BTN):
        ss.running = False
    if b[2].button("⟲ Reset", **W_BTN):
        ss.running = False
        ss.ptr = 0
    ss.speed = b[3].radio("Replay speed", [1, 5, 10], index=[1, 5, 10].index(int(ss.speed)), horizontal=True,
                          format_func=lambda v: f"{v}x")
    jump = st.slider("Jump to stream step", 0, N - 1, int(ss.ptr))
    if jump != int(ss.ptr) and not ss.running:
        ss.ptr = int(jump)

    if hasattr(st, "fragment"):
        st.fragment(run_every=1.0 if ss.running else None)(render_replay)()
    else:  # older Streamlit: rerun loop
        render_replay()
        if ss.running:
            time.sleep(1.0)
            st.rerun()

# ============================================================================ TAB 2 - lead time
with tab2:
    st.subheader("Attack onset forecasting & lead time")
    st.caption("Lead time = attack onset step − first alarm raised during the probe-escalation phase. "
               "Alarms during the benign baseline count as false alarms, not early warnings.")
    att_ids = sorted(LEAD["campaign_id"].unique().tolist())
    c1, c2 = st.columns([1, 3])
    with c1:
        fam_filter = st.selectbox("Attack family", ["All"] + sorted(LEAD["family"].unique().tolist()))
        ids = att_ids if fam_filter == "All" else sorted(
            LEAD.loc[LEAD["family"] == fam_filter, "campaign_id"].unique().tolist())
        cid = st.selectbox("Test campaign", ids)
        info = LEAD[(LEAD["campaign_id"] == cid)].set_index("model")
        st.dataframe(info[["first_alarm_t", "lead_time", "detected"]].rename(
            columns={"first_alarm_t": "first alarm t", "lead_time": "lead (steps)"}), **W_TABLE)
    with c2:
        cp = P[P["campaign_id"] == cid]
        rs, on = int(info["recon_start"].iloc[0]), int(info["onset"].iloc[0])
        fig = go.Figure()
        fig.add_vrect(x0=rs - 0.5, x1=on - 0.5, fillcolor=WARNING, opacity=0.12, line_width=0)
        fig.add_vrect(x0=on - 0.5, x1=cp["t"].max() + 0.5, fillcolor=CRITICAL, opacity=0.10, line_width=0)
        fig.add_vline(x=on, line=dict(color=CRITICAL, width=2), annotation_text="attack onset")
        fig.add_trace(go.Scatter(x=cp["t"], y=cp["rag_risk"], name="RAG risk",
                                 line=dict(color=MODEL_COLORS[RAG_NAME], width=2)))
        fig.add_trace(go.Scatter(x=cp["t"], y=cp["aci_threshold"], name="RAG adaptive threshold",
                                 line=dict(color=MODEL_COLORS[RAG_NAME], width=2, dash="dot")))
        if HAS_HYB:
            fig.add_trace(go.Scatter(x=cp["t"], y=cp["hybrid_prob"], name="RAG-Hybrid p",
                                     line=dict(color=MODEL_COLORS["RAG-Hybrid"], width=2)))
        fig.add_trace(go.Scatter(x=cp["t"], y=cp["xgb_prob"], name="XGBoost p",
                                 line=dict(color=MODEL_COLORS["XGBoost"], width=2)))
        fig.add_trace(go.Scatter(x=cp["t"], y=cp["rf_prob"], name="Random Forest p",
                                 line=dict(color=MODEL_COLORS["Random Forest"], width=2)))
        fig.update_layout(title=f"Campaign {cid} — {info['family'].iloc[0]} (probe escalation from t={rs})")
        fig.update_xaxes(title="step within campaign")
        fig.update_yaxes(title="risk / probability", range=[-0.02, 1.05])
        show_chart(style(fig, 400))

    st.markdown("##### Early-warning timeline across test campaigns (0 = attack onset)")
    main_models = [RAG_NAME] + ([HYB_NAME] if HAS_HYB else []) + [XGB_NAME, "Random Forest"]
    camps = LEAD[LEAD["model"] == RAG_NAME].sort_values(["family", "campaign_id"]).head(40)
    fig = go.Figure()
    for j, c in enumerate(camps.itertuples(index=False)):
        fig.add_trace(go.Scatter(x=[-(c.onset - c.recon_start), 0], y=[f"C{c.campaign_id} {c.family}"] * 2,
                                 mode="lines", line=dict(color="rgba(140,140,140,0.35)", width=8),
                                 showlegend=(j == 0), name="probe-escalation window", hoverinfo="skip"))
    for mname in main_models:
        sub = LEAD[(LEAD["model"] == mname) & LEAD["campaign_id"].isin(camps["campaign_id"]) & LEAD["detected"]]
        sub = sub.set_index("campaign_id").loc[[c for c in camps["campaign_id"] if c in set(sub["campaign_id"])]]
        fig.add_trace(go.Scatter(x=-sub["lead_time"], y=[f"C{i} {f}" for i, f in zip(sub.index, sub["family"])],
                                 mode="markers", name=mname,
                                 marker=dict(size=9, color=model_color(mname), line=dict(color="white", width=2))))
    fig.add_vline(x=0, line=dict(color=CRITICAL, width=2))
    fig.update_xaxes(title="steps relative to attack onset")
    fig.update_layout(hovermode="closest")
    show_chart(style(fig, max(420, 16 * len(camps))))

    c3, c4 = st.columns(2)
    with c3:
        det = LEAD[LEAD["detected"] & LEAD["model"].isin(main_models)]
        fig = px.box(det, x="model", y="lead_time", color="model", points="all",
                     color_discrete_map={m: model_color(m) for m in main_models})
        fig.update_layout(title="Lead-time distribution (detected campaigns)", showlegend=False, hovermode="closest")
        fig.update_yaxes(title="lead time (steps)")
        show_chart(style(fig, 360))
    with c4:
        rate = (LEAD[LEAD["model"].isin(main_models)].groupby(["family", "model"])["detected"].mean()
                .reset_index())
        fig = px.bar(rate, x="family", y="detected", color="model", barmode="group",
                     color_discrete_map={m: model_color(m) for m in main_models})
        fig.update_layout(title="Early-warning rate by attack family", hovermode="closest")
        fig.update_yaxes(title="share of campaigns warned before onset", tickformat=".0%", range=[0, 1.05])
        show_chart(style(fig, 360))

# ============================================================================ TAB 3 - benchmark
with tab3:
    st.subheader("Benchmark on the identical chronological test split")
    ev = P[P["eval_mask"].astype(bool)]
    st.caption(f"{int(ev.shape[0]):,} pre-onset forecasting windows ({int(ev['y_onset_within_H'].sum()):,} positive: "
               f"onset within H={CFG['horizon']}). All thresholds calibrated on validation negatives at α={CFG['alpha']}.")
    show = COMP.copy()
    st.dataframe(show.round(4), hide_index=True, **W_TABLE)

    metrics = ["Precision", "Recall", "F1", "PR_AUC", "ROC_AUC", "Early_Warning_Rate", "Family_Accuracy"]
    long = COMP.melt(id_vars="Model", value_vars=metrics, var_name="Metric", value_name="Score")
    fig = px.bar(long, x="Metric", y="Score", color="Model", barmode="group",
                 color_discrete_map={m: model_color(m) for m in COMP["Model"]})
    fig.update_layout(title="Detection quality (higher is better)", hovermode="closest")
    fig.update_yaxes(range=[0, 1.05])
    show_chart(style(fig, 400))

    c1, c2, c3 = st.columns(3)
    y = ev["y_onset_within_H"].to_numpy()
    scores = {RAG_NAME: ev["rag_risk"].to_numpy(), XGB_NAME: ev["xgb_prob"].to_numpy(),
              "Random Forest": ev["rf_prob"].to_numpy()}
    if HAS_HYB:
        scores[HYB_NAME] = ev["hybrid_prob"].to_numpy()
    if len(np.unique(y)) > 1:
        with c1:
            fig = go.Figure()
            for name, s in scores.items():
                fpr, tpr, _ = roc_curve(y, s)
                fig.add_trace(go.Scatter(x=fpr, y=tpr, name=name, line=dict(color=model_color(name), width=2)))
            fig.add_vline(x=CFG["alpha"], line=dict(color=MUTED, dash="dash"), annotation_text="α budget")
            fig.update_layout(title="ROC", hovermode="closest")
            fig.update_xaxes(title="false-positive rate")
            fig.update_yaxes(title="true-positive rate")
            show_chart(style(fig, 360))
        with c2:
            fig = go.Figure()
            for name, s in scores.items():
                pr, rc, _ = precision_recall_curve(y, s)
                fig.add_trace(go.Scatter(x=rc, y=pr, name=name, line=dict(color=model_color(name), width=2)))
            fig.update_layout(title="Precision-Recall", hovermode="closest")
            fig.update_xaxes(title="recall")
            fig.update_yaxes(title="precision")
            show_chart(style(fig, 360))
    with c3:
        fig = px.bar(COMP, x="Model", y="FPR", color="Model",
                     color_discrete_map={m: model_color(m) for m in COMP["Model"]})
        fig.add_hline(y=CFG["alpha"], line=dict(color=CRITICAL, dash="dash"), annotation_text="α = 0.05")
        fig.update_layout(title="Realised false-alarm rate vs budget", showlegend=False, hovermode="closest")
        fig.update_xaxes(showticklabels=False, title="")
        show_chart(style(fig, 360))

    c4, c5 = st.columns(2)
    with c4:
        fig = go.Figure(go.Scatter(x=P["stream_idx"], y=P["alpha_t"], line=dict(color=MODEL_COLORS[RAG_NAME], width=2),
                                   name="α_t"))
        fig.add_hline(y=CFG["alpha"], line=dict(color=MUTED, dash="dash"), annotation_text="target α")
        fig.update_layout(title="Adaptive Conformal Inference: α_t over the test stream")
        fig.update_xaxes(title="stream step")
        show_chart(style(fig, 320))
    with c5:
        fig = px.bar(COMP, x="Model", y="Latency_ms_per_window", color="Model",
                     color_discrete_map={m: model_color(m) for m in COMP["Model"]})
        fig.update_layout(title="Inference latency (ms / window, CPU)", showlegend=False, hovermode="closest")
        fig.update_xaxes(showticklabels=False, title="")
        show_chart(style(fig, 320))

# ============================================================================ TAB 4 - architecture + audit
with tab4:
    st.subheader("RAG forecasting architecture")
    st.graphviz_chart(f"""
    digraph G {{
      rankdir=LR; node [shape=box, style="rounded,filled", fillcolor="#eef4fc", color="#257de0", fontname="Helvetica"];
      raw [label="CICIoT2023 shards\\n{AUDIT['n_files']} CSV · {AUDIT['total_rows']:,} flows\\n46 features · {AUDIT['n_classes']} classes"];
      camp [label="Campaign synthesis\\nBenign → Probe → Attack\\n{AUDIT['campaigns']['n_campaigns']:,} campaigns"];
      split [label="Chronological split\\n70 / 15 / 15\\n(disjoint row pools)"];
      scale [label="signed log1p +\\nStandardScaler (train only)"];
      enc [label="Per-flow traffic encoder\\n(disjoint encoder pool)\\n12 classes"];
      win [label="Causal windows -> semantic\\ntrajectory embedding\\nseq_len={CFG['seq_len']}, H={CFG['horizon']}"];
      hyb [label="RAG-Hybrid\\nboosting + retrieved evidence", fillcolor="#efeafc", color="#6a4ce2"];
      kb [label="FAISS knowledge base\\n{CFG['kb_vectors']:,} trajectories\\n+ MITRE ATT&CK metadata", fillcolor="#fff4e0", color="#f47230"];
      q [label="Live window query\\nTop-K={CFG['top_k']} precedents"];
      risk [label="Distance-weighted\\nonset risk + family vote"];
      aci [label="Adaptive Conformal\\nthreshold (α={CFG['alpha']})"];
      tri [label="RAG Analyst Triage\\n(Ollama or grounded template)", fillcolor="#e6f7f2", color="#00b894"];
      raw -> camp -> split -> scale -> enc -> win -> kb; win -> q; kb -> q -> risk -> aci -> tri; q -> hyb -> aci;
    }}""", **W_GV)

    st.subheader("CICIoT2023 dataset audit")
    a = st.columns(6)
    a[0].metric("CSV files", AUDIT["n_files"])
    a[1].metric("Flow records", f"{AUDIT['total_rows']:,}")
    a[2].metric("Features", AUDIT["n_features"])
    a[3].metric("Raw classes", AUDIT["n_classes"])
    a[4].metric("Null values", AUDIT["null_values"])
    a[5].metric("Campaigns", f"{AUDIT['campaigns']['n_campaigns']:,}")

    c1, c2 = st.columns([3, 2])
    with c1:
        cc = pd.DataFrame({"label": list(AUDIT["class_counts"].keys()), "rows": list(AUDIT["class_counts"].values())})
        cc["family"] = cc["label"].map(AUDIT["class_to_family"])
        cc = cc.sort_values("rows")
        fig = px.bar(cc, x="rows", y="label", orientation="h", color_discrete_sequence=["#257de0"],
                     hover_data=["family"], log_x=True)
        fig.update_layout(title="Rows per raw class (log scale)", hovermode="closest")
        fig.update_yaxes(title="")
        show_chart(style(fig, 760))
    with c2:
        fc = pd.DataFrame({"family": list(AUDIT["family_counts"].keys()),
                           "rows": list(AUDIT["family_counts"].values())}).sort_values("rows")
        fig = px.bar(fc, x="rows", y="family", orientation="h", color_discrete_sequence=["#257de0"], log_x=True)
        fig.update_layout(title="Rows per macro-family (log scale)", hovermode="closest")
        fig.update_yaxes(title="")
        show_chart(style(fig, 340))
        st.markdown("**Rows per file**")
        st.dataframe(pd.DataFrame({"file": list(AUDIT["files"].keys()), "rows": list(AUDIT["files"].values())}),
                     hide_index=True, **W_TABLE)

    if ENC:
        st.markdown(f"**Per-flow traffic encoder** ({ENC['backend']}) · accuracy {ENC['accuracy']:.4f} · "
                    f"macro-F1 {ENC['macro_f1']:.4f} on {ENC['test_rows']:,} held-out flows")
        ep = pd.DataFrame(ENC["per_class"]).T.reset_index().rename(columns={"index": "class"})
        st.dataframe(ep.round(4), hide_index=True, **W_TABLE)
    if "sampling" in AUDIT:
        smp = AUDIT["sampling"]
        st.markdown(f"**Sampling:** {smp['method']} · cap {smp['cap_per_class']:,}/class (benign "
                    f"{smp['benign_cap']:,}) · {smp['sampled_rows']:,} rows kept · {smp['classes_fully_kept']} "
                    f"classes kept in full")
    st.markdown("**Chronological split**")
    sp = pd.DataFrame({s: {k2: v for k2, v in AUDIT["split"][s].items() if k2 != "family_mix"}
                       for s in ("train", "val", "test")}).T.astype(float).round(4)
    st.dataframe(sp, **W_TABLE)
    st.markdown("**Leakage controls**")
    st.markdown("\n".join(f"- {x}" for x in AUDIT["leakage_controls"]))
    with st.expander("Raw dataset_audit.json"):
        st.json(AUDIT)
'''

PROJECT_FILES['app/requirements.txt'] = r'''
# Streamlit Community Cloud dependencies for the dashboard only (it reads the precomputed results/ files)
streamlit>=1.37
pandas>=2.0
numpy>=1.24
plotly>=5.18
scikit-learn>=1.3
'''

PROJECT_FILES['generate_report.py'] = r'''
"""STEP 3 - Generate MTech_Project_Report.docx populated with the actual numbers produced by the pipeline.

Inputs : results/dataset_audit.json, results/model_comparison.csv, results/rag_config.json,
         results/lead_times.csv, results/test_stream_predictions.csv
Outputs: MTech_Project_Report.docx, results/figures/*.png
Edit the STUDENT block below if any detail changes.
"""
from __future__ import annotations

import json
import sys
from datetime import date
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from docx import Document  # noqa: E402
from docx.enum.section import WD_ORIENT  # noqa: E402,F401
from docx.enum.table import WD_TABLE_ALIGNMENT  # noqa: E402
from docx.enum.text import WD_ALIGN_PARAGRAPH, WD_BREAK  # noqa: E402
from docx.oxml import OxmlElement  # noqa: E402
from docx.oxml.ns import qn  # noqa: E402
from docx.shared import Cm, Pt, RGBColor  # noqa: E402

ROOT = Path(__file__).resolve().parent
RES = ROOT / "results"
FIG = RES / "figures"
OUT = ROOT / "MTech_Project_Report.docx"

STUDENT = {
    "title": "Retrieval-Augmented Real-Time Network Attack Onset Forecasting with Adaptive Conformal Alarms "
             "on the Complete CICIoT2023 Dataset",
    "name": "Madhu Priya K",
    "usn": "1BM25SCS08",
    "programme": "Master of Technology in Computer Science and Engineering",
    "guide": "Dr. Selva Kumar S",
    "guide_designation": "Professor and Head, Department of CSE",
    "department": "Department of Computer Science and Engineering",
    "college": "B.M.S. College of Engineering, Bengaluru",
    "year": "2026-2027",
}
COLORS = {"RAG-Forecaster (Adaptive Conformal)": "#257de0", "XGBoost": "#f47230", "Random Forest": "#00b894",
          "RAG-Forecaster (Static Conformal)": "#f2a600", "RAG-Hybrid": "#6a4ce2"}


def color_of(name):
    for k, v in COLORS.items():
        if name.startswith(k):
            return v
    return "#6a4ce2"


# ============================================================================ load
def load():
    need = ["dataset_audit.json", "model_comparison.csv", "rag_config.json", "lead_times.csv",
            "test_stream_predictions.csv"]
    miss = [n for n in need if not (RES / n).exists()]
    if miss:
        raise SystemExit(f"[error] Missing {miss}. Run src/build_knowledge_base.py and src/rag_forecaster.py first.")
    with open(RES / "dataset_audit.json", encoding="utf-8") as f:
        audit = json.load(f)
    with open(RES / "rag_config.json", encoding="utf-8") as f:
        cfg = json.load(f)
    enc = None
    if (RES / "encoder_report.json").exists():
        with open(RES / "encoder_report.json", encoding="utf-8") as f:
            enc = json.load(f)
    return (audit, pd.read_csv(RES / "model_comparison.csv"), cfg, pd.read_csv(RES / "lead_times.csv"),
            pd.read_csv(RES / "test_stream_predictions.csv"), enc)


# ============================================================================ figures
def _clean(ax):
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    ax.spines["left"].set_color("#999999")
    ax.spines["bottom"].set_color("#999999")
    ax.tick_params(colors="#444444", labelsize=8)
    ax.grid(axis="y", color="#e6e6e6", linewidth=0.8)
    ax.set_axisbelow(True)


def make_figures(audit, comp, lead, preds):
    FIG.mkdir(parents=True, exist_ok=True)
    figs = {}

    # 1. family distribution
    fc = pd.Series(audit["family_counts"]).sort_values()
    fig, ax = plt.subplots(figsize=(6.5, 3.0))
    ax.barh(fc.index, fc.values, color="#257de0", height=0.6)
    ax.set_xscale("log")
    ax.set_xlabel("flow records (log scale)", fontsize=8)
    for i, v in enumerate(fc.values):
        ax.text(v * 1.08, i, f"{v:,}", va="center", fontsize=7, color="#333333")
    _clean(ax)
    ax.grid(axis="x", color="#e6e6e6"); ax.grid(axis="y", visible=False)
    fig.tight_layout(); p = FIG / "fig_family_distribution.png"; fig.savefig(p, dpi=200); plt.close(fig)
    figs["family"] = p

    # 2. metrics comparison
    metrics = ["Precision", "Recall", "F1", "PR_AUC", "ROC_AUC", "Early_Warning_Rate"]
    fig, ax = plt.subplots(figsize=(6.5, 3.2))
    n = len(comp)
    w = 0.8 / n
    x = np.arange(len(metrics))
    for j, r in enumerate(comp.itertuples(index=False)):
        vals = [getattr(r, m) for m in metrics]
        ax.bar(x + (j - (n - 1) / 2) * w, vals, width=w * 0.92, color=color_of(r.Model), label=r.Model)
    ax.set_xticks(x); ax.set_xticklabels([m.replace("_", " ") for m in metrics], fontsize=8)
    ax.set_ylim(0, 1.05)
    ax.legend(fontsize=6.5, frameon=False, ncol=2, loc="upper left", bbox_to_anchor=(0, 1.22))
    _clean(ax)
    fig.tight_layout(); p = FIG / "fig_model_comparison.png"; fig.savefig(p, dpi=200); plt.close(fig)
    figs["comparison"] = p

    # 3. ROC / PR
    from sklearn.metrics import precision_recall_curve, roc_curve
    ev = preds[preds["eval_mask"].astype(bool)]
    y = ev["y_onset_within_H"].to_numpy()
    xgb_name = next(m for m in comp["Model"] if m.startswith("XGBoost"))
    scores = {"RAG-Forecaster (Adaptive Conformal)": ev["rag_risk"], xgb_name: ev["xgb_prob"],
              "Random Forest": ev["rf_prob"]}
    hyb_name = next((m for m in comp["Model"] if m.startswith("RAG-Hybrid")), None)
    if hyb_name and "hybrid_prob" in ev.columns:
        scores[hyb_name] = ev["hybrid_prob"]
    fig, axs = plt.subplots(1, 2, figsize=(6.5, 2.9))
    if len(np.unique(y)) > 1:
        for name, s in scores.items():
            fpr, tpr, _ = roc_curve(y, s)
            pr, rc, _ = precision_recall_curve(y, s)
            axs[0].plot(fpr, tpr, color=color_of(name), lw=1.6, label=name)
            axs[1].plot(rc, pr, color=color_of(name), lw=1.6, label=name)
    axs[0].axvline(0.05, color="#999999", ls="--", lw=1)
    axs[0].set_xlabel("false-positive rate", fontsize=8); axs[0].set_ylabel("true-positive rate", fontsize=8)
    axs[1].set_xlabel("recall", fontsize=8); axs[1].set_ylabel("precision", fontsize=8)
    axs[0].set_title("ROC (dashed: alpha = 0.05)", fontsize=9); axs[1].set_title("Precision-Recall", fontsize=9)
    axs[1].legend(fontsize=6, frameon=False)
    for a in axs:
        _clean(a)
    fig.tight_layout(); p = FIG / "fig_roc_pr.png"; fig.savefig(p, dpi=200); plt.close(fig)
    figs["rocpr"] = p

    # 4. lead time distribution
    models = ["RAG-Forecaster (Adaptive Conformal)"] + ([hyb_name] if hyb_name else []) + [xgb_name, "Random Forest"]
    data = [lead[(lead.model == m) & lead.detected.astype(bool)]["lead_time"].dropna().to_numpy() for m in models]
    fig, ax = plt.subplots(figsize=(6.5, 2.8))
    bp = ax.boxplot([d if len(d) else [np.nan] for d in data], patch_artist=True, widths=0.5)
    for patch, m in zip(bp["boxes"], models):
        patch.set_facecolor(color_of(m)); patch.set_alpha(0.75)
    for med in bp["medians"]:
        med.set_color("#191919")
    short_lbl = {"RAG-Forecaster (Adaptive Conformal)": "RAG k-NN (ACI)", xgb_name: "XGBoost",
                 "Random Forest": "Random Forest"}
    if hyb_name:
        short_lbl[hyb_name] = "RAG-Hybrid (ACI)"
    ax.set_xticks(range(1, len(models) + 1)); ax.set_xticklabels([short_lbl[m] for m in models], fontsize=8)
    ax.set_ylabel("lead time (steps before onset)", fontsize=8)
    _clean(ax)
    fig.tight_layout(); p = FIG / "fig_lead_time.png"; fig.savefig(p, dpi=200); plt.close(fig)
    figs["lead"] = p

    # 5. ACI alpha trace + example campaign
    det = lead[(lead.model == models[0]) & lead.detected.astype(bool)]
    cid = int(det.sort_values("lead_time", ascending=False)["campaign_id"].iloc[0]) if len(det) else \
        int(lead["campaign_id"].iloc[0])
    cp = preds[preds.campaign_id == cid]
    info = lead[(lead.campaign_id == cid)].iloc[0]
    fig, axs = plt.subplots(1, 2, figsize=(6.5, 2.8))
    axs[0].axvspan(info.recon_start - 0.5, info.onset - 0.5, color="#fbb315", alpha=0.18, lw=0)
    axs[0].axvspan(info.onset - 0.5, cp.t.max() + 0.5, color="#dc3c3d", alpha=0.12, lw=0)
    axs[0].plot(cp.t, cp.rag_risk, color=COLORS["RAG-Forecaster (Adaptive Conformal)"], lw=1.6, label="RAG risk")
    axs[0].plot(cp.t, cp.aci_threshold, color="#666666", lw=1.2, ls="--", label="ACI threshold")
    al = cp[cp.rag_alarm.astype(bool)]
    axs[0].scatter(al.t, al.rag_risk, color="#dc3c3d", s=14, zorder=3, label="alarm")
    axs[0].set_title(f"Test campaign {cid} ({info.family})", fontsize=9)
    axs[0].set_xlabel("step", fontsize=8); axs[0].legend(fontsize=6, frameon=False)
    axs[1].plot(preds.stream_idx, preds.alpha_t, color=COLORS["RAG-Forecaster (Adaptive Conformal)"], lw=1.2)
    axs[1].axhline(0.05, color="#999999", ls="--", lw=1)
    axs[1].set_title("Adaptive conformal alpha_t over the test stream", fontsize=9)
    axs[1].set_xlabel("stream step", fontsize=8)
    for a in axs:
        _clean(a)
    fig.tight_layout(); p = FIG / "fig_timeline_aci.png"; fig.savefig(p, dpi=200); plt.close(fig)
    figs["timeline"] = p
    return figs, cid


# ============================================================================ docx helpers
def set_cell_bg(cell, hex_color):
    tcPr = cell._tc.get_or_add_tcPr()
    shd = OxmlElement("w:shd")
    shd.set(qn("w:val"), "clear"); shd.set(qn("w:color"), "auto"); shd.set(qn("w:fill"), hex_color)
    tcPr.append(shd)


def add_table(doc, header, rows, widths=None, font=8.5):
    t = doc.add_table(rows=1, cols=len(header))
    t.style = "Table Grid"
    t.alignment = WD_TABLE_ALIGNMENT.CENTER
    for i, h in enumerate(header):
        c = t.rows[0].cells[i]
        c.text = ""
        run = c.paragraphs[0].add_run(str(h)); run.bold = True; run.font.size = Pt(font)
        set_cell_bg(c, "DCE8F8")
    for r in rows:
        cells = t.add_row().cells
        for i, v in enumerate(r):
            cells[i].text = ""
            run = cells[i].paragraphs[0].add_run(str(v)); run.font.size = Pt(font)
    if widths:
        for row in t.rows:
            for i, w in enumerate(widths):
                row.cells[i].width = Cm(w)
    doc.add_paragraph()
    return t


def caption(doc, text):
    p = doc.add_paragraph()
    p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    r = p.add_run(text); r.italic = True; r.font.size = Pt(9)


def para(doc, text, bold_lead=None, align_justify=True):
    p = doc.add_paragraph()
    if bold_lead:
        p.add_run(bold_lead).bold = True
    p.add_run(text)
    if align_justify:
        p.alignment = WD_ALIGN_PARAGRAPH.JUSTIFY
    return p


def bullet(doc, text):
    p = doc.add_paragraph(text, style="List Bullet")
    p.alignment = WD_ALIGN_PARAGRAPH.JUSTIFY
    return p


def equation(doc, text):
    p = doc.add_paragraph()
    p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    r = p.add_run(text); r.font.name = "Cambria Math"; r.font.size = Pt(10.5); r.italic = True


def add_toc(doc):
    p = doc.add_paragraph()
    r = p.add_run()
    for tag, txt in (("begin", None), (None, 'TOC \\o "1-2" \\h \\z \\u'), ("separate", None), (None, None),
                     ("end", None)):
        if tag:
            el = OxmlElement("w:fldChar"); el.set(qn("w:fldCharType"), tag); r._r.append(el)
        elif txt:
            el = OxmlElement("w:instrText"); el.set(qn("xml:space"), "preserve"); el.text = txt; r._r.append(el)
        else:
            t = OxmlElement("w:t"); t.text = "Right-click and choose 'Update Field' to build the table of contents."
            r._r.append(t)


def pct(x):
    return f"{100 * x:.2f}%" if pd.notna(x) else "n/a"


def f3(x):
    return f"{x:.3f}" if pd.notna(x) else "n/a"


# ============================================================================ report
def build(audit, comp, cfg, lead, preds, figs, example_cid, enc=None):
    doc = Document()
    st = doc.styles["Normal"]
    st.font.name = "Times New Roman"; st.font.size = Pt(12)
    st.element.rPr.rFonts.set(qn("w:eastAsia"), "Times New Roman")
    for s in doc.sections:
        s.top_margin = s.bottom_margin = Cm(2.5); s.left_margin = Cm(3.0); s.right_margin = Cm(2.0)
    for lvl, size in ((1, 16), (2, 13)):
        h = doc.styles[f"Heading {lvl}"]
        h.font.name = "Times New Roman"; h.font.size = Pt(size); h.font.color.rgb = RGBColor(0x0E, 0x3D, 0x7E)

    rag = comp[comp.Model == "RAG-Forecaster (Adaptive Conformal)"].iloc[0]
    rag_s = comp[comp.Model == "RAG-Forecaster (Static Conformal)"].iloc[0]
    xgb = comp[comp.Model.str.startswith("XGBoost")].iloc[0]
    rf = comp[comp.Model == "Random Forest"].iloc[0]
    base_best = xgb if xgb.F1 >= rf.F1 else rf
    hyb_df = comp[comp.Model.str.startswith("RAG-Hybrid")]
    hyb = hyb_df.iloc[0] if len(hyb_df) else None
    smp = audit.get("sampling", {})
    enc_a = audit.get("encoder", enc or {})
    sp = audit["split"]
    camp = audit["campaigns"]
    H, L, K, A = cfg["horizon"], cfg["seq_len"], cfg["top_k"], cfg["alpha"]

    # ---------------------------------------------------------------- title page
    for _ in range(3):
        doc.add_paragraph()
    p = doc.add_paragraph(); p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    r = p.add_run(STUDENT["title"]); r.bold = True; r.font.size = Pt(18); r.font.color.rgb = RGBColor(0x0E, 0x3D, 0x7E)
    for line, size, bold in (("", 12, False), ("M.Tech Project Report", 14, True),
                             ("submitted in partial fulfilment of the requirements for the degree of", 11, False),
                             (STUDENT["programme"], 12, True), ("", 12, False), ("Submitted by", 11, False),
                             (f"{STUDENT['name']} ({STUDENT['usn']})", 13, True), ("", 12, False),
                             ("Under the guidance of", 11, False), (STUDENT["guide"], 12, True),
                             (STUDENT["guide_designation"], 11, False), ("", 12, False), ("", 12, False),
                             (STUDENT["department"], 12, True), (STUDENT["college"], 12, True),
                             (STUDENT["year"], 11, False)):
        p = doc.add_paragraph(); p.alignment = WD_ALIGN_PARAGRAPH.CENTER
        r = p.add_run(line); r.font.size = Pt(size); r.bold = bold
    doc.add_page_break()

    # ---------------------------------------------------------------- abstract
    doc.add_heading("Abstract", level=1)
    para(doc, (
        f"Signature-based intrusion detection raises an alert only after an attack is already under way. This "
        f"project instead forecasts the onset of an attack {H} steps ahead from causal windows of IoT flow "
        f"telemetry and explains each forecast to a Security Operations Centre (SOC) analyst. The complete local "
        f"CICIoT2023 corpus of {audit['total_rows']:,} flow records in {audit['n_files']} CSV files "
        f"({audit['n_features']} features, {audit['n_classes']} classes grouped into 8 attack families) was audited "
        f"in a single streaming pass and sampled uniformly per class "
        f"({smp.get('sampled_rows', audit['total_rows']):,} rows). A gradient-boosted per-flow traffic encoder, "
        f"trained on a disjoint pool (accuracy {f3(enc_a.get('accuracy'))}), converts flows into class "
        f"probabilities, and {camp['n_campaigns']:,} chronological campaigns were "
        f"synthesised following a benign-baseline, reconnaissance-escalation and attack-burst kill chain, and split "
        f"70/15/15 chronologically with disjoint flow pools before any scaling. A retrieval-augmented forecaster "
        f"indexes {cfg['kb_vectors']:,} semantic pre-attack trajectory embeddings with MITRE ATT&CK context in a FAISS "
        f"vector store, retrieves the Top-{K} historical precedents for every live window, converts them into a "
        f"distance-weighted onset risk and a predicted attack family, and raises alarms with an Adaptive Conformal "
        f"threshold targeting a {A:.0%} false-alarm rate. On the held-out test stream the RAG forecaster reached "
        f"precision {f3(rag.Precision)}, recall {f3(rag.Recall)}, F1 {f3(rag.F1)} and ROC-AUC {f3(rag.ROC_AUC)} "
        f"at a realised false-alarm rate of {pct(rag.FPR)}, warning before onset in {pct(rag.Early_Warning_Rate)} "
        f"of attack campaigns with a mean lead time of {f3(rag.Mean_Lead_Time_Steps)} steps. XGBoost and Random "
        f"Forest trained on the identical windows reached F1 {f3(xgb.F1)} and {f3(rf.F1)} respectively"
        + (f", and a RAG-Hybrid model that adds the retrieved-precedent evidence to gradient boosting reached F1 "
           f"{f3(hyb.F1)} (recall {f3(hyb.Recall)}, FPR {pct(hyb.FPR)})" if hyb is not None else "")
        + f". Unlike the "
        f"baselines, every RAG alarm is accompanied by retrievable precedents, a MITRE ATT&CK technique and a "
        f"recommended mitigation, delivered through a four-tab Streamlit SOC dashboard that runs fully offline."))
    para(doc, "Keywords: network attack forecasting, retrieval-augmented generation, FAISS, conformal prediction, "
              "CICIoT2023, MITRE ATT&CK, explainable SOC triage.", align_justify=False)
    doc.add_page_break()
    doc.add_heading("Table of Contents", level=1)
    add_toc(doc)
    doc.add_page_break()

    # ---------------------------------------------------------------- 1 intro
    doc.add_heading("1. Introduction", level=1)
    para(doc, ("IoT networks are attractive targets because devices are numerous, weakly configured and rarely "
               "patched. Most attacks, however, are not instantaneous: an adversary first discovers hosts, scans "
               "ports or probes for vulnerabilities, and only then launches a flood, a spoofing campaign, a "
               "brute-force attempt or a web exploit. If the probing phase can be recognised early, defenders gain "
               "minutes to rate-limit, isolate or harden the target before impact."))
    para(doc, ("Conventional machine-learning intrusion detectors classify the current flow and therefore detect "
               "attacks that are already in progress. They also produce opaque scores and an uncontrolled number "
               "of false alarms, which drives alert fatigue in SOC teams."))
    doc.add_heading("1.1 Objectives", level=2)
    for b in (f"Forecast whether an attack burst will begin within the next H = {H} time steps from a causal "
              f"window of the last {L} steps of flow telemetry.",
              f"Bound the false-alarm rate to a user-chosen budget (alpha = {A}) with an adaptive conformal threshold "
              f"that self-corrects under drift.",
              "Ground every alarm in retrievable historical precedents and MITRE ATT&CK knowledge so that an analyst "
              "can verify why it fired.",
              "Benchmark the approach fairly against XGBoost and Random Forest on the identical chronological split.",
              "Deliver an offline, CPU-only SOC dashboard for live replay, lead-time analysis and auditing."):
        bullet(doc, b)
    doc.add_heading("1.2 Contributions", level=2)
    for b in ("A leakage-safe campaign synthesis protocol for CICIoT2023 that turns interleaved flow records into "
              "chronological kill-chain sequences with disjoint train/validation/test flow pools.",
              "A retrieval-augmented forecaster that uses a FAISS knowledge base of pre-attack trajectories for "
              "distance-weighted onset risk, family prediction and time-to-onset estimation.",
              "Adaptive Conformal Inference with delayed label feedback for false-alarm control in a streaming setting.",
              "Grounded analyst triage generation (local Ollama LLM when available, deterministic template otherwise)."):
        bullet(doc, b)

    # ---------------------------------------------------------------- 2 related
    doc.add_heading("2. Related Work", level=1)
    para(doc, ("CICIoT2023 [1] is a large-scale IoT attack dataset captured on a topology of 105 devices with 33 "
               "attacks in seven categories plus benign traffic, and is widely used for flow-level classification "
               "with tree ensembles such as Random Forest [2] and XGBoost [3]. Retrieval-augmented generation [4] "
               "combines a parametric model with a non-parametric memory queried by similarity search; FAISS [5] "
               "provides exact and approximate nearest-neighbour search at scale on CPU. Conformal prediction "
               "[6, 7] provides distribution-free guarantees on error rates, and Adaptive Conformal Inference [8] "
               "maintains long-run coverage under distribution shift by updating the miscoverage level online. "
               "MITRE ATT&CK [9] is the de-facto knowledge base of adversary tactics, techniques and mitigations. "
               "This project combines these ideas for forecasting attack onset rather than classifying flows."))

    # ---------------------------------------------------------------- 3 dataset
    doc.add_heading("3. Dataset and Audit", level=1)
    para(doc, (f"The local copy of CICIoT2023 consists of {audit['n_files']} CSV shards with "
               f"{audit['total_rows']:,} flow records, {audit['n_features']} numeric features and a label column with "
               f"{audit['n_classes']} classes. The audit found {audit['null_values']} null values and "
               f"{audit['infinite_values']} infinite values. Table 3.1 lists the shards and Table 3.2 the macro-family "
               f"mapping."))
    if audit["n_files"] <= 12:
        add_table(doc, ["File", "Rows"], [[k, f"{v:,}"] for k, v in audit["files"].items()] +
                  [["Total", f"{audit['total_rows']:,}"]], widths=[8, 4])
    else:
        rpf = audit.get("rows_per_file", {})
        add_table(doc, ["Statistic", "Value"], [
            ["CSV files scanned", audit["n_files"]], ["Total flow records", f"{audit['total_rows']:,}"],
            ["Rows per file (min / mean / max)",
             f"{rpf.get('min', 0):,} / {rpf.get('mean', 0):,.0f} / {rpf.get('max', 0):,}"],
            ["Features", audit["n_features"]], ["Raw classes", audit["n_classes"]],
            ["Null / infinite values", f"{audit['null_values']} / {audit['infinite_values']}"]], widths=[8, 6])
    caption(doc, "Table 3.1: CICIoT2023 files scanned in this work")
    fam_rows = []
    for fam, cnt in sorted(audit["family_counts"].items(), key=lambda kv: -kv[1]):
        n_cls = sum(1 for f in audit["class_to_family"].values() if f == fam)
        fam_rows.append([fam, n_cls, f"{cnt:,}", pct(cnt / audit["total_rows"])])
    add_table(doc, ["Family", "Raw classes", "Rows", "Share"], fam_rows, widths=[4, 3, 4, 3])
    caption(doc, "Table 3.2: Mapping of the raw classes into 8 macro-families")
    doc.add_picture(str(figs["family"]), width=Cm(15))
    caption(doc, "Figure 3.1: Flow records per macro-family (log scale)")
    cls_rows = [[lab, audit["class_to_family"].get(lab, "?"), f"{cnt:,}"] for lab, cnt in audit["class_counts"].items()]
    add_table(doc, ["Raw label", "Family", "Rows"], cls_rows, widths=[7, 4, 4], font=8)
    caption(doc, f"Table 3.3: All {audit['n_classes']} raw classes")

    if smp:
        doc.add_heading("3.1 Full-dataset sampling and traffic encoder", level=2)
        para(doc, (f"All {audit['n_files']} files are read once. Exact counts are accumulated over every row, while "
                   f"a uniform random sample per raw label is maintained with random keys (equivalent to reservoir "
                   f"sampling), capped at {smp['cap_per_class']:,} rows per class ({smp['benign_cap']:,} for benign "
                   f"traffic). This keeps {smp['sampled_rows']:,} rows in memory on a CPU laptop; "
                   f"{smp['classes_fully_kept']} classes have fewer rows than the cap and are kept in full. The sample is partitioned per class "
                   f"into disjoint pools: {pct(audit['pools']['fractions']['encoder'])} for the traffic encoder and "
                   f"the remainder for train/validation/test campaigns."))
        if enc:
            para(doc, (f"The per-flow traffic encoder ({enc['backend']}) predicts {len(enc['classes'])} classes - the "
                       f"seven non-reconnaissance families plus the individual probe types, which carry kill-chain "
                       f"cues. Trained on {enc['train_rows']:,} encoder-pool flows, it reached accuracy "
                       f"{f3(enc['accuracy'])} and macro-F1 {f3(enc['macro_f1'])} on {enc['test_rows']:,} held-out "
                       f"test-pool flows (Table 3.4)."))
            add_table(doc, ["Encoder class", "Precision", "Recall", "F1", "Support"],
                      [[c, f3(v["precision"]), f3(v["recall"]), f3(v["f1-score"]), int(v["support"])]
                       for c, v in enc["per_class"].items()], widths=[5, 2.5, 2.5, 2.5, 2.5], font=8)
            caption(doc, "Table 3.4: Per-flow traffic encoder on held-out flows")
    doc.add_heading("3.2 Chronological campaign synthesis", level=2)
    para(doc, ("CICIoT2023 rows are interleaved and carry no session ordering, so raw rows cannot be used directly "
               "for onset forecasting. Real flow records were therefore re-assembled into chronological campaigns. "
               + camp["design"]))
    tc = camp["type_counts"]
    add_table(doc, ["Campaign type", "Count"], [[k, v] for k, v in tc.items()] +
              [["Total", camp["n_campaigns"]], ["Flow rows used", f"{camp['rows_used']:,}"],
               ["Mean campaign length (steps)", f"{camp['mean_length']:.1f}"]], widths=[7, 4])
    caption(doc, "Table 3.5: Synthesised campaigns")
    doc.add_heading("3.3 Leakage-safe split", level=2)
    para(doc, sp["method"] + ".")
    rows = []
    for s in ("train", "val", "test"):
        d = sp[s]
        rows.append([s, d["campaigns"], d["attack_campaigns"], d["benign_campaigns"], d["decoy_campaigns"],
                     f"{d['rows']:,}", f"{d['forecast_windows']:,}", f"{d['positive_windows']:,}",
                     pct(d["positive_rate"])])
    add_table(doc, ["Split", "Campaigns", "Attack", "Benign", "Decoy", "Rows", "Forecast windows", "Positive",
                    "Pos. rate"], rows, font=8)
    caption(doc, "Table 3.6: Chronological 70/15/15 split")
    for c in audit["leakage_controls"]:
        bullet(doc, c)

    # ---------------------------------------------------------------- 4 method
    doc.add_heading("4. Methodology", level=1)
    doc.add_heading("4.1 Pre-processing and causal windows", level=2)
    para(doc, (f"Each feature is transformed with a signed logarithm, sign(x)·log(1+|x|), to tame heavy tails, and "
               f"standardised with a StandardScaler fitted on training rows only. For every campaign a sliding "
               f"window of length L = {L} ending at step t is formed from steps t-{L - 1}..t only. With attack onset "
               f"step o, the forecasting target is"))
    equation(doc, f"y_t = 1  if  1 <= o - t <= {H},  else 0")
    para(doc, ("Only windows that end before the onset (t < o) are used for training and evaluation, so a model "
               "can never succeed by recognising an attack that has already started. Windows during the attack "
               "burst are kept in the replay stream for visualisation only."))
    doc.add_heading("4.2 FAISS knowledge base", level=2)
    para(doc, ("Each step of a window is passed through the traffic encoder, giving a sequence of class "
               "probabilities. The semantic trajectory embedding concatenates the recency-weighted probability "
               "sequence, the mean probabilities over the last three steps and over the whole window, and "
               "probe-intensity trend features (recent and mean probe probability, maximum, share of probe-dominated "
               "steps, least-squares slope, peak attack probability and current benign probability). The same "
               "embedding is the input of every model in the benchmark."))
    para(doc, (f"Each training embedding ({cfg['vector_dim']} dimensions) is stored in an "
               f"exact L2 FAISS index (backend: {cfg['index_backend']}) holding {cfg['kb_vectors']:,} trajectories. A "
               f"parallel metadata table records the campaign, step, current traffic label, campaign family, steps "
               f"to onset, the binary target, and the MITRE ATT&CK technique, tactic and mitigation for the family."))
    doc.add_heading("4.3 Retrieval-augmented onset risk", level=2)
    para(doc, f"For a live window q the Top-K (K = {K}) precedents with distances d_i and labels y_i are retrieved:")
    equation(doc, "w_i = (1 / (d_i + ε)) / Σ_j (1 / (d_j + ε)),     risk(q) = Σ_i w_i · y_i")
    para(doc, ("The attack family is predicted by a weighted vote over positive precedents (falling back to "
               "attack-campaign precedents), and the expected time to onset is the weighted mean of the precedents' "
               "steps-to-onset. The three nearest precedents are surfaced in the triage card."))
    doc.add_heading("4.4 Adaptive conformal alarm threshold", level=2)
    para(doc, (f"Validation-set negatives provide {cfg['calibration_negatives']:,} calibration scores. The split-"
               f"conformal threshold is the ⌈(n+1)(1-α_t)⌉-th smallest score, and an alarm is raised when "
               f"risk(q) exceeds it. Because a window's label is only known H steps later, Adaptive Conformal "
               f"Inference is applied with delayed feedback:"))
    equation(doc, f"α_(t+1) = α_t + γ · (α − err_t),    α = {A},  γ = {cfg['aci_gamma']}")
    para(doc, (f"where err_t = 1 when a revealed negative window had raised an alarm. The static threshold was "
               f"{cfg['static_conformal_threshold']:.3f}; the adaptive threshold ranged over "
               f"{cfg['aci_threshold_min']:.3f}–{cfg['aci_threshold_max']:.3f} and α_t ended at "
               f"{cfg['aci_final_alpha']:.4f}."))
    doc.add_heading("4.5 Grounded analyst triage", level=2)
    para(doc, (f"Each step produces a triage note that cites the risk, threshold, number of positive precedents, the "
               f"nearest precedent, the forecast family, its MITRE ATT&CK technique and a mitigation. When a local "
               f"Ollama server is reachable, the first alarm of each campaign is rephrased by the LLM from the same "
               f"facts only; otherwise a deterministic template is used, so the system works fully offline. In this "
               f"run: {cfg['llm_model']} ({cfg['llm_explanations']} LLM notes)."))
    if hyb is not None:
        doc.add_heading("4.6 RAG-Hybrid forecaster", level=2)
        para(doc, ("The RAG-Hybrid model appends six retrieved-precedent evidence features to the embedding - "
                   "distance-weighted risk, share of positive precedents, share of precedents within 2H steps of "
                   "onset, mean and minimum distance, and the positive share among the top three - and learns "
                   "their combination with gradient boosting. For training rows, precedents from the same campaign "
                   "are excluded so that a window can never retrieve itself. Alarms use the same Adaptive Conformal "
                   f"procedure (threshold range {cfg.get('hybrid_threshold_min', 0):.3f}-"
                   f"{cfg.get('hybrid_threshold_max', 0):.3f}), and explanations still cite the retrieved precedents."))
    doc.add_heading("4.7 Baselines", level=2)
    para(doc, (f"{cfg['xgb_backend']} (300 trees, depth 6, class-balanced) and Random Forest (200 trees, balanced "
               f"subsampling) are trained on exactly the same training embeddings; their probability "
               f"thresholds are calibrated on the same validation negatives at α = {A} (XGBoost "
               f"{cfg['xgb_threshold']:.3f}, Random Forest {cfg['rf_threshold']:.3f}). Separate family heads are "
               f"trained on positive training windows."))

    # ---------------------------------------------------------------- 5 setup
    doc.add_heading("5. Experimental Setup", level=1)
    add_table(doc, ["Parameter", "Value"], [
        ["Window length L", L], ["Forecast horizon H", H], ["Retrieved precedents K", K],
        ["False-alarm budget α", A], ["ACI step γ", cfg["aci_gamma"]], ["Vector dimension", cfg["vector_dim"]],
        ["Knowledge-base size", f"{cfg['kb_vectors']:,}"], ["Index backend", cfg["index_backend"]],
        ["Random seed", audit["config"]["seed"]], ["Hardware", "CPU only"],
    ], widths=[7, 6])
    caption(doc, "Table 5.1: Configuration")
    para(doc, ("Metrics are computed on the pre-onset test windows: precision, recall, F1, ROC-AUC, PR-AUC and the "
               "realised false-positive rate (FPR). At campaign level, the early-warning rate is the share of attack "
               "campaigns with at least one alarm during the probe-escalation phase, and lead time is the number of "
               "steps between that first alarm and the onset. Family accuracy is measured on correctly raised alarms."))

    # ---------------------------------------------------------------- 6 results
    doc.add_heading("6. Results and Discussion", level=1)
    hdr = ["Model", "Prec.", "Recall", "F1", "ROC-AUC", "PR-AUC", "FPR", "Early warn.", "Lead (steps)",
           "Family acc.", "ms/window"]
    short = {"RAG-Forecaster (Adaptive Conformal)": "RAG k-NN (ACI)",
             "RAG-Forecaster (Static Conformal)": "RAG k-NN (static)", xgb.Model: "XGBoost"}
    if hyb is not None:
        short[hyb.Model] = "RAG-Hybrid (ACI)"
    rows = [[short.get(r.Model, r.Model), f3(r.Precision), f3(r.Recall), f3(r.F1), f3(r.ROC_AUC), f3(r.PR_AUC), pct(r.FPR),
             pct(r.Early_Warning_Rate), f3(r.Mean_Lead_Time_Steps), f3(r.Family_Accuracy),
             f"{r.Latency_ms_per_window:.3f}"] for r in comp.itertuples(index=False)]
    add_table(doc, hdr, rows, widths=[2.8] + [1.25] * 10, font=7.5)
    caption(doc, f"Table 6.1: Results on the identical test split ({int(rag.Test_Windows):,} windows, "
                 f"{int(rag.Test_Positives):,} positive). ACI = adaptive conformal inference threshold.")
    doc.add_picture(str(figs["comparison"]), width=Cm(15))
    caption(doc, "Figure 6.1: Detection quality of all models")

    best_f1 = comp.loc[comp.F1.idxmax()]
    diff = rag.F1 - base_best.F1
    para(doc, (f"The RAG forecaster with adaptive conformal alarms achieved F1 = {f3(rag.F1)} "
               f"(precision {f3(rag.Precision)}, recall {f3(rag.Recall)}). The strongest baseline, {base_best.Model}, "
               f"reached F1 = {f3(base_best.F1)}, so the RAG forecaster is "
               + (f"{abs(diff):.3f} F1 points ahead. " if diff > 0.0005 else
                  f"{abs(diff):.3f} F1 points behind. " if diff < -0.0005 else "on par. ")
               + f"The best F1 overall was obtained by {best_f1.Model}. In threshold-free terms, ROC-AUC was "
               f"{f3(rag.ROC_AUC)} for RAG versus {f3(xgb.ROC_AUC)} for XGBoost and {f3(rf.ROC_AUC)} for Random "
               f"Forest, and PR-AUC was {f3(rag.PR_AUC)}, {f3(xgb.PR_AUC)} and {f3(rf.PR_AUC)} respectively."))
    if hyb is not None:
        para(doc, (f"Adding the retrieved-precedent evidence to gradient boosting (RAG-Hybrid) gave F1 = {f3(hyb.F1)}, "
                   f"precision {f3(hyb.Precision)}, recall {f3(hyb.Recall)}, ROC-AUC {f3(hyb.ROC_AUC)} and PR-AUC "
                   f"{f3(hyb.PR_AUC)} at an FPR of {pct(hyb.FPR)}, with early warning in "
                   f"{pct(hyb.Early_Warning_Rate)} of attack campaigns ("
                   + ("ahead of" if hyb.F1 > base_best.F1 + 0.0005 else "behind" if hyb.F1 < base_best.F1 - 0.0005
                      else "on par with") + f" the best plain baseline, F1 {f3(base_best.F1)})."))
    para(doc, (f"False-alarm control held as designed: the realised FPR was {pct(rag.FPR)} for adaptive RAG and "
               f"{pct(rag_s.FPR)} for the static conformal threshold against a budget of {pct(A)}; the baselines "
               f"calibrated the same way reached {pct(xgb.FPR)} (XGBoost) and {pct(rf.FPR)} (Random Forest). "
               f"Compared with the static threshold, the adaptive variant changed recall from {f3(rag_s.Recall)} to "
               f"{f3(rag.Recall)} by spending the remaining false-alarm budget online."))
    doc.add_picture(str(figs["rocpr"]), width=Cm(15))
    caption(doc, "Figure 6.2: ROC and precision-recall curves on pre-onset test windows")
    para(doc, (f"At campaign level the RAG forecaster warned before onset in {pct(rag.Early_Warning_Rate)} of attack "
               f"campaigns with a mean lead time of {f3(rag.Mean_Lead_Time_Steps)} steps (median "
               f"{f3(rag.Median_Lead_Time_Steps)}), compared with {pct(xgb.Early_Warning_Rate)} / "
               f"{f3(xgb.Mean_Lead_Time_Steps)} steps for XGBoost and {pct(rf.Early_Warning_Rate)} / "
               f"{f3(rf.Mean_Lead_Time_Steps)} steps for Random Forest. Family accuracy on correct alarms was "
               f"{f3(rag.Family_Accuracy)} for RAG."))
    doc.add_picture(str(figs["lead"]), width=Cm(15))
    caption(doc, "Figure 6.3: Lead-time distribution over detected attack campaigns")
    doc.add_picture(str(figs["timeline"]), width=Cm(15))
    caption(doc, f"Figure 6.4: Risk trajectory for test campaign {example_cid} (amber: probe escalation, red: attack) "
                 f"and the adaptive α_t over the stream")
    para(doc, ("Beyond the numbers, the key qualitative difference is explainability: every RAG alarm can be traced "
               "to concrete historical precedents in the knowledge base, together with the MITRE ATT&CK technique "
               "and mitigation, whereas the tree ensembles only return a probability. Retrieval latency is reported "
               "in Table 6.1 and remains in the millisecond range per window on CPU."))

    # ---------------------------------------------------------------- 7 dashboard
    doc.add_heading("7. SOC Dashboard", level=1)
    for b in ("Live RAG Telemetry Replay: start/pause/reset at 1x, 5x or 10x; scrolling risk and adaptive threshold "
              "chart; KPI cards; live triage card with the Top-3 precedents and MITRE ATT&CK mitigation.",
              "Attack Onset & Lead Time: per-campaign risk trajectories of all models with the onset marked, an "
              "early-warning timeline across campaigns, and lead-time and per-family warning-rate charts.",
              "RAG vs XGBoost & Random Forest: benchmark table, grouped metric bars, ROC and PR curves, false-alarm "
              "rate against the budget, α_t trace and latency.",
              "Architecture & Dataset Audit: pipeline diagram, class and family distributions, split table and "
              "leakage controls."):
        bullet(doc, b)

    # ---------------------------------------------------------------- 8 limitations / conclusion
    doc.add_heading("8. Limitations", level=1)
    for b in ("Campaigns are semi-synthetic: every row is a real CICIoT2023 flow record, but the ordering into "
              "baseline, escalation and attack phases is synthesised because the public CSVs carry no session "
              "timeline. Results should be confirmed on natively sequential captures (e.g. raw PCAP-derived traces).",
              "The kill-chain prior that links probe type to attack family is an assumption; family accuracy depends "
              "on it.",
              "The conformal guarantee assumes calibration and test negatives are exchangeable; ACI mitigates, but "
              "does not eliminate, the effect of strong drift.",
              "The LLM explanation layer is optional and only rephrases retrieved facts; it is not used for scoring."):
        bullet(doc, b)
    doc.add_heading("9. Conclusion and Future Work", level=1)
    para(doc, (f"This work reframed IoT intrusion detection as attack-onset forecasting and showed that a "
               f"retrieval-augmented forecaster over a FAISS knowledge base of pre-attack trajectories can warn of "
               f"{pct(rag.Early_Warning_Rate)} of attack campaigns ahead of impact while keeping the false-alarm "
               f"rate at {pct(rag.FPR)} under an adaptive conformal threshold, with every alarm grounded in "
               f"verifiable precedents and MITRE ATT&CK guidance. Future work includes learned trajectory "
               f"embeddings (temporal CNN/transformer encoders) for retrieval, approximate indexes (IVF/HNSW) for "
               f"larger knowledge bases, evaluation on natively sequential datasets such as CICAPT-IIoT2024, and "
               f"closing the loop with automated SOAR playbooks."))

    # ---------------------------------------------------------------- references
    doc.add_heading("References", level=1)
    for i, ref in enumerate([
        "E. C. P. Neto, S. Dadkhah, R. Ferreira, A. Zohourian, R. Lu and A. A. Ghorbani, \"CICIoT2023: A real-time "
        "dataset and benchmark for large-scale attacks in IoT environment,\" Sensors, vol. 23, no. 13, p. 5941, 2023.",
        "L. Breiman, \"Random forests,\" Machine Learning, vol. 45, no. 1, pp. 5-32, 2001.",
        "T. Chen and C. Guestrin, \"XGBoost: A scalable tree boosting system,\" in Proc. 22nd ACM SIGKDD, 2016, "
        "pp. 785-794.",
        "P. Lewis et al., \"Retrieval-augmented generation for knowledge-intensive NLP tasks,\" in Advances in "
        "Neural Information Processing Systems 33, 2020.",
        "J. Johnson, M. Douze and H. Jegou, \"Billion-scale similarity search with GPUs,\" IEEE Transactions on Big "
        "Data, vol. 7, no. 3, pp. 535-547, 2021.",
        "V. Vovk, A. Gammerman and G. Shafer, Algorithmic Learning in a Random World. Springer, 2005.",
        "A. N. Angelopoulos and S. Bates, \"Conformal prediction: A gentle introduction,\" Foundations and Trends in "
        "Machine Learning, vol. 16, no. 4, pp. 494-591, 2023.",
        "I. Gibbs and E. Candes, \"Adaptive conformal inference under distribution shift,\" in Advances in Neural "
        "Information Processing Systems 34, 2021.",
        "B. E. Strom et al., \"MITRE ATT&CK: Design and philosophy,\" MITRE Technical Report, 2018.",
    ], start=1):
        p = doc.add_paragraph(f"[{i}] {ref}")
        p.paragraph_format.left_indent = Cm(0.8); p.paragraph_format.first_line_indent = Cm(-0.8)
        for r in p.runs:
            r.font.size = Pt(10)

    p = doc.add_paragraph()
    r = p.add_run(f"Generated automatically from the pipeline outputs on {date.today().isoformat()}.")
    r.italic = True; r.font.size = Pt(8); r.font.color.rgb = RGBColor(0x66, 0x66, 0x66)
    doc.save(OUT)


def main():
    audit, comp, cfg, lead, preds, enc = load()
    figs, cid = make_figures(audit, comp, lead, preds)
    build(audit, comp, cfg, lead, preds, figs, cid, enc)
    print(f"Report written -> {OUT.name}")


if __name__ == "__main__":
    sys.exit(main())
'''

PROJECT_FILES['README.md'] = r'''
# RAG-Based Real-Time Network Attack Onset Forecasting (CICIoT2023)

M.Tech project - Madhu Priya K (1BM25SCS08), Dept. of CSE, B.M.S. College of Engineering.

## Quick start (CPU only, offline)
```bash
python -m venv .venv
.venv\Scripts\activate            # Windows   (Linux/macOS: source .venv/bin/activate)
pip install -r requirements.txt
# copy ALL CICIoT2023 CSV files (e.g. the 169 Kaggle part-*.csv files) into data/raw/ (sub-folders OK)
python setup_and_run.py            # scans full dataset, builds KB, runs models, writes report, zips project
python -m streamlit run app/streamlit_app.py
```

## Pipeline
| Step | Script | Outputs |
|---|---|---|
| 1 | `src/build_knowledge_base.py` | `results/dataset_audit.json`, `results/encoder_report.json`, `models/faiss_index.bin`, `models/kb_metadata.parquet`, `data/processed/test_stream.npz` |
| 2 | `src/rag_forecaster.py` | `results/model_comparison.csv`, `results/test_stream_predictions.csv`, `results/lead_times.csv`, `results/rag_config.json` |
| 3 | `generate_report.py` | `MTech_Project_Report.docx`, `results/figures/*.png` |
| UI | `app/streamlit_app.py` | 4-tab SOC dashboard |

* Full dataset: one streaming pass over every CSV (exact audit counts) + uniform per-class sample
  (`RAG_MAX_PER_CLASS`, default 50,000; benign x4), cached in `data/interim/` (`RAG_RESCAN=1` to rescan).
* Traffic encoder: gradient boosting on a disjoint 30% pool -> per-flow probabilities over 12 classes
  (7 families + 5 probe types); windows become semantic trajectory embeddings shared by all models.
* Campaigns (`RAG_N_CAMPAIGNS`, default 3,000): Benign baseline -> Recon/probe escalation -> attack burst (plus benign-only and decoy scans),
  split 70/15/15 chronologically with disjoint flow pools; StandardScaler fitted on train only.
* Windows: `seq_len = 10`, onset target within `H = 3` steps; only pre-onset windows are scored.
* RAG: Top-K = 10 FAISS precedents -> distance-weighted risk, family vote, ETA, MITRE ATT&CK mitigation.
* RAG-Hybrid: gradient boosting over the embedding + retrieved-precedent evidence (leave-campaign-out for training).
* Alarms: Adaptive Conformal Inference (alpha = 0.05) with delayed label feedback.
* Triage text: local Ollama (`OLLAMA_MODEL`, default `llama3.2`) if running, otherwise grounded templates.
  Set `RAG_DISABLE_LLM=1` to force templates.

`data/processed/train_windows.npz` and `val_windows.npz` are regenerated by step 1 and are not included in the zip.

## Deploy
See `DEPLOY.md` (Streamlit Community Cloud, main file `app/streamlit_app.py`).
'''

PROJECT_FILES['DEPLOY.md'] = r'''
# Deploying the SOC dashboard to Streamlit Community Cloud

The dashboard (`app/streamlit_app.py`) only reads the small precomputed files in `results/`
(about 10-25 MB). The raw dataset, FAISS index and trained models stay on your laptop.

## 1. Run the pipeline locally on the complete dataset
```bash
python -m venv .venv
.venv\Scripts\activate                 # Windows  (Linux/macOS: source .venv/bin/activate)
pip install -r requirements.txt
# put ALL CICIoT2023 CSV files under data/raw/ (sub-folders are fine)
python setup_and_run.py
python -m streamlit run app/streamlit_app.py   # check it locally first
```

## 2. Push to GitHub
`.gitignore` already excludes data/raw, data/interim, data/processed/*.npz and the big model files.
```bash
git init
git add .
git commit -m "RAG network attack forecasting - CICIoT2023"
git branch -M main
git remote add origin https://github.com/<your-user>/<your-repo>.git
git push -u origin main
```
Check that the `results/` folder (CSV + JSON + figures) is in the repository: the app needs it.

## 3. Create the app
1. Go to https://share.streamlit.io and sign in with GitHub.
2. **Create app** -> choose the repository, branch `main`.
3. **Main file path:** `app/streamlit_app.py`
4. **Advanced settings -> Python version:** 3.11 or 3.12.
5. **Deploy.** `app/requirements.txt` (next to the main file) holds the light dashboard dependencies.

## Troubleshooting
* "Missing pipeline outputs" -> `results/` was not committed. Commit it and reboot the app.
* File too large for the GitHub web uploader (25 MB) -> push with `git` from the command line instead.
* Re-running the pipeline with different settings: commit the new `results/` and the app updates automatically.
'''

PROJECT_FILES['.gitignore'] = r'''
# raw + intermediate data (too large for GitHub; regenerate with setup_and_run.py)
data/raw/
data/interim/
data/processed/*.npz
# large model artefacts (not needed by the dashboard)
models/*.bin
models/*.joblib
models/kb_metadata.*
# environments / caches
.venv/
venv/
env/
__pycache__/
*.pyc
.ipynb_checkpoints/
*.zip
'''

PROJECT_FILES['.streamlit/config.toml'] = r'''
[theme]
base = "light"
primaryColor = "#257de0"

[server]
headless = false
'''


# ============================================================================ helpers
def log(msg: str) -> None:
    print(msg, flush=True)


def write_project() -> None:
    log("== Generating project files ==")
    for rel, content in PROJECT_FILES.items():
        path = ROOT / rel
        path.parent.mkdir(parents=True, exist_ok=True)
        with open(path, "w", encoding="utf-8", newline="\n") as f:
            f.write(content.lstrip("\n"))
        log(f"  wrote {rel}")
    req = ROOT / "requirements.txt"
    if not req.exists():
        req.write_text(REQUIREMENTS_TXT.lstrip("\n"), encoding="utf-8")
        log("  wrote requirements.txt")
    for d in ("data/raw", "data/processed", "models", "results/figures"):
        (ROOT / d).mkdir(parents=True, exist_ok=True)


def missing_modules():
    importlib.invalidate_caches()
    out = []
    for mod, pip_name, required in DEPENDENCIES:
        try:
            importlib.import_module(mod)
        except Exception:
            out.append((mod, pip_name, required))
    return out


def check_dependencies(allow_install: bool) -> None:
    log("== Checking dependencies ==")
    miss = missing_modules()
    if miss and allow_install:
        log("  missing: " + ", ".join(p for _, p, _ in miss) + " -> pip install -r requirements.txt")
        res = subprocess.run([sys.executable, "-m", "pip", "install", "-r", str(ROOT / "requirements.txt")])
        if res.returncode != 0:
            log("  [warn] pip install reported an error; continuing with what is installed.")
        miss = missing_modules()
    hard = [p for _, p, req in miss if req]
    if hard:
        raise SystemExit(f"[error] Required packages missing: {hard}. Run: pip install -r requirements.txt")
    for mod, pip_name, _ in miss:
        note = {"faiss": "NumPy exact-search fallback will be used",
                "xgboost": "HistGradientBoosting fallback will be used (labelled in results)",
                "pyarrow": "kb_metadata will be written as CSV",
                "streamlit": "dashboard cannot be launched until installed",
                "plotly": "dashboard cannot be launched until installed"}.get(mod, "")
        log(f"  [warn] {pip_name} not available - {note}")
    if not miss:
        log("  all dependencies available")


def check_data() -> None:
    raw = ROOT / "data" / "raw"
    files = sorted(raw.rglob("*.csv"))
    if not files:
        raise SystemExit(f"[error] No CSV files under {raw}. Copy the CICIoT2023 CSV files there and re-run.")
    gb = sum(f.stat().st_size for f in files) / 1e9
    log(f"== Found {len(files)} raw CSV file(s) under data/raw ({gb:.2f} GB) ==")


STEP_ENV = {}


def run_step(title: str, script: str) -> None:
    log(f"\n== {title} ({script}) ==")
    env = dict(os.environ, PYTHONIOENCODING="utf-8", PYTHONUTF8="1", MPLBACKEND="Agg", **STEP_ENV)
    t0 = time.time()
    res = subprocess.run([sys.executable, script], cwd=str(ROOT), env=env)
    if res.returncode != 0:
        raise SystemExit(f"[error] {script} failed with exit code {res.returncode}")
    log(f"   finished in {time.time() - t0:.1f}s")


def package() -> None:
    log(f"\n== Packaging project into {ZIP_PATH.name} ==")
    n = 0
    with zipfile.ZipFile(ZIP_PATH, "w", compression=zipfile.ZIP_DEFLATED, compresslevel=6) as zf:
        for dirpath, dirnames, filenames in os.walk(ROOT):
            rel_dir = Path(dirpath).relative_to(ROOT)
            parts = rel_dir.parts
            dirnames[:] = [d for d in dirnames if d not in ZIP_EXCLUDE_DIRS
                           and not (parts == ("data",) and d in ("raw", "interim"))]
            for fn in filenames:
                rel = (rel_dir / fn).as_posix()
                if fn.endswith((".zip", ".pyc")) or rel in ZIP_EXCLUDE_FILES:
                    continue
                zf.write(Path(dirpath) / fn, f"{PROJECT_NAME}/{rel}")
                n += 1
        zf.writestr(f"{PROJECT_NAME}/data/raw/PLACE_CICIoT2023_CSV_FILES_HERE.txt",
                    "Copy ALL CICIoT2023 CSV files into this folder (sub-folders OK), then run: "
                    "python setup_and_run.py\n")
    log(f"   {n} files, {ZIP_PATH.stat().st_size / 1e6:.1f} MB -> {ZIP_PATH}")


def main() -> None:
    ap = argparse.ArgumentParser(description="Build and run the RAG network attack forecasting project.")
    ap.add_argument("--skip-install", action="store_true", help="never call pip")
    ap.add_argument("--no-zip", action="store_true", help="do not create the zip package")
    ap.add_argument("--dashboard", action="store_true", help="launch the Streamlit dashboard at the end")
    ap.add_argument("--campaigns", type=int, default=None, help="number of campaigns (default 3000)")
    ap.add_argument("--max-per-class", type=int, default=None, help="sample cap per raw label (default 50000)")
    ap.add_argument("--rescan", action="store_true", help="rescan data/raw instead of using the cached sample")
    args = ap.parse_args()
    if args.campaigns:
        STEP_ENV["RAG_N_CAMPAIGNS"] = str(args.campaigns)
    if args.max_per_class:
        STEP_ENV["RAG_MAX_PER_CLASS"] = str(args.max_per_class)
    if args.rescan:
        STEP_ENV["RAG_RESCAN"] = "1"
    if sys.version_info < (3, 9):
        raise SystemExit("[error] Python 3.9+ is required.")

    t0 = time.time()
    write_project()
    check_dependencies(allow_install=not args.skip_install)
    check_data()
    run_step("Step 1/3: dataset audit + FAISS knowledge base", "src/build_knowledge_base.py")
    run_step("Step 2/3: RAG forecaster + XGBoost/RF benchmark", "src/rag_forecaster.py")
    run_step("Step 3/3: Word report", "generate_report.py")
    if not args.no_zip:
        package()
    log(f"\nAll done in {time.time() - t0:.1f}s.")
    log("  results/model_comparison.csv, results/test_stream_predictions.csv, MTech_Project_Report.docx")
    log("  Dashboard:  python -m streamlit run app/streamlit_app.py   (deploy: see DEPLOY.md)")
    if args.dashboard:
        subprocess.run([sys.executable, "-m", "streamlit", "run", "app/streamlit_app.py"], cwd=str(ROOT))


if __name__ == "__main__":
    main()
