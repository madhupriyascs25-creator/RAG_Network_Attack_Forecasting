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
