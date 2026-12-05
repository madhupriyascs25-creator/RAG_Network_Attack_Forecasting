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
