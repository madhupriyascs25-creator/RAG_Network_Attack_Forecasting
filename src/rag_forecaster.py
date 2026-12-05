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
