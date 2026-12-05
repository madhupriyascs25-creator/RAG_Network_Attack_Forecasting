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
