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
    st.error(
        "Required precomputed dashboard files are missing: " + ", ".join(missing)
        + ". Restore these files under `results/` and commit them with the app. "
        + "The dashboard does not need the raw dataset, trained models, or FAISS index."
    )
    st.stop()

P, COMP, LEAD, AUDIT, CFG, ENC = (data["preds"], data["comp"], data["lead"], data["audit"], data["cfg"],
                                  data["enc"])
if ENC is None:
    st.info("Optional encoder report (`results/encoder_report.json`) is unavailable; encoder details are omitted.")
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
