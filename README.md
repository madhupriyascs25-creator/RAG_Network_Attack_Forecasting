# RAG-Enhanced Early Network Attack Forecasting Using CICIoT2023 with Adaptive Conformal Alerting

## Live Application

**Streamlit Dashboard:** [Open RAG Network Attack Forecasting Dashboard](STREAMLIT_APP_URL)<br>
_Deployment pending — the link above is a placeholder and will be replaced after the app is published._

**GitHub repository:** [RAG_Network_Attack_Forecasting](https://github.com/madhupriyascs25-creator/RAG_Network_Attack_Forecasting)

## Project overview

This project prototypes early network-attack-onset forecasting over CICIoT2023 flow records. A retrieval-augmented forecaster estimates whether an attack is likely within a short horizon. Adaptive conformal alerting adjusts its threshold using delayed feedback, while retrieved historical cases and MITRE ATT&CK context support analyst triage.

The Streamlit dashboard is a read-only presentation of committed, precomputed experiment results. It does not train models, read the original dataset, or load a FAISS index.

## Research problem

Many network intrusion detection systems identify malicious traffic only after an attack is underway. This work studies whether causal sequences of network flows can provide an early warning during probe/reconnaissance activity before a subsequent attack burst, while tracking false alarms.

## Motivation

An alert is more actionable when it includes evidence and context, not only a score. Retrieval provides similar historical precedents, and the MITRE ATT&CK mapping supplies technique and mitigation information. Conformal alerting addresses the operational need to monitor false-alarm behavior under a chosen alert budget.

## Project objectives

- Build a reproducible pipeline over CICIoT2023 network-flow records.
- Forecast attack onset within a three-step horizon from causal ten-step windows.
- Compare retrieval-based, hybrid, XGBoost, and Random Forest approaches on a chronological test split.
- Attach retrieved precedents and MITRE ATT&CK investigation/mitigation context to the RAG triage output.
- Present precomputed telemetry, comparisons, lead times, and dataset audit information in a lightweight dashboard.

## Dataset

CICIoT2023 contains labeled IoT network-flow records. The local pipeline scanned 169 CSV files comprising 46,686,579 flows, 46 features, and 34 raw labels, with no null values recorded in the audit. It used a uniform per-label sample capped at 50,000 rows (200,000 for benign traffic) to build the experiment's flow pools.

**Important experimental qualification:** individual rows are real dataset flows, but campaign order and attack-onset timelines are semi-synthetic. The pipeline assembles benign baselines, probe/recon escalation, and attack bursts (as well as benign-only and decoy sessions); the evaluation therefore measures this constructed forecasting scenario, not naturally time-ordered incidents from the source corpus.

## System architecture

```text
CICIoT2023 CSVs (local only)
        |
Full scan + class-balanced sampling
        |
Campaign construction -> chronological 70/15/15 split
        |
Per-flow traffic encoder -> causal trajectory windows
        |                                 |
        +--> FAISS precedent retrieval ---+
        |                                 |
Distance-weighted onset risk + family vote / ETA
        |                                 |
Adaptive conformal threshold       MITRE ATT&CK context
        +---------------------> triage explanations
                                      |
                         Precomputed results/ files
                                      |
                         Streamlit dashboard
```

The Streamlit deployment requires only the committed files in `results/`. Raw data, processed training arrays, trained models, and the FAISS index remain local and are not needed to run the dashboard.

## Network attack forecasting methodology

The local pipeline maps flow labels into attack families, trains a per-flow traffic encoder using a disjoint data pool, and represents causal ten-step windows as semantic trajectory embeddings. The target is attack onset within the next three steps (`H = 3`); only pre-onset windows are scored. Campaigns are split chronologically into train, validation, and test partitions (70/15/15), with disjoint flow pools. Validation negatives are used to calibrate thresholds.

## RAG architecture

The RAG forecaster searches a FAISS index of 69,783 training trajectories (151-dimensional embeddings) for the ten nearest precedents. It weights retrieved evidence by inverse distance to estimate onset risk, vote on an attack family, and estimate time to onset. The displayed triage card includes the top three precedents, their observed labels and distances, plus a mapped MITRE ATT&CK technique, tactic, and mitigation.

RAG complements the forecasting score by retrieving similar historical attack cases and relevant investigation/mitigation context. The RAG-Hybrid experiment adds retrieved-precedent evidence as features to a boosting model; it is a separate evaluated model, not evidence that retrieval independently improves prediction accuracy.

## Adaptive conformal alerting

The adaptive conformal forecaster uses a target miscoverage/false-alarm budget of `alpha = 0.05`. Its threshold and alpha are updated online using delayed label feedback (the label is revealed after the three-step forecast horizon). The dashboard shows the adaptive threshold, alpha history, alerts, and realized false-alarm rate. This experimental result is not a guarantee of production false-alarm performance under arbitrary distribution shift.

## Model comparison

The table reports the values in `results/model_comparison.csv`. Percentages are rounded for readability; the adaptive RAG row's reported values are also summarized below.

| Model | Precision | Recall | F1 | ROC-AUC | False-alarm rate | Early-warning rate | Mean lead time |
|---|---:|---:|---:|---:|---:|---:|---:|
| RAG-Forecaster (Adaptive Conformal) | 50.36% | 71.81% | 0.5920 | 0.9286 | 5.04% | 90.74% | 4.8401 steps |
| RAG-Forecaster (Static Conformal) | 49.84% | 77.88% | 0.6078 | 0.9286 | 5.59% | 93.83% | 4.9474 steps |
| RAG-Hybrid (Boosting + Retrieved Evidence, Adaptive Conformal) | 50.50% | 72.53% | 0.5954 | 0.9558 | 5.07% | 89.81% | 4.7801 steps |
| XGBoost | 50.70% | 78.60% | 0.6164 | 0.9578 | 5.45% | 92.90% | 4.9867 steps |
| Random Forest | 51.32% | 79.73% | 0.6245 | 0.9603 | 5.39% | 92.59% | 4.8767 steps |

## Experimental results

For **RAG-Forecaster (Adaptive Conformal)**, the saved result is recall **71.8%**, precision **50.4%**, F1-score **0.592**, ROC-AUC **0.93** (0.9286 in the CSV), false-alarm rate **5.04%**, early-warning rate **90.7%** (0.9074), and mean lead time **4.84 steps** (4.8401). The benchmark contains 14,614 pre-onset test windows, including 972 positives.

These are results for the evaluated constructed campaign/test split. The baseline rows are included for context: in this run, XGBoost and Random Forest have higher recall and F1 than the adaptive RAG row. The results do not establish that RAG independently improves prediction accuracy.

## Dashboard features

The dashboard (`app/streamlit_app.py`) provides four tabs:

1. **Live RAG Telemetry Replay** — precomputed risk, adaptive threshold, alerts, model outputs, retrieved precedents, and MITRE ATT&CK triage context.
2. **Attack Onset & Lead Time** — campaign-level lead times, family filters, and warning timelines.
3. **RAG vs XGBoost & Random Forest** — model metrics, ROC/precision-recall curves, false-alarm rates, adaptive alpha, and latency.
4. **Architecture & Dataset Audit** — architecture diagram, dataset/class counts, and optional encoder evaluation information.

The “live” replay is an interactive playback of the saved test stream, not a connection to live network traffic.

## Local installation

The full research pipeline requires the complete CICIoT2023 CSV collection and the root `requirements.txt` dependencies. Python 3.11 is the verified dashboard runtime; the pipeline requirements document a broader Python range.

```powershell
py -3.11 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
# Place the CICIoT2023 CSV files under data\raw\ (subfolders are supported).
python setup_and_run.py
python -m streamlit run app/streamlit_app.py
```

Running `setup_and_run.py` scans the local dataset, builds the knowledge base and models, evaluates the experiment, and writes precomputed dashboard assets to `results/`. It is not required for the Streamlit Cloud deployment when those result files are already committed.

## Streamlit Community Cloud deployment

1. Sign in at [share.streamlit.io](https://share.streamlit.io/).
2. Create an app from the public GitHub repository linked above, branch `main`.
3. Set the main file to `app/streamlit_app.py`.
4. Select Python 3.11.
5. Deploy. The dashboard dependency manifest is `app/requirements.txt`.

The repository must include all files listed under **Dashboard result files** in [DEPLOY.md](DEPLOY.md). The project `.gitignore` explicitly allows the results directory. Headless mode is enabled in `.streamlit/config.toml` for the non-interactive Cloud runner. The root pipeline dependencies, original dataset, model files, and FAISS index are not needed by Streamlit Cloud.

## Limitations

- Campaign sequencing is semi-synthetic; evaluation does not prove performance on naturally ordered production attacks.
- Results reflect one data sample, campaign construction, split, and configuration. Generalization to other networks and changing attack distributions requires further evaluation.
- The dashboard is a static replay of saved predictions; it does not ingest traffic, train models, or query a deployed knowledge base.
- Retrieved MITRE ATT&CK context is mapped from predicted families and should be treated as analyst guidance, not a validated incident determination.
- No claim is made that RAG alone improves predictive accuracy; the baselines in this experiment score higher on several metrics.

## References

1. E. C. P. Neto, S. Dadkhah, R. Ferreira, A. Zohourian, R. Lu, and A. A. Ghorbani, “CICIoT2023: A real-time dataset and benchmark for large-scale attacks in IoT environment,” *Sensors*, vol. 23, no. 13, p. 5941, 2023.
2. L. Breiman, “Random forests,” *Machine Learning*, vol. 45, no. 1, pp. 5–32, 2001.
3. T. Chen and C. Guestrin, “XGBoost: A scalable tree boosting system,” in *Proc. 22nd ACM SIGKDD*, 2016, pp. 785–794.
4. P. Lewis et al., “Retrieval-augmented generation for knowledge-intensive NLP tasks,” in *Advances in Neural Information Processing Systems 33*, 2020.
5. J. Johnson, M. Douze, and H. Jégou, “Billion-scale similarity search with GPUs,” *IEEE Transactions on Big Data*, vol. 7, no. 3, pp. 535–547, 2021.
6. V. Vovk, A. Gammerman, and G. Shafer, *Algorithmic Learning in a Random World*. Springer, 2005.
7. A. N. Angelopoulos and S. Bates, “Conformal prediction: A gentle introduction,” *Foundations and Trends in Machine Learning*, vol. 16, no. 4, pp. 494–591, 2023.
8. I. Gibbs and E. Candes, “Adaptive conformal inference under distribution shift,” in *Advances in Neural Information Processing Systems 34*, 2021.
9. B. E. Strom et al., “MITRE ATT&CK: Design and philosophy,” MITRE Technical Report, 2018.
