# Streamlit Community Cloud deployment

The dashboard at `app/streamlit_app.py` reads only precomputed files from `results/`. It does not need the CICIoT2023 source data, processed training arrays, trained models, or FAISS index. Run the research pipeline locally only when regenerating experiment outputs.

## Dashboard result files

All of these files are required and must be committed:

- `results/test_stream_predictions.csv`
- `results/model_comparison.csv`
- `results/lead_times.csv`
- `results/dataset_audit.json`
- `results/rag_config.json`

`results/encoder_report.json` is optional; the dashboard skips its encoder details if it is absent. Figures in `results/figures/` are generated research outputs and are not read by the dashboard. Keep `results/` tracked; the project `.gitignore` explicitly allows it.

## Generate or refresh results locally

Only run this pipeline when you need to regenerate results. It requires the complete local CICIoT2023 dataset:

```powershell
py -3.11 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
# Put CICIoT2023 CSV files under data\raw\ (subfolders are supported).
python setup_and_run.py
python -m streamlit run app/streamlit_app.py
```

The full pipeline writes its outputs to `results/`; verify the five required dashboard files exist before pushing an update. The original dataset, processed arrays, trained model files, and FAISS index are intentionally excluded from Git.

## Publish the new GitHub repository

This project is intended for the new public repository `RAG_Network_Attack_Forecasting`; do not configure or push to any previous project remote. After creating/authenticating to GitHub, verify that the sole push destination is the new repository and that the staging list contains no dataset, model, credential, or archive files before committing.

## Deploy on Streamlit Community Cloud

1. Open [Streamlit Community Cloud](https://share.streamlit.io/) and sign in with GitHub.
2. Create an app from `RAG_Network_Attack_Forecasting`.
3. Select branch `main`.
4. Set **Main file path** to `app/streamlit_app.py`.
5. Select Python 3.11. The dashboard was checked with Python 3.11; no Python 3.12 runtime verification is claimed.
6. Deploy. Streamlit installs the dashboard-only packages listed in `app/requirements.txt`.

The app's data paths are based on the project directory, not the current working directory. If required outputs are absent, it stops with a message naming the missing files. Optional encoder details are omitted when `encoder_report.json` is unavailable.

`.streamlit/config.toml` enables headless mode so the non-interactive Cloud runner skips Streamlit's first-run email prompt.

## Post-deployment checks

- Open the actual app URL and verify all four tabs render.
- Check KPI values against `results/model_comparison.csv`.
- Check the replay, campaign lead-time, comparison, and dataset-audit charts.
- Confirm retrieved precedents and MITRE ATT&CK fields appear in the replay triage card.
- Review Streamlit Cloud logs for missing dependencies or runtime errors.
- Replace the `STREAMLIT_APP_URL` placeholder in `README.md` only after the actual deployment URL is available, then commit and push that README update.
