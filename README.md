# Adaptive Explainable IoT IDS Using SHAP and LIME

This project demonstrates BENIGN/ATTACK detection plus adaptive explanation.

- SHAP = global explanation: what features generally matter to the IDS.
- LIME = local explanation: why one specific suspicious or uncertain flow got its result.
- LIME is skipped for high-confidence BENIGN traffic.

Included sample data is synthetic UNSW-NB15-style data for classroom demonstration, not the official dataset.

## Run on Windows
1. Run `setup_windows.bat` once.
2. Run `run_windows.bat`.
3. Open `http://127.0.0.1:5000`.
4. Go to Train and click Train models.
5. Go to Inspect and test `data/sample_benign_flows.csv` then `data/sample_attack_flows.csv`.

For final research experiments, replace the sample with a properly prepared official UNSW-NB15 or CICIDS2017 CSV containing the required columns shown in the Data page.
