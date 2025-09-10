# CardGuard — Credit Card Fraud Detection (Refactored)

CardGuard is a **from-scratch, modular** reimplementation and enhancement of a credit card fraud detection system.
It reorganizes the project into clean, production-friendly components with reproducible training, evaluation, and inference.

> This deliverable was created by refactoring and significantly extending an uploaded project structure while preserving **license obligations** (see `LICENSE`).
> All code in `src/` is newly authored for this version, with an original architecture, naming, documentation, and tests.

## Key Improvements
- **Modular architecture (`src/cardguard/`)** separating data, features, models, and evaluation.
- **Config-driven** training via YAML (`configs/train_default.yaml`).
- **Robust metrics**: ROC-AUC, PR-AUC, Recall@Precision, confusion matrix, class report.
- **Imbalanced learning strategies**: class weighting and optional random undersampling.
- **Reproducible splits** with stratification and fixed seeds.
- **CLI tools**: `train.py`, `evaluate.py`, and `predict.py`.
- **Experiment logging** to JSON artifacts in `reports/`.
- **Unit tests** for core utilities.

## Quickstart
```bash
pip install -r requirements.txt
python -m cardguard.train --config configs/train_default.yaml
python -m cardguard.evaluate --model_path models/latest.joblib --data_path data/creditcard.csv
python -m cardguard.predict --model_path models/latest.joblib --input_csv data/sample_scored.csv --output_csv reports/scored.csv
```

If you don't have a dataset yet, place `creditcard.csv` (V1..V28, Amount, Class) in `data/`.

## Project Layout
```
ccfd_pro/
  configs/
    train_default.yaml
  data/
  models/
  notebooks/
  reports/
  src/cardguard/
    __init__.py
    config.py
    data.py
    features.py
    models.py
    metrics.py
    train.py
    evaluate.py
    predict.py
    utils.py
  tests/
    test_metrics.py
  LICENSE
  README.md
  requirements.txt
```

## License & Attribution
This refactoring is released under MIT (see `LICENSE`). If any original third-party assets are reused,
their licenses are preserved and noted.


## Canada-focused Settings
- `domain.region: "CA"` and `domain.currency: "CAD"` for Canadian transactions (e.g., Interac e-Transfer, e‑commerce, card-not-present).
- Config slots for `high_risk_merchants` to adapt thresholds/policies by MCCs common in Canadian market.

## Models & Auto Tuning
- **LightGBM** and **XGBoost** supported via `training.model_type` = `lgbm` or `xgb`.
- **Optuna** tuning: set `training.tuning.enabled: true`. Optimizes PR-AUC through stratified CV.

## sklearn Pipelines
- Full preprocessing using `ColumnTransformer` + `Pipeline` with numeric imputation and scaling (leakage-safe).

## Drift Monitoring
- **KS** statistic and **PSI** implemented in `cardguard.monitoring`.
- Validation scores saved as baseline; test/current scores compared for PSI severity flags (low/moderate/high).

## MLflow
- Toggle with `mlflow.enabled`. Logs params, metrics, artifacts locally (default `mlruns`) or remote server.

## Docker & Makefile
Build and run with Docker:
```bash
make docker-build
make docker-run CMD="python -m cardguard.train --config configs/train_default.yaml"
```

## Notes on Compliance (Canada)
This codebase is provided as a reference implementation. When handling real cardholder data in Canada,
ensure adherence to **PIPEDA** and **PCI DSS** requirements (tokenization, data minimization, encryption in transit/at rest,
access controls, audit logging).
