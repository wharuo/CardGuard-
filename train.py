
import argparse, os, joblib, numpy as np, pandas as pd
from .config import load_config
from .utils import set_seed, save_json
from .data import load_dataset, split_data
from .features import FeaturePipeline
from .models import make_model, tune_model
from .metrics import pick_threshold, compute_metrics
from .monitoring import drift_report
import warnings
warnings.filterwarnings("ignore")

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--config', type=str, required=True)
    args = parser.parse_args()

    cfg = load_config(args.config)
    set_seed(cfg.seed)

    # MLflow setup
    use_mlflow = cfg.mlflow.get("enabled", False)
    if use_mlflow:
        import mlflow
        mlflow.set_tracking_uri(cfg.mlflow.get("tracking_uri", "mlruns"))
        mlflow.set_experiment(cfg.mlflow.get("experiment", "CardGuard"))
        mlflow.start_run()
        mlflow.log_params({
            "region": cfg.domain.get("region", "CA"),
            "currency": cfg.domain.get("currency", "CAD"),
            "model_type": cfg.training.get("model_type", "rf"),
        })

    df = load_dataset(cfg.data['path'])
    target = cfg.data['target']

    (X_tr, y_tr), (X_val, y_val), (X_te, y_te) = split_data(
        df, target, cfg.data['test_size'], cfg.data['val_size'], cfg.seed, cfg.data.get('stratify', True)
    )

    fp = FeaturePipeline(
        scale_amount=cfg.features.get('scale_amount', True),
        numeric_impute_strategy=cfg.features.get('numeric_impute_strategy', "median"),
        drop_leakage=cfg.features.get('drop_leakage', True)
    )
    X_tr_f = fp.fit_transform(X_tr).values
    X_val_f = fp.transform(X_val).values
    X_te_f = fp.transform(X_te).values

    # Tuning (Optuna) for LGBM/XGB if enabled
    model_type = cfg.training.get('model_type', 'rf')
    if cfg.training.get('tuning', {}).get('enabled', False) and model_type in ("lgbm", "xgb"):
        best_params, best_score = tune_model(
            base_type=model_type,
            X=np.asarray(X_tr_f),
            y=np.asarray(y_tr.values),
            seed=cfg.seed,
            n_trials=cfg.training['tuning'].get('n_trials', 30),
            sampler=cfg.training['tuning'].get('sampler', 'tpe'),
            timeout=cfg.training['tuning'].get('timeout', 600)
        )
        if use_mlflow:
            import mlflow
            mlflow.log_params({f"tuned_{k}": v for k, v in best_params.items()})
            mlflow.log_metric("cv_pr_auc", best_score)
        # Merge tuned params into training config
        cfg.training[model_type].update(best_params)

    model = make_model({**cfg.training, "seed": cfg.seed})
    model.fit(X_tr_f, y_tr)

    # Validation to set threshold
    y_val_prob = model.predict_proba(X_val_f)[:,1]
    thr = pick_threshold(y_val, y_val_prob, strategy=cfg.evaluation.get('threshold_strategy', 'max_f1'))
    np.save(cfg.evaluation.get('drift_baseline_path', 'reports/baseline_scores.npy'), y_val_prob)

    # Evaluate on test
    y_te_prob = model.predict_proba(X_te_f)[:,1]
    np.save(cfg.evaluation.get('drift_current_path', 'reports/current_scores.npy'), y_te_prob)

    metrics = compute_metrics(y_te, y_te_prob, threshold=thr)
    # Drift monitoring
    drep = drift_report(y_val_prob, y_te_prob)
    metrics["drift"] = drep

    save_json(metrics, cfg.evaluation['report_path'])

    # Save bundle
    os.makedirs(os.path.dirname(cfg.artifacts['model_path']), exist_ok=True)
    joblib.dump({"model": model, "feature_pipeline": fp}, cfg.artifacts['model_path'])

    print("Training complete. Metrics saved to", cfg.evaluation['report_path'])
    print("Model saved to", cfg.artifacts['model_path'])
    print(metrics)

    if use_mlflow:
        import mlflow, json
        # Log metrics and artifacts
        for k, v in metrics.items():
            if isinstance(v, (int, float)):
                mlflow.log_metric(k, v)
        # Log JSON report
        mlflow.log_artifact(cfg.evaluation['report_path'])
        # Log model file
        mlflow.log_artifact(cfg.artifacts['model_path'])
        mlflow.end_run()

if __name__ == '__main__':
    main()
