
from typing import Dict, Any, Tuple
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
import numpy as np

def make_model(cfg: Dict[str, Any]):
    mtype = cfg.get('model_type', 'rf')
    cw = cfg.get('class_weight', None)
    class_weight = cw if cw in (None, 'balanced') else None

    if mtype == 'rf':
        params = cfg.get('rf', {})
        return RandomForestClassifier(**params, class_weight=class_weight, random_state=cfg.get('seed', 42))
    elif mtype == 'logreg':
        params = cfg.get('logreg', {})
        return LogisticRegression(**params, class_weight=class_weight, n_jobs=None)
    elif mtype == 'xgb':
        from xgboost import XGBClassifier
        params = cfg.get('xgb', {})
        return XGBClassifier(
            n_estimators=params.get('n_estimators', 600),
            max_depth=params.get('max_depth', 8),
            subsample=params.get('subsample', 0.8),
            colsample_bytree=params.get('colsample_bytree', 0.8),
            n_jobs=params.get('n_jobs', -1),
            eval_metric="logloss",
            tree_method="hist"
        )
    elif mtype == 'lgbm':
        from lightgbm import LGBMClassifier
        params = cfg.get('lgbm', {})
        return LGBMClassifier(
            n_estimators=params.get('n_estimators', 800),
            num_leaves=params.get('num_leaves', 64),
            learning_rate=params.get('learning_rate', 0.05),
            subsample=params.get('subsample', 0.8),
            colsample_bytree=params.get('colsample_bytree', 0.8),
            class_weight=class_weight,
            n_jobs=params.get('n_jobs', -1)
        )
    else:
        raise ValueError(f"Unknown model_type: {mtype}")

def tune_model(base_type: str, X, y, seed: int, n_trials: int = 30, sampler: str = "tpe", timeout: int = 600):
    import optuna
    if sampler == "random":
        sampler_obj = optuna.samplers.RandomSampler(seed=seed)
    else:
        sampler_obj = optuna.samplers.TPESampler(seed=seed)

    def objective(trial: optuna.Trial):
        if base_type == "lgbm":
            from lightgbm import LGBMClassifier
            params = {
                "n_estimators": trial.suggest_int("n_estimators", 300, 1200, step=100),
                "num_leaves": trial.suggest_int("num_leaves", 31, 255),
                "learning_rate": trial.suggest_float("learning_rate", 1e-3, 0.2, log=True),
                "subsample": trial.suggest_float("subsample", 0.5, 1.0),
                "colsample_bytree": trial.suggest_float("colsample_bytree", 0.5, 1.0),
                "min_child_samples": trial.suggest_int("min_child_samples", 5, 200),
                "n_jobs": -1,
                "class_weight": "balanced",
            }
            model = LGBMClassifier(**params)
        elif base_type == "xgb":
            from xgboost import XGBClassifier
            params = {
                "n_estimators": trial.suggest_int("n_estimators", 300, 1200, step=100),
                "max_depth": trial.suggest_int("max_depth", 3, 12),
                "learning_rate": trial.suggest_float("learning_rate", 1e-3, 0.2, log=True),
                "subsample": trial.suggest_float("subsample", 0.5, 1.0),
                "colsample_bytree": trial.suggest_float("colsample_bytree", 0.5, 1.0),
                "reg_lambda": trial.suggest_float("reg_lambda", 1e-3, 10.0, log=True),
                "n_jobs": -1,
                "eval_metric": "logloss",
                "tree_method": "hist",
            }
            model = XGBClassifier(**params)
        else:
            raise ValueError("Only lgbm/xgb supported for tuning")

        # Use stratified CV to evaluate PR-AUC (better for imbalanced)
        from sklearn.model_selection import StratifiedKFold
        from sklearn.metrics import average_precision_score
        skf = StratifiedKFold(n_splits=3, shuffle=True, random_state=seed)
        scores = []
        for tr, va in skf.split(X, y):
            model.fit(X[tr], y[tr])
            proba = model.predict_proba(X[va])[:,1]
            scores.append(average_precision_score(y[va], proba))
        return float(np.mean(scores))

    study = optuna.create_study(direction="maximize", sampler=sampler_obj)
    study.optimize(objective, n_trials=n_trials, timeout=timeout)
    return study.best_params, study.best_value
