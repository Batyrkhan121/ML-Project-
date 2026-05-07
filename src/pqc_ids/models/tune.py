"""Hyperparameter tuning for LightGBM via Optuna.

Reads pre-processed train.parquet / val.parquet (output of Phase 2 preprocessing).
Optimises binary F1 on validation set.  Saves best params to
``artifacts/reports/best_params.json``.

Usage::

    python -m pqc_ids.models.tune           # 50 trials (default)
    python -m pqc_ids.models.tune --trials 20
    make tune
"""

from __future__ import annotations

import argparse
import json
import sys
import warnings
from pathlib import Path

import lightgbm as lgb
import numpy as np
import optuna
import pandas as pd
import structlog
from sklearn.metrics import f1_score

sys.path.insert(0, str(Path(__file__).resolve().parent.parent.parent))

from pqc_ids.config import PROCESSED_DIR, RANDOM_STATE, REPORTS_DIR
from pqc_ids.logging_setup import configure_logging

configure_logging()
log = structlog.get_logger(__name__)

_LABEL = "label"


def _load_split(path: Path) -> tuple[np.ndarray, np.ndarray]:
    df = pd.read_parquet(path)
    feat_cols = [c for c in df.columns if c != _LABEL]
    return df[feat_cols].values, df[_LABEL].values


def tune_lightgbm(
    n_trials: int = 50,
    *,
    train_path: Path | None = None,
    val_path: Path | None = None,
) -> dict[str, object]:
    """Run Optuna study and return the best hyperparameter dict.

    The dict is also written to ``artifacts/reports/best_params.json``.
    Fits are done on train only; F1 is measured on val at threshold 0.5
    (threshold optimisation happens separately in threshold.py).
    """
    tr_path = train_path or PROCESSED_DIR / "train.parquet"
    v_path = val_path or PROCESSED_DIR / "val.parquet"
    log.info("tune.loading", train=str(tr_path), val=str(v_path))

    X_tr, y_tr = _load_split(tr_path)
    X_v, y_v = _load_split(v_path)
    log.info(
        "tune.data_ready",
        n_train=len(X_tr),
        n_val=len(X_v),
        n_features=X_tr.shape[1],
        pos_rate_train=round(y_tr.mean(), 4),
    )

    def objective(trial: optuna.Trial) -> float:
        params: dict[str, object] = {
            "num_leaves": trial.suggest_int("num_leaves", 15, 127),
            "max_depth": trial.suggest_int("max_depth", 3, 12),
            "learning_rate": trial.suggest_float("learning_rate", 0.01, 0.3, log=True),
            "n_estimators": trial.suggest_int("n_estimators", 200, 1000),
            "min_child_samples": trial.suggest_int("min_child_samples", 5, 80),
            "reg_alpha": trial.suggest_float("reg_alpha", 1e-8, 10.0, log=True),
            "reg_lambda": trial.suggest_float("reg_lambda", 1e-8, 10.0, log=True),
            "subsample": trial.suggest_float("subsample", 0.6, 1.0),
            "colsample_bytree": trial.suggest_float("colsample_bytree", 0.6, 1.0),
            # fixed
            "class_weight": "balanced",
            "random_state": RANDOM_STATE,
            "n_jobs": -1,
            "verbose": -1,
        }
        model = lgb.LGBMClassifier(**params)  # type: ignore[arg-type]

        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            model.fit(
                X_tr,
                y_tr,
                eval_set=[(X_v, y_v)],
                callbacks=[
                    lgb.early_stopping(stopping_rounds=50, verbose=False),
                    lgb.log_evaluation(period=-1),
                ],
            )

        prob = model.predict_proba(X_v)[:, 1]
        pred = (prob >= 0.5).astype(int)
        score = f1_score(y_v, pred, pos_label=1, average="binary", zero_division=0)

        # Store best_iteration so finalize can reproduce the same stopping point
        trial.set_user_attr("best_iteration", int(model.best_iteration_))
        return float(score)

    optuna.logging.set_verbosity(optuna.logging.WARNING)
    sampler = optuna.samplers.TPESampler(seed=RANDOM_STATE)
    study = optuna.create_study(direction="maximize", sampler=sampler)

    log.info("tune.start", n_trials=n_trials)
    study.optimize(objective, n_trials=n_trials, show_progress_bar=True)

    best = study.best_trial
    best_params: dict[str, object] = {
        **best.params,
        "best_iteration": best.user_attrs["best_iteration"],
        # fixed params reproduced for the finalize step
        "class_weight": "balanced",
        "random_state": RANDOM_STATE,
        "n_jobs": -1,
        "verbose": -1,
    }

    REPORTS_DIR.mkdir(parents=True, exist_ok=True)
    out_path = REPORTS_DIR / "best_params.json"
    out_path.write_text(json.dumps(best_params, indent=2))

    log.info(
        "tune.done",
        best_val_f1=round(best.value, 4),
        best_iteration=best.user_attrs["best_iteration"],
        params=best.params,
        saved=str(out_path),
    )
    return best_params


def _cli() -> None:
    parser = argparse.ArgumentParser(description="PQC-IDS LightGBM tuner")
    parser.add_argument(
        "--trials",
        type=int,
        default=50,
        dest="n_trials",
        help="Number of Optuna trials (default: 50)",
    )
    args = parser.parse_args()
    tune_lightgbm(n_trials=args.n_trials)


if __name__ == "__main__":
    _cli()
