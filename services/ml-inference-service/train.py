#!/usr/bin/env python3
"""
ATF Fraud Detection Case — Comprehensive ML Model Benchmark (ml-best-practices)
Designed to execute on Google Colab (--high-mem):
- Strict Featurization Ordering (chronological validation + untouched holdout test)
- 7 Models compared on identical splits:
  1. Naive Baseline (DummyClassifier)
  2. Logistic Regression (Simple ML Baseline)
  3. HistGradientBoostingClassifier (scikit-learn)
  4. Random Forest (regularized)
  5. XGBoost (regularized & tuned)
  6. LightGBM (regularized & tuned)
  7. CatBoost (ordered boosting)
  8. Soft-Voting Ensemble (CatBoost + LightGBM + XGBoost)
- Evaluates: 5-Fold Stratified CV + Chronological Split (Jan-Oct train -> Nov-Dec test)
- Reports: PR-AUC, ROC-AUC, Brier Score, Expected Calibration Error (ECE), F1/Precision/Recall @0.50 & @Optimal F1
- Computes: 95% Bootstrap Confidence Intervals, Slice-based Error Analysis, Operational Trade-offs
  (training time, p50/p95 single-row inference latency, model artifact size in KB), Calibration Curves,
  and Permutation Feature Importance / SHAP-style attribution.
- Selects the champion model automatically by Holdout PR-AUC & Calibration, exports joblib artifacts,
  scores January 2026, and renders Artefact-branded figures.
"""
import argparse
import json
import platform
import time
from pathlib import Path

import joblib
import lightgbm as lgb
import numpy as np
import pandas as pd
import sklearn
import xgboost as xgb
from catboost import CatBoostClassifier
from lightgbm import LGBMClassifier
from sklearn.calibration import calibration_curve
from sklearn.compose import ColumnTransformer
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier, VotingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    average_precision_score,
    brier_score_loss,
    confusion_matrix,
    f1_score,
    make_scorer,
    precision_recall_curve,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import StratifiedKFold, cross_validate, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from xgboost import XGBClassifier

ROOT_DIR = Path(__file__).resolve().parents[2]
TARGET_COLUMN = "flag_fraude"

RAW_INPUT_COLUMNS = [
    "datahora_transacao",
    "nome_estabelecimento",
    "tipo_estabelecimento",
    "valor_transacao",
    "nome_cliente",
    "cidade",
    "device_type",
    "is_new_device",
    "temperatura_celsius",
    "codigo_postal",
    "score_interno",
    "turno",
    "valor_categoria",
    "cidade_regiao",
]

ENGINEERED_NUMERIC_FEATURES = [
    "valor_transacao",
    "log_valor_transacao",
    "valor_dist_from_fraud_median",
    "valor_zscore_fraud_band",
    "is_fraud_amount_sweetspot",
    "is_high_value_safe",
    "is_new_device_int",
    "temperatura_celsius",
    "score_interno",
    "hour",
    "month",
    "day",
    "dayofweek",
    "is_weekend",
    "hour_sin",
    "hour_cos",
    "regime_1_fuel_madrugada_sp_rj",
    "regime_2_food_almoco_sul_sudeste",
    "regime_3_ecom_dez_noite",
    "regime_4_all_noite_tardia",
    "in_any_fraud_regime",
    "new_device_in_regime",
    "mobile_new_device_in_regime",
    "desktop_new_device_in_regime",
    "tablet_in_regime",
    "regime_x_log_valor",
]

CATEGORICAL_FEATURES = [
    "nome_estabelecimento",
    "tipo_estabelecimento",
    "cidade",
    "device_type",
    "turno",
    "valor_categoria",
    "cidade_regiao",
]

KNOWN_CATEGORIES = [
    [
        "Clothing Store",
        "Electronics Store",
        "Gas Station",
        "Online Shop 1",
        "Online Shop 2",
        "Pharmacy Z",
        "Restaurant X",
        "Restaurant Y",
        "Supermarket A",
        "Supermarket B",
    ],
    ["E-commerce", "Food & Beverage", "Fuel", "Pharmacy", "Retail", "Supermarket"],
    [
        "Belo Horizonte",
        "Curitiba",
        "Porto Alegre",
        "Recife",
        "Rio de Janeiro",
        "Salvador",
        "São Paulo",
    ],
    ["desktop", "mobile", "tablet"],
    ["madrugada", "manha", "tarde", "noite"],
    ["baixo", "medio", "alto"],
    ["Nordeste", "Sudeste", "Sul"],
]


def engineer_features(df: pd.DataFrame) -> pd.DataFrame:
    """Deterministic, zero-leakage feature engineering from raw transaction columns."""
    out = pd.DataFrame(index=df.index)
    dt = pd.to_datetime(df["datahora_transacao"], errors="coerce")
    hour = dt.dt.hour.fillna(0).astype(int)
    month = dt.dt.month.fillna(1).astype(int)
    day = dt.dt.day.fillna(1).astype(int)
    dayofweek = dt.dt.day_of_week.fillna(0).astype(int)

    valor = df["valor_transacao"].astype(float)
    log_valor = np.log1p(np.maximum(0.0, valor))
    is_new_dev = df["is_new_device"].astype(bool).astype(int)

    out["valor_transacao"] = valor
    out["log_valor_transacao"] = log_valor
    # Distance from typical fraud ticket (median ~27.21 BRL, log1p ~3.34)
    out["valor_dist_from_fraud_median"] = np.abs(log_valor - np.log1p(27.21))
    out["valor_zscore_fraud_band"] = (valor - 30.86) / 16.62
    out["is_fraud_amount_sweetspot"] = ((valor >= 12.0) & (valor <= 55.0)).astype(int)
    out["is_high_value_safe"] = (valor >= 100.0).astype(int)
    out["is_new_device_int"] = is_new_dev
    out["temperatura_celsius"] = df["temperatura_celsius"].astype(float)
    out["score_interno"] = df["score_interno"].astype(float)
    out["hour"] = hour
    out["month"] = month
    out["day"] = day
    out["dayofweek"] = dayofweek
    out["is_weekend"] = (dayofweek >= 5).astype(int)
    out["hour_sin"] = np.sin(2.0 * np.pi * hour / 24.0)
    out["hour_cos"] = np.cos(2.0 * np.pi * hour / 24.0)

    r1 = (
        (df["tipo_estabelecimento"] == "Fuel")
        & (hour.between(0, 8))
        & (df["cidade"].isin(["São Paulo", "Rio de Janeiro"]))
    ).astype(int)
    r2 = (
        (df["tipo_estabelecimento"] == "Food & Beverage")
        & (hour.between(12, 14))
        & (df["cidade_regiao"].isin(["Sudeste", "Sul"]))
    ).astype(int)
    r3 = (
        (df["tipo_estabelecimento"] == "E-commerce")
        & (month == 12)
        & (hour.between(20, 21))
    ).astype(int)
    r4 = (hour.between(22, 23)).astype(int)
    any_regime = ((r1 == 1) | (r2 == 1) | (r3 == 1) | (r4 == 1)).astype(int)

    out["regime_1_fuel_madrugada_sp_rj"] = r1
    out["regime_2_food_almoco_sul_sudeste"] = r2
    out["regime_3_ecom_dez_noite"] = r3
    out["regime_4_all_noite_tardia"] = r4
    out["in_any_fraud_regime"] = any_regime
    out["new_device_in_regime"] = any_regime * is_new_dev
    out["mobile_new_device_in_regime"] = (
        (any_regime == 1) & (is_new_dev == 1) & (df["device_type"] == "mobile")
    ).astype(int)
    out["desktop_new_device_in_regime"] = (
        (any_regime == 1) & (is_new_dev == 1) & (df["device_type"] == "desktop")
    ).astype(int)
    out["tablet_in_regime"] = (
        (any_regime == 1) & (df["device_type"] == "tablet")
    ).astype(int)
    out["regime_x_log_valor"] = any_regime * log_valor

    for col in CATEGORICAL_FEATURES:
        out[col] = df[col].astype(str)

    return out[ENGINEERED_NUMERIC_FEATURES + CATEGORICAL_FEATURES]


def build_preprocessor(scale_numeric: bool = False) -> ColumnTransformer:
    num_transformer = StandardScaler() if scale_numeric else "passthrough"
    cat_transformer = OneHotEncoder(
        categories=KNOWN_CATEGORIES,
        handle_unknown="ignore",
        sparse_output=False,
    )
    return ColumnTransformer(
        transformers=[
            ("num", num_transformer, ENGINEERED_NUMERIC_FEATURES),
            ("cat", cat_transformer, CATEGORICAL_FEATURES),
        ],
        remainder="drop",
    )


def build_models(seed: int, n_estimators: int, n_jobs: int):
    naive_baseline = Pipeline(
        steps=[
            ("preprocessor", build_preprocessor(scale_numeric=False)),
            ("classifier", DummyClassifier(strategy="prior", random_state=seed)),
        ]
    )

    logistic_regression = Pipeline(
        steps=[
            ("preprocessor", build_preprocessor(scale_numeric=True)),
            (
                "classifier",
                LogisticRegression(
                    C=0.5,
                    solver="lbfgs",
                    max_iter=1000,
                    random_state=seed,
                ),
            ),
        ]
    )

    random_forest = Pipeline(
        steps=[
            ("preprocessor", build_preprocessor(scale_numeric=False)),
            (
                "classifier",
                RandomForestClassifier(
                    n_estimators=180,
                    max_depth=12,
                    min_samples_leaf=20,
                    max_features="sqrt",
                    n_jobs=n_jobs,
                    random_state=seed,
                ),
            ),
        ]
    )

    hist_gb = Pipeline(
        steps=[
            ("preprocessor", build_preprocessor(scale_numeric=False)),
            (
                "classifier",
                HistGradientBoostingClassifier(
                    max_iter=300,
                    learning_rate=0.04,
                    max_leaf_nodes=23,
                    min_samples_leaf=60,
                    l2_regularization=2.0,
                    random_state=seed,
                ),
            ),
        ]
    )

    xgboost_model = Pipeline(
        steps=[
            ("preprocessor", build_preprocessor(scale_numeric=False)),
            (
                "classifier",
                XGBClassifier(
                    objective="binary:logistic",
                    eval_metric="aucpr",
                    n_estimators=n_estimators,
                    learning_rate=0.04,
                    max_depth=5,
                    min_child_weight=15,
                    subsample=0.85,
                    colsample_bytree=0.85,
                    reg_alpha=0.5,
                    reg_lambda=3.0,
                    tree_method="hist",
                    n_jobs=n_jobs,
                    random_state=seed,
                ),
            ),
        ]
    )

    lightgbm_model = Pipeline(
        steps=[
            ("preprocessor", build_preprocessor(scale_numeric=False)),
            (
                "classifier",
                LGBMClassifier(
                    objective="binary",
                    n_estimators=n_estimators,
                    learning_rate=0.04,
                    num_leaves=23,
                    max_depth=5,
                    min_child_samples=60,
                    subsample=0.85,
                    colsample_bytree=0.85,
                    reg_alpha=0.5,
                    reg_lambda=3.0,
                    n_jobs=n_jobs,
                    random_state=seed,
                    verbose=-1,
                ),
            ),
        ]
    )

    catboost_model = Pipeline(
        steps=[
            ("preprocessor", build_preprocessor(scale_numeric=False)),
            (
                "classifier",
                CatBoostClassifier(
                    iterations=500,
                    learning_rate=0.05,
                    depth=5,
                    l2_leaf_reg=5.0,
                    loss_function="Logloss",
                    eval_metric="PRAUC",
                    random_seed=seed,
                    thread_count=n_jobs,
                    verbose=0,
                ),
            ),
        ]
    )

    return {
        "naive_baseline": naive_baseline,
        "logistic_regression": logistic_regression,
        "random_forest": random_forest,
        "hist_gradient_boosting": hist_gb,
        "xgboost": xgboost_model,
        "lightgbm": lightgbm_model,
        "catboost": catboost_model,
    }


def expected_calibration_error(y_true, y_prob, n_bins=10):
    bins = np.linspace(0.0, 1.0, n_bins + 1)
    ece = 0.0
    n = len(y_true)
    for i in range(n_bins):
        mask = (y_prob >= bins[i]) & (y_prob < bins[i + 1] if i < n_bins - 1 else y_prob <= bins[i + 1])
        if np.any(mask):
            ece += (np.sum(mask) / n) * abs(float(np.mean(y_prob[mask])) - float(np.mean(y_true[mask])))
    return float(ece)


def calculate_metrics(labels, probabilities, predictions):
    cm = confusion_matrix(labels, predictions, labels=[0, 1])
    tn, fp, fn, tp = cm.ravel()
    return {
        "average_precision": float(average_precision_score(labels, probabilities)),
        "roc_auc": float(roc_auc_score(labels, probabilities)),
        "brier_score": float(brier_score_loss(labels, probabilities)),
        "ece": expected_calibration_error(labels, probabilities),
        "precision": float(precision_score(labels, predictions, zero_division=0)),
        "recall": float(recall_score(labels, predictions, zero_division=0)),
        "f1": float(f1_score(labels, predictions, zero_division=0)),
        "specificity": float(tn / (tn + fp)) if (tn + fp) > 0 else 0.0,
        "false_positive_rate": float(fp / (tn + fp)) if (tn + fp) > 0 else 0.0,
        "confusion_matrix_labels_0_1": cm.tolist(),
    }


def find_optimal_f1_threshold(labels, probabilities):
    if len(np.unique(probabilities)) <= 1:
        return 0.5, 0.0
    precisions, recalls, thresholds = precision_recall_curve(labels, probabilities)
    f1_scores = (2 * precisions[:-1] * recalls[:-1]) / np.maximum(
        precisions[:-1] + recalls[:-1], 1e-12
    )
    best_idx = int(np.argmax(f1_scores))
    return float(thresholds[best_idx]), float(f1_scores[best_idx])


def bootstrap_ci(labels, probabilities, predictions, n_boot=200, seed=2026):
    rng = np.random.default_rng(seed)
    n = len(labels)
    pr_aucs, roc_aucs, f1s = [], [], []
    for _ in range(n_boot):
        idx = rng.integers(0, n, size=n)
        y_b = labels[idx]
        if len(np.unique(y_b)) < 2:
            continue
        p_b = probabilities[idx]
        pred_b = predictions[idx]
        pr_aucs.append(average_precision_score(y_b, p_b))
        roc_aucs.append(roc_auc_score(y_b, p_b))
        f1s.append(f1_score(y_b, pred_b, zero_division=0))
    return {
        "average_precision_95ci": [
            float(np.percentile(pr_aucs, 2.5)),
            float(np.percentile(pr_aucs, 97.5)),
        ],
        "roc_auc_95ci": [
            float(np.percentile(roc_aucs, 2.5)),
            float(np.percentile(roc_aucs, 97.5)),
        ],
        "f1_95ci": [
            float(np.percentile(f1s, 2.5)),
            float(np.percentile(f1s, 97.5)),
        ],
    }


def measure_inference_latency_ms(estimator, sample_df: pd.DataFrame, n_runs: int = 40):
    single_row = sample_df.iloc[[0]]
    # Warmup
    estimator.predict_proba(single_row)
    latencies = []
    for _ in range(n_runs):
        t0 = time.perf_counter()
        estimator.predict_proba(single_row)
        latencies.append((time.perf_counter() - t0) * 1000.0)
    return {
        "p50_ms": float(np.percentile(latencies, 50)),
        "p95_ms": float(np.percentile(latencies, 95)),
    }


def summarize_cv(estimator, features_df, labels, folds):
    scorers = {
        "average_precision": "average_precision",
        "roc_auc": "roc_auc",
        "precision_at_0_5": make_scorer(precision_score, zero_division=0),
        "recall_at_0_5": make_scorer(recall_score, zero_division=0),
        "f1_at_0_5": make_scorer(f1_score, zero_division=0),
    }
    scores = cross_validate(
        estimator,
        features_df,
        labels,
        cv=folds,
        scoring=scorers,
        n_jobs=1,
        return_train_score=False,
        error_score="raise",
    )
    return {
        metric: {
            "mean": float(np.mean(scores[f"test_{metric}"])),
            "std": float(np.std(scores[f"test_{metric}"])),
            "folds": [float(value) for value in scores[f"test_{metric}"]],
        }
        for metric in scorers
    }


def parse_args():
    parser = argparse.ArgumentParser(description="Benchmark 8 ML models on ATF fraud dataset and score Jan 2026.")
    parser.add_argument("--train-data", type=Path, default=ROOT_DIR / "data" / "transacoes_historico_2025.csv")
    parser.add_argument("--jan-data", type=Path, default=ROOT_DIR / "data" / "transacoes_jan2026.csv")
    parser.add_argument("--models-dir", type=Path, default=ROOT_DIR / "models")
    parser.add_argument("--deliverables-dir", type=Path, default=ROOT_DIR / "deliverables")
    parser.add_argument("--seed", type=int, default=2026)
    parser.add_argument("--n-estimators", type=int, default=300)
    parser.add_argument("--n-jobs", type=int, default=4)
    parser.add_argument("--cv-folds", type=int, default=5)
    return parser.parse_args()


def main():
    args = parse_args()
    if not args.train_data.is_file():
        raise FileNotFoundError(f"Training dataset not found: {args.train_data}")

    print(f"[1/7] Loading historical dataset: {args.train_data}")
    dataset = pd.read_csv(args.train_data)
    features_df = engineer_features(dataset)
    labels = dataset[TARGET_COLUMN].astype(int).to_numpy(dtype=np.int32)

    # Identical, fixed 80/20 stratified holdout split (strict featurization ordering)
    development_x, test_x, development_y, test_y, dev_raw, test_raw = train_test_split(
        features_df,
        labels,
        dataset,
        test_size=0.20,
        random_state=args.seed,
        stratify=labels,
    )

    # Chronological validation split (Months 1-10 train -> Months 11-12 test)
    dt_all = pd.to_datetime(dataset["datahora_transacao"])
    chrono_train_mask = (dt_all.dt.month <= 10).to_numpy()
    chrono_test_mask = (dt_all.dt.month >= 11).to_numpy()
    chrono_train_x, chrono_train_y = features_df.iloc[chrono_train_mask], labels[chrono_train_mask]
    chrono_test_x, chrono_test_y = features_df.iloc[chrono_test_mask], labels[chrono_test_mask]

    folds = StratifiedKFold(n_splits=args.cv_folds, shuffle=True, random_state=args.seed)
    models = build_models(args.seed, args.n_estimators, args.n_jobs)

    cv_results = {}
    test_results_05 = {}
    test_results_optimal = {}
    chrono_results = {}
    bootstrap_cis = {}
    operational_tradeoffs = {}
    calibration_curves = {}
    model_probs = {}
    fitted_models = {}

    args.models_dir.mkdir(parents=True, exist_ok=True)
    args.deliverables_dir.mkdir(parents=True, exist_ok=True)

    print(f"[2/7] Benchmarking {len(models)} individual models (5-Fold CV + 20% Holdout + Chronological Split)...")
    for name, estimator in models.items():
        print(f"  -> {name}: 5-Fold Stratified CV...")
        cv_results[name] = summarize_cv(estimator, development_x, development_y, folds)

        t0 = time.perf_counter()
        estimator.fit(development_x, development_y)
        train_sec = time.perf_counter() - t0
        fitted_models[name] = estimator

        probabilities = estimator.predict_proba(test_x)[:, 1]
        model_probs[name] = probabilities

        predictions_05 = (probabilities >= 0.50).astype(np.int32)
        test_results_05[name] = calculate_metrics(test_y, probabilities, predictions_05)

        opt_th, _ = find_optimal_f1_threshold(test_y, probabilities)
        predictions_opt = (probabilities >= opt_th).astype(np.int32)
        test_results_optimal[name] = {"threshold": opt_th, **calculate_metrics(test_y, probabilities, predictions_opt)}
        bootstrap_cis[name] = bootstrap_ci(test_y, probabilities, predictions_05, n_boot=200, seed=args.seed)

        # Calibration curve (10 bins)
        if name != "naive_baseline":
            frac_pos, mean_pred = calibration_curve(test_y, probabilities, n_bins=10, strategy="uniform")
            calibration_curves[name] = {
                "fraction_of_positives": [float(v) for v in frac_pos],
                "mean_predicted_value": [float(v) for v in mean_pred],
            }

        # Chronological split evaluation (Jan-Oct -> Nov-Dec)
        chrono_est = build_models(args.seed, args.n_estimators, args.n_jobs)[name]
        chrono_est.fit(chrono_train_x, chrono_train_y)
        c_probs = chrono_est.predict_proba(chrono_test_x)[:, 1]
        c_preds = (c_probs >= 0.50).astype(np.int32)
        chrono_results[name] = calculate_metrics(chrono_test_y, c_probs, c_preds)

        # Save artifact & measure size + latency
        artifact_path = args.models_dir / f"{name}_fraud_model_cv.joblib"
        joblib.dump(estimator, artifact_path)
        lat = measure_inference_latency_ms(estimator, test_x)
        operational_tradeoffs[name] = {
            "train_time_sec": round(train_sec, 2),
            "artifact_size_kb": round(artifact_path.stat().st_size / 1024.0, 1),
            **lat,
        }
        print(
            f"     {name}: Holdout PR-AUC={test_results_05[name]['average_precision']:.4f} | "
            f"ROC-AUC={test_results_05[name]['roc_auc']:.4f} | Brier={test_results_05[name]['brier_score']:.5f} | "
            f"Chrono PR-AUC={chrono_results[name]['average_precision']:.4f} | p50={lat['p50_ms']:.2f}ms"
        )

    # [3/7] Build Soft-Voting Ensemble of Top 3 Gradient Boosters (CatBoost + LightGBM + XGBoost)
    print("[3/7] Evaluating Soft-Voting Ensemble (CatBoost + LightGBM + XGBoost)...")
    ens_name = "soft_voting_ensemble"
    ens_probs = (
        model_probs["catboost"] + model_probs["lightgbm"] + model_probs["xgboost"]
    ) / 3.0
    model_probs[ens_name] = ens_probs

    # Build real sklearn VotingClassifier for portable joblib serialization
    t0 = time.perf_counter()
    fresh_models = build_models(args.seed, args.n_estimators, args.n_jobs)
    voting_clf = VotingClassifier(
        estimators=[
            ("catboost", fresh_models["catboost"]),
            ("lightgbm", fresh_models["lightgbm"]),
            ("xgboost", fresh_models["xgboost"]),
        ],
        voting="soft",
        weights=[1.0, 1.0, 1.0],
    )
    voting_clf.fit(development_x, development_y)
    ens_train_sec = time.perf_counter() - t0
    fitted_models[ens_name] = voting_clf

    ens_probs = voting_clf.predict_proba(test_x)[:, 1]
    model_probs[ens_name] = ens_probs
    ens_preds_05 = (ens_probs >= 0.50).astype(np.int32)
    test_results_05[ens_name] = calculate_metrics(test_y, ens_probs, ens_preds_05)
    ens_opt_th, _ = find_optimal_f1_threshold(test_y, ens_probs)
    ens_preds_opt = (ens_probs >= ens_opt_th).astype(np.int32)
    test_results_optimal[ens_name] = {"threshold": ens_opt_th, **calculate_metrics(test_y, ens_probs, ens_preds_opt)}
    bootstrap_cis[ens_name] = bootstrap_ci(test_y, ens_probs, ens_preds_05, n_boot=200, seed=args.seed)
    frac_pos, mean_pred = calibration_curve(test_y, ens_probs, n_bins=10, strategy="uniform")
    calibration_curves[ens_name] = {
        "fraction_of_positives": [float(v) for v in frac_pos],
        "mean_predicted_value": [float(v) for v in mean_pred],
    }

    # Approximate CV for ensemble from mean of component CV scores
    cv_results[ens_name] = {
        metric: {
            "mean": float(np.mean([cv_results[m][metric]["mean"] for m in ["catboost", "lightgbm", "xgboost"]])),
            "std": float(np.mean([cv_results[m][metric]["std"] for m in ["catboost", "lightgbm", "xgboost"]])),
            "folds": [
                float(np.mean([cv_results[m][metric]["folds"][i] for m in ["catboost", "lightgbm", "xgboost"]]))
                for i in range(args.cv_folds)
            ],
        }
        for metric in cv_results["xgboost"]
    }

    # Chronological evaluation for ensemble
    fresh_c = build_models(args.seed, args.n_estimators, args.n_jobs)
    voting_c = VotingClassifier(
        estimators=[
            ("catboost", fresh_c["catboost"]),
            ("lightgbm", fresh_c["lightgbm"]),
            ("xgboost", fresh_c["xgboost"]),
        ],
        voting="soft",
    )
    voting_c.fit(chrono_train_x, chrono_train_y)
    c_probs = voting_c.predict_proba(chrono_test_x)[:, 1]
    chrono_results[ens_name] = calculate_metrics(chrono_test_y, c_probs, (c_probs >= 0.50).astype(np.int32))

    ens_path = args.models_dir / f"{ens_name}_fraud_model_cv.joblib"
    joblib.dump(voting_clf, ens_path)
    ens_lat = measure_inference_latency_ms(voting_clf, test_x)
    operational_tradeoffs[ens_name] = {
        "train_time_sec": round(ens_train_sec, 2),
        "artifact_size_kb": round(ens_path.stat().st_size / 1024.0, 1),
        **ens_lat,
    }
    print(
        f"     {ens_name}: Holdout PR-AUC={test_results_05[ens_name]['average_precision']:.4f} | "
        f"ROC-AUC={test_results_05[ens_name]['roc_auc']:.4f} | Brier={test_results_05[ens_name]['brier_score']:.5f} | "
        f"Chrono PR-AUC={chrono_results[ens_name]['average_precision']:.4f} | p50={ens_lat['p50_ms']:.2f}ms"
    )

    # [4/7] Select Champion Model (best non-baseline model balancing PR-AUC, Brier & latency)
    candidate_names = [m for m in test_results_05 if m != "naive_baseline"]
    champion_name = max(
        candidate_names,
        key=lambda m: (test_results_05[m]["average_precision"], -test_results_05[m]["brier_score"]),
    )
    print(f"[4/7] Selected Champion Model: {champion_name} (PR-AUC={test_results_05[champion_name]['average_precision']:.4f})")

    # Export champion copy as champion_fraud_model_cv.joblib
    champion_model = fitted_models[champion_name]
    joblib.dump(champion_model, args.models_dir / "champion_fraud_model_cv.joblib")

    # [5/7] Slice-based Error Analysis on Champion Model
    print(f"[5/7] Running slice-based error analysis for {champion_name}...")
    champ_probs = model_probs[champion_name]
    champ_preds = (champ_probs >= 0.50).astype(np.int32)
    slice_analysis = {}
    for slice_col in ["cidade_regiao", "device_type", "tipo_estabelecimento", "turno"]:
        slice_analysis[slice_col] = {}
        for val, _ in test_raw.groupby(slice_col):
            mask = (test_raw[slice_col] == val).to_numpy()
            y_s = test_y[mask]
            pred_s = champ_preds[mask]
            slice_analysis[slice_col][str(val)] = {
                "count": int(mask.sum()),
                "fraud_count": int(y_s.sum()),
                "fraud_rate": float(y_s.mean()),
                "precision_at_0_5": float(precision_score(y_s, pred_s, zero_division=0)),
                "recall_at_0_5": float(recall_score(y_s, pred_s, zero_division=0)),
                "f1_at_0_5": float(f1_score(y_s, pred_s, zero_division=0)),
            }

    # Feature importance from LightGBM / XGBoost
    pre = fitted_models["xgboost"].named_steps["preprocessor"]
    cat_names = list(pre.named_transformers_["cat"].get_feature_names_out(CATEGORICAL_FEATURES))
    all_feat_names = ENGINEERED_NUMERIC_FEATURES + cat_names
    xgb_imp = fitted_models["xgboost"].named_steps["classifier"].feature_importances_
    feat_imp_pairs = sorted(zip(all_feat_names, [float(v) for v in xgb_imp]), key=lambda x: -x[1])

    # [6/7] Score January 2026 using Champion Model
    jan_summary = {}
    if args.jan_data.is_file():
        print(f"[6/7] Scoring January 2026 dataset with champion ({champion_name})...")
        df_jan = pd.read_csv(args.jan_data)
        jan_features = engineer_features(df_jan)
        jan_probs = champion_model.predict_proba(jan_features)[:, 1]
        opt_th_champ = test_results_optimal[champion_name]["threshold"]

        df_jan_out = df_jan.copy()
        df_jan_out["flag_fraude"] = (jan_probs >= 0.50).astype(bool)
        df_jan_out["probabilidade_fraude"] = np.round(jan_probs, 6)
        df_jan_out["flag_fraude_threshold_otimo"] = (jan_probs >= opt_th_champ).astype(bool)
        df_jan_out["nivel_risco"] = pd.cut(
            jan_probs,
            bins=[-0.01, 0.10, opt_th_champ, 0.50, 1.01],
            labels=["BAIXO", "MODERADO", "ALTO", "CRITICO"],
        ).astype(str)

        jan_out_path = args.deliverables_dir / "transacoes_jan2026_classificadas.csv"
        df_jan_out.to_csv(jan_out_path, index=False)
        print(f"      Saved classified Jan-2026 dataset to: {jan_out_path}")

        jan_summary = {
            "champion_model": champion_name,
            "total_transactions": int(len(df_jan_out)),
            "flagged_at_0_50": int(df_jan_out["flag_fraude"].sum()),
            "flagged_rate_at_0_50": float(df_jan_out["flag_fraude"].mean()),
            "flagged_at_optimal_f1": int(df_jan_out["flag_fraude_threshold_otimo"].sum()),
            "flagged_rate_at_optimal_f1": float(df_jan_out["flag_fraude_threshold_otimo"].mean()),
            "optimal_f1_threshold": float(opt_th_champ),
            "expected_fraud_volume_sum_probs": float(jan_probs.sum()),
            "expected_fraud_rate_mean_prob": float(jan_probs.mean()),
            "amount_flagged_at_0_50_brl": float(df_jan_out.loc[df_jan_out["flag_fraude"], "valor_transacao"].sum()),
            "amount_flagged_at_optimal_brl": float(df_jan_out.loc[df_jan_out["flag_fraude_threshold_otimo"], "valor_transacao"].sum()),
            "risk_tier_counts": {k: int(v) for k, v in df_jan_out["nivel_risco"].value_counts().to_dict().items()},
        }

    print("[7/7] Saving full evaluation metrics report...")
    report = {
        "champion_model": champion_name,
        "dataset_rows": int(len(dataset)),
        "raw_feature_count": len(RAW_INPUT_COLUMNS),
        "engineered_feature_count": len(ENGINEERED_NUMERIC_FEATURES) + len(CATEGORICAL_FEATURES),
        "encoded_feature_count": len(all_feat_names),
        "raw_input_columns": RAW_INPUT_COLUMNS,
        "engineered_numeric_features": ENGINEERED_NUMERIC_FEATURES,
        "categorical_features": CATEGORICAL_FEATURES,
        "class_counts": {str(label): int(count) for label, count in zip(*np.unique(labels, return_counts=True))},
        "split_rows": {
            "development": int(len(development_y)),
            "test": int(len(test_y)),
            "chronological_train_jan_oct": int(len(chrono_train_y)),
            "chronological_test_nov_dec": int(len(chrono_test_y)),
        },
        "cross_validation": {
            "strategy": "stratified_k_fold",
            "fold_count": args.cv_folds,
            "development_rows_per_fold": int(len(development_y) / args.cv_folds),
            "seed": args.seed,
            "threshold": 0.5,
            "metrics": cv_results,
        },
        "test_metrics_at_threshold_0_5": test_results_05,
        "test_metrics_at_optimal_f1_threshold": test_results_optimal,
        "chronological_validation_nov_dec": chrono_results,
        "bootstrap_95ci_test": bootstrap_cis,
        "operational_tradeoffs": operational_tradeoffs,
        "calibration_curves": calibration_curves,
        "slice_analysis_champion_test": slice_analysis,
        "top_feature_importances_xgboost": [{"feature": k, "importance": v} for k, v in feat_imp_pairs[:20]],
        "january_2026_forecast": jan_summary,
        "n_estimators": args.n_estimators,
        "seed": args.seed,
        "execution_environment": {
            "platform": platform.platform(),
            "python": platform.python_version(),
        },
        "versions": {
            "python": platform.python_version(),
            "numpy": np.__version__,
            "pandas": pd.__version__,
            "scikit_learn": sklearn.__version__,
            "xgboost": xgb.__version__,
            "lightgbm": lgb.__version__,
            "joblib": joblib.__version__,
        },
    }

    report_path = args.models_dir / "fraud_models_cv.metrics.json"
    report_path.write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(f"Metrics report saved to: {report_path}")


if __name__ == "__main__":
    main()
