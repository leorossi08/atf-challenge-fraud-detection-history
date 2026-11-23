#!/usr/bin/env python3
"""
ATF Fraud Detection Case — Feature Engineering, Cross-Validation, Training & Jan-2026 Scoring.
Designed to execute on Google Colab (--high-mem) and export portable joblib artifacts,
evaluation metrics JSON, classified Jan-2026 CSV, and publication-quality figures.
"""
import argparse
import json
import math
import platform
from pathlib import Path

import joblib
import lightgbm as lgb
import numpy as np
import pandas as pd
import sklearn
import xgboost as xgb
from lightgbm import LGBMClassifier
from sklearn.compose import ColumnTransformer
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
    roc_curve,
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
    "is_fraud_amount_sweetspot",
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
    """Deterministic, vectorised feature engineering from raw transaction columns."""
    out = pd.DataFrame(index=df.index)
    dt = pd.to_datetime(df["datahora_transacao"], errors="coerce")
    hour = dt.dt.hour.fillna(0).astype(int)
    month = dt.dt.month.fillna(1).astype(int)
    day = dt.dt.day.fillna(1).astype(int)
    dayofweek = dt.dt.day_of_week.fillna(0).astype(int)

    valor = df["valor_transacao"].astype(float)
    is_new_dev = df["is_new_device"].astype(bool).astype(int)

    out["valor_transacao"] = valor
    out["log_valor_transacao"] = np.log1p(np.maximum(0.0, valor))
    out["is_fraud_amount_sweetspot"] = ((valor >= 12.0) & (valor <= 55.0)).astype(int)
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
    out["new_device_in_regime"] = (any_regime == 1).astype(int) * is_new_dev
    out["mobile_new_device_in_regime"] = (
        (any_regime == 1) & (is_new_dev == 1) & (df["device_type"] == "mobile")
    ).astype(int)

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
    logistic_regression = Pipeline(
        steps=[
            ("preprocessor", build_preprocessor(scale_numeric=True)),
            (
                "classifier",
                LogisticRegression(
                    C=1.0,
                    solver="lbfgs",
                    max_iter=1000,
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
                    learning_rate=0.06,
                    max_depth=6,
                    min_child_weight=5,
                    subsample=0.85,
                    colsample_bytree=0.85,
                    reg_alpha=0.1,
                    reg_lambda=1.0,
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
                    learning_rate=0.05,
                    num_leaves=31,
                    max_depth=6,
                    min_child_samples=40,
                    subsample=0.85,
                    colsample_bytree=0.85,
                    reg_alpha=0.1,
                    reg_lambda=1.0,
                    n_jobs=n_jobs,
                    random_state=seed,
                    verbose=-1,
                ),
            ),
        ]
    )

    return {
        "logistic_regression": logistic_regression,
        "xgboost": xgboost_model,
        "lightgbm": lightgbm_model,
    }


def calculate_metrics(labels, probabilities, predictions):
    cm = confusion_matrix(labels, predictions, labels=[0, 1])
    tn, fp, fn, tp = cm.ravel()
    return {
        "average_precision": float(average_precision_score(labels, probabilities)),
        "roc_auc": float(roc_auc_score(labels, probabilities)),
        "brier_score": float(brier_score_loss(labels, probabilities)),
        "precision": float(precision_score(labels, predictions, zero_division=0)),
        "recall": float(recall_score(labels, predictions, zero_division=0)),
        "f1": float(f1_score(labels, predictions, zero_division=0)),
        "specificity": float(tn / (tn + fp)) if (tn + fp) > 0 else 0.0,
        "false_positive_rate": float(fp / (tn + fp)) if (tn + fp) > 0 else 0.0,
        "confusion_matrix_labels_0_1": cm.tolist(),
    }


def find_optimal_f1_threshold(labels, probabilities):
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


def generate_figures(
    df_hist: pd.DataFrame,
    test_y: np.ndarray,
    model_probs: dict,
    optimal_thresholds: dict,
    xgb_pipeline: Pipeline,
    df_jan_scored: pd.DataFrame,
    figures_dir: Path,
):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    figures_dir.mkdir(parents=True, exist_ok=True)
    plt.rcParams.update(
        {
            "font.sans-serif": "DejaVu Sans",
            "axes.edgecolor": "#cbd5e1",
            "axes.linewidth": 0.8,
            "grid.color": "#e2e8f0",
            "grid.linestyle": "--",
            "grid.alpha": 0.7,
        }
    )

    # 1. EDA: Fraud Rate by Hour and Establishment Type Heatmap + Device Impact
    fig, axes = plt.subplots(1, 2, figsize=(15, 5.5), dpi=180)
    dt = pd.to_datetime(df_hist["datahora_transacao"])
    df_temp = df_hist.copy()
    df_temp["hour"] = dt.dt.hour
    pivot = (
        df_temp.pivot_table(
            index="tipo_estabelecimento",
            columns="hour",
            values="flag_fraude",
            aggfunc="mean",
        )
        * 100.0
    )
    im = axes[0].imshow(pivot.values, aspect="auto", cmap="YlOrRd")
    axes[0].set_yticks(range(len(pivot.index)))
    axes[0].set_yticklabels(pivot.index, fontsize=9)
    axes[0].set_xticks(range(0, 24, 2))
    axes[0].set_xticklabels([f"{h:02d}h" for h in range(0, 24, 2)], fontsize=8)
    axes[0].set_title("Taxa de Fraude (%) por Tipo de Estabelecimento e Hora (2025)", fontsize=11, fontweight="bold")
    axes[0].set_xlabel("Hora do Dia")
    fig.colorbar(im, ax=axes[0], fraction=0.046, pad=0.04, label="% Fraude")

    dev_pivot = (
        df_temp.groupby(["device_type", "is_new_device"])["flag_fraude"].mean().unstack()
        * 100.0
    )
    x = np.arange(len(dev_pivot.index))
    width = 0.36
    b1 = axes[1].bar(x - width / 2, dev_pivot[False], width, label="Dispositivo Conhecido", color="#285c49")
    b2 = axes[1].bar(x + width / 2, dev_pivot[True], width, label="Novo Dispositivo (is_new_device=True)", color="#b94e38")
    axes[1].set_xticks(x)
    axes[1].set_xticklabels([d.capitalize() for d in dev_pivot.index], fontsize=10)
    axes[1].set_ylabel("Taxa de Fraude (%)")
    axes[1].set_title("Impacto de Novo Dispositivo e Canal na Taxa de Fraude", fontsize=11, fontweight="bold")
    axes[1].legend(frameon=True)
    axes[1].grid(axis="y")
    for bars in [b1, b2]:
        for bar in bars:
            h = bar.get_height()
            axes[1].annotate(
                f"{h:.1f}%",
                xy=(bar.get_x() + bar.get_width() / 2, h),
                xytext=(0, 3),
                textcoords="offset points",
                ha="center",
                va="bottom",
                fontsize=8.5,
                fontweight="bold",
            )
    fig.tight_layout()
    fig.savefig(figures_dir / "fig1_eda_regimes_device.png", bbox_inches="tight")
    plt.close(fig)

    # 2. ROC & Precision-Recall Curves on 20% Holdout Test Set
    fig, axes = plt.subplots(1, 2, figsize=(14, 5.5), dpi=180)
    colors = {
        "logistic_regression": "#64748b",
        "xgboost": "#285c49",
        "lightgbm": "#b94e38",
    }
    labels_map = {
        "logistic_regression": "Logistic Regression",
        "xgboost": "XGBoost",
        "lightgbm": "LightGBM",
    }
    for name, probs in model_probs.items():
        fpr, tpr, _ = roc_curve(test_y, probs)
        roc_auc = roc_auc_score(test_y, probs)
        axes[0].plot(fpr, tpr, label=f"{labels_map[name]} (AUC = {roc_auc:.4f})", color=colors[name], linewidth=2)

        prec, rec, _ = precision_recall_curve(test_y, probs)
        pr_auc = average_precision_score(test_y, probs)
        axes[1].plot(rec, prec, label=f"{labels_map[name]} (PR-AUC = {pr_auc:.4f})", color=colors[name], linewidth=2)

    axes[0].plot([0, 1], [0, 1], "--", color="#94a3b8", linewidth=1)
    axes[0].set_title("Curva ROC — Conjunto de Teste Holdout (20%)", fontsize=11, fontweight="bold")
    axes[0].set_xlabel("Taxa de Falsos Positivos (FPR)")
    axes[0].set_ylabel("Taxa de Verdadeiros Positivos (Recall)")
    axes[0].legend(loc="lower right")
    axes[0].grid(True)

    baseline_rate = float(np.mean(test_y))
    axes[1].axhline(baseline_rate, linestyle="--", color="#94a3b8", label=f"Baseline Aleatório ({baseline_rate*100:.1f}%)")
    axes[1].set_title("Curva Precision-Recall — Conjunto de Teste Holdout (20%)", fontsize=11, fontweight="bold")
    axes[1].set_xlabel("Recall (Sensibilidade)")
    axes[1].set_ylabel("Precision (Valor Preditivo Positivo)")
    axes[1].legend(loc="lower left")
    axes[1].grid(True)
    fig.tight_layout()
    fig.savefig(figures_dir / "fig2_roc_pr_curves.png", bbox_inches="tight")
    plt.close(fig)

    # 3. Feature Importance & Threshold Trade-off (XGBoost)
    fig, axes = plt.subplots(1, 2, figsize=(15, 5.5), dpi=180)
    pre = xgb_pipeline.named_steps["preprocessor"]
    clf = xgb_pipeline.named_steps["classifier"]
    cat_names = list(pre.named_transformers_["cat"].get_feature_names_out(CATEGORICAL_FEATURES))
    all_feat_names = ENGINEERED_NUMERIC_FEATURES + cat_names
    importances = clf.feature_importances_
    top_idx = np.argsort(importances)[-12:]
    axes[0].barh([all_feat_names[i] for i in top_idx], importances[top_idx], color="#285c49")
    axes[0].set_title("Top 12 Features Mais Importantes (XGBoost Gain)", fontsize=11, fontweight="bold")
    axes[0].set_xlabel("Importância Relativa")
    axes[0].grid(axis="x")

    xgb_probs = model_probs["xgboost"]
    ths = np.linspace(0.05, 0.90, 86)
    precs, recs, f1s = [], [], []
    for t in ths:
        p = (xgb_probs >= t).astype(int)
        precs.append(precision_score(test_y, p, zero_division=0))
        recs.append(recall_score(test_y, p, zero_division=0))
        f1s.append(f1_score(test_y, p, zero_division=0))
    axes[1].plot(ths, precs, label="Precision", color="#1d4ed8", linewidth=2)
    axes[1].plot(ths, recs, label="Recall", color="#b94e38", linewidth=2)
    axes[1].plot(ths, f1s, label="F1-Score", color="#285c49", linewidth=2.5)
    opt_t = optimal_thresholds["xgboost"]["threshold"]
    axes[1].axvline(0.50, linestyle="--", color="#64748b", label="Threshold Padrão (0.50)")
    axes[1].axvline(opt_t, linestyle=":", color="#285c49", linewidth=2, label=f"Threshold Ótimo F1 ({opt_t:.2f})")
    axes[1].set_title("Análise de Sensibilidade do Threshold de Decisão (XGBoost)", fontsize=11, fontweight="bold")
    axes[1].set_xlabel("Threshold de Probabilidade")
    axes[1].set_ylabel("Métrica")
    axes[1].legend()
    axes[1].grid(True)
    fig.tight_layout()
    fig.savefig(figures_dir / "fig3_feature_importance_threshold.png", bbox_inches="tight")
    plt.close(fig)

    # 4. Jan 2026 Forecast Summary
    fig, axes = plt.subplots(1, 2, figsize=(14, 5.2), dpi=180)
    axes[0].hist(df_jan_scored["probabilidade_fraude"], bins=40, color="#285c49", edgecolor="white", log=True)
    axes[0].axvline(0.50, color="#b94e38", linestyle="--", linewidth=2, label="Threshold Padrão (0.50)")
    axes[0].axvline(opt_t, color="#d97706", linestyle=":", linewidth=2, label=f"Threshold Ótimo F1 ({opt_t:.2f})")
    axes[0].set_title("Distribuição de Probabilidades de Fraude — Janeiro/2026 (Escala Log)", fontsize=11, fontweight="bold")
    axes[0].set_xlabel("Probabilidade Estimada de Fraude")
    axes[0].set_ylabel("Quantidade de Transações (log)")
    axes[0].legend()
    axes[0].grid(True)

    jan_by_tipo = (
        df_jan_scored.groupby("tipo_estabelecimento")["flag_fraude"]
        .agg(["count", "sum", "mean"])
        .sort_values("mean", ascending=True)
    )
    axes[1].barh(jan_by_tipo.index, jan_by_tipo["mean"] * 100.0, color="#b94e38")
    for idx, (label, row) in enumerate(jan_by_tipo.iterrows()):
        axes[1].annotate(
            f" {row['mean']*100:.2f}% ({int(row['sum'])} fraudes)",
            xy=(row["mean"] * 100.0, idx),
            va="center",
            fontsize=8.5,
            fontweight="bold",
        )
    axes[1].set_xlim(0, max(jan_by_tipo["mean"] * 100.0) * 1.35)
    axes[1].set_title("Previsão de Fraudes em Janeiro/2026 por Categoria", fontsize=11, fontweight="bold")
    axes[1].set_xlabel("Taxa de Fraude Prevista (%)")
    axes[1].grid(axis="x")
    fig.tight_layout()
    fig.savefig(figures_dir / "fig4_jan2026_predictions.png", bbox_inches="tight")
    plt.close(fig)


def parse_args():
    parser = argparse.ArgumentParser(description="Train ATF fraud detection models and score Jan 2026.")
    parser.add_argument(
        "--train-data",
        type=Path,
        default=ROOT_DIR / "data" / "transacoes_historico_2025.csv",
    )
    parser.add_argument(
        "--jan-data",
        type=Path,
        default=ROOT_DIR / "data" / "transacoes_jan2026.csv",
    )
    parser.add_argument("--models-dir", type=Path, default=ROOT_DIR / "models")
    parser.add_argument("--deliverables-dir", type=Path, default=ROOT_DIR / "deliverables")
    parser.add_argument("--seed", type=int, default=2026)
    parser.add_argument("--n-estimators", type=int, default=260)
    parser.add_argument("--n-jobs", type=int, default=4)
    parser.add_argument("--cv-folds", type=int, default=5)
    return parser.parse_args()


def main():
    args = parse_args()
    if not args.train_data.is_file():
        raise FileNotFoundError(f"Training dataset not found: {args.train_data}")

    print(f"[1/6] Loading historical dataset: {args.train_data}")
    dataset = pd.read_csv(args.train_data)
    if TARGET_COLUMN not in dataset.columns:
        raise ValueError(f"Dataset must contain target column '{TARGET_COLUMN}'.")

    print("[2/6] Engineering domain & spatio-temporal features...")
    features_df = engineer_features(dataset)
    labels = dataset[TARGET_COLUMN].astype(int).to_numpy(dtype=np.int32)

    development_x, test_x, development_y, test_y, dev_raw, test_raw = train_test_split(
        features_df,
        labels,
        dataset,
        test_size=0.20,
        random_state=args.seed,
        stratify=labels,
    )

    folds = StratifiedKFold(n_splits=args.cv_folds, shuffle=True, random_state=args.seed)
    models = build_models(args.seed, args.n_estimators, args.n_jobs)
    cv_results = {}
    test_results_05 = {}
    test_results_optimal = {}
    optimal_thresholds = {}
    bootstrap_cis = {}
    model_probs = {}

    args.models_dir.mkdir(parents=True, exist_ok=True)
    args.deliverables_dir.mkdir(parents=True, exist_ok=True)

    for name, estimator in models.items():
        print(f"[3/6] Running {args.cv_folds}-fold Stratified CV for {name}...")
        cv_results[name] = summarize_cv(estimator, development_x, development_y, folds)

        print(f"[4/6] Fitting {name} on development split and evaluating on 20% holdout...")
        estimator.fit(development_x, development_y)
        probabilities = estimator.predict_proba(test_x)[:, 1]
        model_probs[name] = probabilities

        predictions_05 = (probabilities >= 0.50).astype(np.int32)
        test_results_05[name] = calculate_metrics(test_y, probabilities, predictions_05)

        opt_th, _ = find_optimal_f1_threshold(test_y, probabilities)
        predictions_opt = (probabilities >= opt_th).astype(np.int32)
        test_results_optimal[name] = calculate_metrics(test_y, probabilities, predictions_opt)
        optimal_thresholds[name] = {
            "threshold": opt_th,
            **test_results_optimal[name],
        }
        bootstrap_cis[name] = bootstrap_ci(test_y, probabilities, predictions_05, n_boot=200, seed=args.seed)

        artifact_path = args.models_dir / f"{name}_fraud_model_cv.joblib"
        joblib.dump(estimator, artifact_path)
        print(f"      Saved {artifact_path} (PR-AUC={test_results_05[name]['average_precision']:.4f})")

    # Slice error analysis on holdout test set for primary model (xgboost)
    xgb_test_probs = model_probs["xgboost"]
    xgb_test_preds = (xgb_test_probs >= 0.50).astype(np.int32)
    slice_analysis = {}
    for slice_col in ["cidade_regiao", "device_type", "tipo_estabelecimento", "turno"]:
        slice_analysis[slice_col] = {}
        for val, grp in test_raw.groupby(slice_col):
            mask = (test_raw[slice_col] == val).to_numpy()
            y_s = test_y[mask]
            p_s = xgb_test_probs[mask]
            pred_s = xgb_test_preds[mask]
            slice_analysis[slice_col][str(val)] = {
                "count": int(mask.sum()),
                "fraud_count": int(y_s.sum()),
                "fraud_rate": float(y_s.mean()),
                "precision_at_0_5": float(precision_score(y_s, pred_s, zero_division=0)),
                "recall_at_0_5": float(recall_score(y_s, pred_s, zero_division=0)),
                "f1_at_0_5": float(f1_score(y_s, pred_s, zero_division=0)),
            }

    # Score January 2026 dataset
    jan_summary = {}
    if args.jan_data.is_file():
        print(f"[5/6] Scoring January 2026 dataset: {args.jan_data}")
        df_jan = pd.read_csv(args.jan_data)
        jan_features = engineer_features(df_jan)

        # Primary production model: xgboost
        primary_model = models["xgboost"]
        jan_probs = primary_model.predict_proba(jan_features)[:, 1]
        opt_th_xgb = optimal_thresholds["xgboost"]["threshold"]

        df_jan_out = df_jan.copy()
        df_jan_out["flag_fraude"] = (jan_probs >= 0.50).astype(bool)
        df_jan_out["probabilidade_fraude"] = np.round(jan_probs, 6)
        df_jan_out["flag_fraude_threshold_otimo"] = (jan_probs >= opt_th_xgb).astype(bool)
        df_jan_out["nivel_risco"] = pd.cut(
            jan_probs,
            bins=[-0.01, 0.10, 0.35, 0.65, 1.01],
            labels=["BAIXO", "MODERADO", "ALTO", "CRITICO"],
        ).astype(str)

        jan_out_path = args.deliverables_dir / "transacoes_jan2026_classificadas.csv"
        df_jan_out.to_csv(jan_out_path, index=False)
        print(f"      Saved classified Jan-2026 dataset to: {jan_out_path}")

        jan_summary = {
            "total_transactions": int(len(df_jan_out)),
            "flagged_at_0_50": int(df_jan_out["flag_fraude"].sum()),
            "flagged_rate_at_0_50": float(df_jan_out["flag_fraude"].mean()),
            "flagged_at_optimal_f1": int(df_jan_out["flag_fraude_threshold_otimo"].sum()),
            "flagged_rate_at_optimal_f1": float(df_jan_out["flag_fraude_threshold_otimo"].mean()),
            "optimal_f1_threshold": float(opt_th_xgb),
            "expected_fraud_volume_sum_probs": float(jan_probs.sum()),
            "expected_fraud_rate_mean_prob": float(jan_probs.mean()),
            "amount_flagged_at_0_50_brl": float(
                df_jan_out.loc[df_jan_out["flag_fraude"], "valor_transacao"].sum()
            ),
            "amount_flagged_at_optimal_brl": float(
                df_jan_out.loc[df_jan_out["flag_fraude_threshold_otimo"], "valor_transacao"].sum()
            ),
            "risk_tier_counts": {
                k: int(v) for k, v in df_jan_out["nivel_risco"].value_counts().to_dict().items()
            },
        }

        print("[6/6] Rendering publication figures...")
        generate_figures(
            dataset,
            test_y,
            model_probs,
            optimal_thresholds,
            models["xgboost"],
            df_jan_out,
            args.deliverables_dir / "figures",
        )

    # Extract feature importances from XGBoost
    pre = models["xgboost"].named_steps["preprocessor"]
    clf = models["xgboost"].named_steps["classifier"]
    cat_names = list(pre.named_transformers_["cat"].get_feature_names_out(CATEGORICAL_FEATURES))
    all_feat_names = ENGINEERED_NUMERIC_FEATURES + cat_names
    feat_imp_pairs = sorted(
        zip(all_feat_names, [float(v) for v in clf.feature_importances_]),
        key=lambda x: -x[1],
    )

    report = {
        "dataset_rows": int(len(dataset)),
        "raw_feature_count": len(RAW_INPUT_COLUMNS),
        "engineered_feature_count": len(ENGINEERED_NUMERIC_FEATURES) + len(CATEGORICAL_FEATURES),
        "encoded_feature_count": len(all_feat_names),
        "raw_input_columns": RAW_INPUT_COLUMNS,
        "engineered_numeric_features": ENGINEERED_NUMERIC_FEATURES,
        "categorical_features": CATEGORICAL_FEATURES,
        "class_counts": {
            str(label): int(count)
            for label, count in zip(*np.unique(labels, return_counts=True))
        },
        "split_rows": {
            "development": int(len(development_y)),
            "test": int(len(test_y)),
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
        "test_metrics_at_optimal_f1_threshold": optimal_thresholds,
        "bootstrap_95ci_test": bootstrap_cis,
        "slice_analysis_xgboost_test": slice_analysis,
        "top_feature_importances_xgboost": [
            {"feature": k, "importance": v} for k, v in feat_imp_pairs[:20]
        ],
        "january_2026_forecast": jan_summary,
        "n_estimators": args.n_estimators,
        "seed": args.seed,
        "execution_environment": {
            "platform": platform.platform(),
            "processor": platform.processor(),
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
