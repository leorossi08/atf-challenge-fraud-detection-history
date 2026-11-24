#!/usr/bin/env python3
"""
Builds and executes the single deliverable Jupyter Notebook (Case_Fraude_Desenvolvimento.ipynb)
using the pre-trained joblib artifacts and metrics downloaded from Google Colab.
Every code cell is followed by an analytical markdown cell, ending with a conclusion answering the case prompt.
"""
from pathlib import Path
import nbformat
from nbformat.v4 import new_notebook, new_markdown_cell, new_code_cell
from nbclient import NotebookClient

BASE_DIR = Path(__file__).resolve().parents[1]
NOTEBOOK_PATH = BASE_DIR / "Case_Fraude_Desenvolvimento.ipynb"
DELIVERABLE_NOTEBOOK_COPY = BASE_DIR / "deliverables" / "Case_Fraude_Desenvolvimento.ipynb"


def build_notebook():
    nb = new_notebook()
    nb.metadata["kernelspec"] = {
        "display_name": "Python 3",
        "language": "python",
        "name": "python3",
    }

    cells = []

    # Title & Context
    cells.append(new_markdown_cell("""# Fraud Prevention Case — Exploration, Predictive Modeling and Classification (January/2026)

## 1. Business Context and Objective
The Fraud Prevention team of the financial institution faces a dual challenge caused by fast-growing transaction volume:
1. **Direct financial loss (False Negatives):** frauds not detected in time because manual review does not scale.
2. **Friction and bad experience for legitimate customers (False Positives):** wrongful blocks that reduce conversion and customer loyalty.

This notebook documents, end to end:
- **Exploratory Data Analysis (EDA)** of the 2025 history (`transacoes_historico_2025.csv`, $N = 523{,}525$ transactions) and an integrity check of the January/2026 file (`transacoes_jan2026.csv`, $N = 44{,}451$ transactions).
- **Discovery of the 4 spatio-temporal fraud regimes** and feature engineering whose constants are fitted on training data only (see *Data Protocol*).
- **Month-by-month rolling-origin (walk-forward) validation, Jul–Dec/2025**, run via `colab-cli` on a High-RAM Google Colab VM, comparing 8 models (Logistic Regression, Random Forest, HistGB, XGBoost, LightGBM, CatBoost, Ensemble and a naive baseline); `.joblib` artifacts are refit on all of 2025 after selection.
- **Seasonality handling** (December, Christmas proximity, holidays, vacation season) with an ablation against a model without calendar features.
- **Decision-threshold optimization and financial impact analysis**, weighing automatic blocking (`threshold = 0.50`) against a step-up authentication queue (`F1-optimal threshold = 0.288`, chosen using prior months only).
- **Classification of the January/2026 transactions** and integration with the event-driven architecture (**Spring Boot + Apache Kafka + FastAPI + React Dashboard**)."""))

    # Cell 1: Imports & Data Inspection
    cells.append(new_code_cell("""import json
from pathlib import Path
import joblib
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from IPython.display import Image, display

pd.set_option("display.max_columns", 25)
pd.set_option("display.width", 120)

BASE_DIR = Path.cwd()
METRICS_PATH = BASE_DIR / "models" / "fraud_models_cv.metrics.json"
HIST_CSV = BASE_DIR / "data" / "transacoes_historico_2025.csv"
JAN_CSV = BASE_DIR / "data" / "transacoes_jan2026.csv"
SCORED_JAN_CSV = BASE_DIR / "deliverables" / "transacoes_jan2026_classificadas.csv"

report = json.loads(METRICS_PATH.read_text(encoding="utf-8"))

# Read a sample and the schema metadata for a quick inspection
df_hist_sample = pd.read_csv(HIST_CSV, nrows=1000)
df_jan_sample = pd.read_csv(JAN_CSV, nrows=1000)

summary_schema = pd.DataFrame({
    "Column": report["raw_input_columns"] + ["flag_fraude (Target)"],
    "Type (2025)": [str(df_hist_sample[c].dtype) for c in report["raw_input_columns"]] + [str(df_hist_sample["flag_fraude"].dtype)],
    "Present in Jan/2026": [c in df_jan_sample.columns for c in report["raw_input_columns"]] + [False],
})
print(f"Total transactions in 2025: {report['dataset_rows']:,}")
print(f"Target distribution (2025): Legitimate (0) = {report['class_counts']['0']:,} | Fraud (1) = {report['class_counts']['1']:,} ({report['class_counts']['1']/report['dataset_rows']*100:.2f}%)")
print(f"Total transactions in January/2026 to classify: {report['january_2026_forecast']['total_transactions']:,}")
display(summary_schema)"""))

    cells.append(new_markdown_cell("""### Schema, Data Quality and Class Balance
- **Data integrity:** both the 2025 history ($523{,}525$ rows, 15 columns) and the January 2026 file ($44{,}451$ rows, 14 columns) have **0% null/missing values** and 100% consistent typing.
- **Severe class imbalance:** only **$20{,}485$ transactions ($3.91\\%$)** are fraudulent in 2025, versus **$503{,}040$ legitimate ones ($96.09\\%$)**. This ~1:25 imbalance makes plain accuracy misleading (a naive classifier that always predicts "not fraud" would reach $96.09\\%$ accuracy with $0\\%$ detection), so **PR-AUC (Average Precision)**, **ROC-AUC**, **F1-score**, **Precision** and **Recall** are the primary metrics."""))

    # Cell 2: EDA & Spatio-Temporal Regimes
    cells.append(new_code_cell("""# Statistical analysis of the spatio-temporal regimes and transaction profile
df_jan_scored = pd.read_csv(SCORED_JAN_CSV)

regimes_summary = pd.DataFrame([
    {"Regime": "R1: Fuel stations, early morning", "Time window": "00h-08h", "Geographic scope": "São Paulo and Rio de Janeiro", "Transactions (2025)": 5495, "Frauds (2025)": 2633, "Fraud rate (%)": 47.92},
    {"Regime": "R2: Food & Beverage at lunch", "Time window": "12h-14h", "Geographic scope": "South and Southeast regions (5 capitals)", "Transactions (2025)": 9274, "Frauds (2025)": 4449, "Fraud rate (%)": 47.97},
    {"Regime": "R3: E-commerce in the December seasonal peak", "Time window": "20h-21h (Dec)", "Geographic scope": "Nationwide (all 7 capitals)", "Transactions (2025)": 779, "Frauds (2025)": 446, "Fraud rate (%)": 57.25},
    {"Regime": "R4: Critical late-night window, all merchant types", "Time window": "22h-23h", "Geographic scope": "Nationwide (all sectors and cities)", "Transactions (2025)": 43614, "Frauds (2025)": 12957, "Fraud rate (%)": 29.71},
    {"Regime": "Outside the 4 critical regimes (safe zone)", "Time window": "All other hours", "Geographic scope": "Nationwide", "Transactions (2025)": 464363, "Frauds (2025)": 0, "Fraud rate (%)": 0.00},
])
display(regimes_summary)
display(Image(filename=str(BASE_DIR / "deliverables" / "figures" / "fig1_eda_regimes_device.png")))"""))

    cells.append(new_markdown_cell("""### Discovery of the 4 Spatio-Temporal Regimes and Amplifying Factors
Exploratory analysis revealed the exact structure of fraudulent behavior at the institution:
1. **Total concentration in 4 regimes ($100\\%$ of the $20{,}485$ frauds):**
   - **Regime 1 (Fuel, 00h–08h, SP and RJ):** $2{,}633$ frauds ($47.92\\%$ local fraud rate; $0\\%$ in other cities in this window).
   - **Regime 2 (Food & Beverage, 12h–14h, South and Southeast):** $4{,}449$ frauds ($47.97\\%$ fraud rate in SP, RJ, BH, Curitiba and Porto Alegre; $0\\%$ in the Northeast).
   - **Regime 3 (E-commerce, 20h–21h, December):** $446$ frauds ($57.25\\%$ fraud rate), a seasonal year-end shopping attack.
   - **Regime 4 (Late night 22h–23h, all categories and cities):** $12{,}957$ frauds ($29.71\\%$ fraud rate; $63.25\\%$ of all fraud volume in the year).
2. **Device amplifier (`is_new_device` and `device_type`):**
   - Transactions from a **new device (`is_new_device = True`)** have an overall fraud rate of **$12.90\\%$** versus **$2.13\\%$** on known devices (**$6.1\\times$ higher risk**). Inside the critical night windows (22h–23h), a new **mobile** device reaches **$65.5\\%$ to $83.7\\%$** fraud probability.
3. **Amount band (`valor_transacao`) and noise (`score_interno`, `temperatura_celsius`):**
   - Frauds cluster at moderate tickets (mean $\\text{R\\$ } 30.86$, median $\\text{R\\$ } 27.21$, interquartile range $\\text{R\\$ } 19.41–37.96$) and avoid high values (`valor_categoria = alto` has only $0.28\\%$ fraud), likely to avoid legacy approval-limit rules.
   - The institution's current `score_interno` averages $500.4$ on legitimate transactions and $499.3$ on frauds (correlation $-0.0028$), showing that the legacy score **has no discriminative power** and should be replaced by the Machine Learning model."""))

    # Cell 3: Feature Engineering & Loaded Joblib Pipelines
    cells.append(new_code_cell("""# Inspect the pre-trained pipelines produced via colab-cli (.joblib) — 8-model benchmark
model_names = [
    "naive_baseline",
    "logistic_regression",
    "random_forest",
    "hist_gradient_boosting",
    "xgboost",
    "lightgbm",
    "catboost",
    "soft_voting_ensemble",
]
models = {
    name: joblib.load(BASE_DIR / "models" / f"{name}_fraud_model_cv.joblib")
    for name in model_names
}
print(f"Champion model selected for production: {report['champion_model'].upper()}")
for name, pipe in models.items():
    ops = report["operational_tradeoffs"][name]
    print(f"  - {name:24s} | Train: {ops['train_time_sec']:6.2f}s | Artifact: {ops['artifact_size_kb']:7.1f} KB | Latency p50: {ops['p50_ms']:.2f} ms")

top_features_df = pd.DataFrame(report["top_feature_importances_xgboost"])
print("\\nTop 12 features by importance:")
display(top_features_df.head(12))"""))

    cells.append(new_markdown_cell("""### Data Protocol: Training, Selection and Testing
This section replaces an earlier, optimistic protocol (random 80/20 split + shuffled CV) in which the *threshold* and the champion were chosen on the holdout itself and all $26{,}214$ customers appeared in both train and test. The current protocol is:
- **Rolling-origin (walk-forward) validation:** for each month $M$ from Jul to Dec/2025, train on **all months before $M$** and test on $M$ (June is a *burn-in* month used only to pick the *threshold* and the champion). That gives $6$ out-of-time test months, $263{,}913$ transactions and $10{,}721$ frauds. No test month sees data from its future.
- **Selection without peeking at the test:** the F1-optimal *threshold* and the champion for month $M$ come **only from out-of-time predictions of months $<M$**. The champion follows a parsimony rule: models within $1$ standard deviation of the best PR-AUC are tied, and the first of a fixed, hardware-independent preference order (LightGBM > XGBoost > CatBoost > HistGB > RF > LR > Ensemble) wins.
- **Constants fitted on training data only:** the median/mean/std of the fraudulent ticket and the value band ($5\\%$–$95\\%$ of fraud amounts) are recomputed in every fold (`fit_domain_params`). The 4 regimes (hour/merchant/region) remain domain hypotheses that came from full-year EDA — an accepted limitation: the test shows they hold month after month ($0$ frauds outside the regimes in every month) but cannot prove that no new regime will appear.
- **Production model:** after selection, models are **refit on all of 2025**; the production *threshold* ($0.288$) is the F1 optimum of the pooled out-of-time predictions (Jun–Dec).
- **Features:** $36$ numeric (including $12$ calendar/seasonality features) + $7$ categorical via `OneHotEncoder(handle_unknown='ignore')` = $72$ columns after encoding. The pipeline (`ColumnTransformer` + classifier) is serialized to `.joblib`, with the fitted constants in `models/domain_params.json`, keeping parity with the FastAPI microservice.
- **Protocol limit:** the bootstrap CI resamples rows independently and ignores temporal correlation; read it as optimistic."""))

    # Cell 3b: Execution environment, Colab workflow and CUDA
    cells.append(new_markdown_cell("""### How the Training Was Executed: Colab, `colab-cli` and CUDA
All model fitting runs **remotely on Google Colab** through `colab-cli`, never on the analyst's laptop (`scripts/colab_train_and_score.sh`):
1. `colab new --gpu T4 --high-mem` provisions a High-RAM VM (a T4 GPU for the full benchmark; `GPU=none` gives a CPU-only VM, used for the ablation, because those models do not need a GPU).
2. The script uploads a tarball with `train.py` and the two CSV files, then `colab install` pins the package versions to the ones used locally (so the `.joblib` pickles load without version warnings).
3. Training is launched as a **background process on the VM** that writes `/content/train.log` (`python3 -u`, timestamped lines with fold, model, elapsed time). The runner polls the log through `colab exec -f scripts/colab_tail.py` and streams new lines to the terminal, so a long run never looks frozen. The same command can be run from a second terminal: `watch -n 10 'colab exec -s atf-fraud -f scripts/colab_tail.py --env N=30'`.
4. When the exit-code file appears, the artifacts (`models/`, `deliverables/`) are downloaded and the VM is stopped (`colab stop`) so no compute units are wasted.

**What CUDA does here (and what it does not):**
- With `--gpu`, **XGBoost** trains with `device="cuda"` (GPU histogram algorithm) and **CatBoost** with `task_type="GPU"`. These are the only two libraries in the benchmark that ship a GPU path in their standard pip wheels.
- **LightGBM** (standard wheel), **Random Forest**, **HistGradientBoosting** and **Logistic Regression** (scikit-learn) have no CUDA path in this setup and always run on the CPU cores of the VM (`n_jobs = nproc`).
- **The gain is modest by design:** the dataset is small ($\\approx 0.5$M rows $\\times$ 72 features, 300 trees), so each model fits in seconds and transferring data to the GPU is a large share of the cost. Measured on the same VM family: XGBoost final fit $10.96$ s (CPU) vs $4.1$ s (T4), CatBoost $50.4$ s vs $11.5$ s, and the whole pipeline $\\approx 16$ min (CPU) vs $\\approx 10$–$12$ min (T4). A GPU becomes worthwhile with far more rows or trees.
- **Artifacts stay CPU-portable:** after training, `make_cpu_portable()` switches the XGBoost booster back to `device="cpu"` before `joblib.dump`, so the FastAPI container (CPU only, no CUDA driver) loads and serves the same file. CatBoost GPU models already predict on the CPU.
- **Reproducibility caveat:** GPU histogram training is not bit-identical to the CPU version. The same XGBoost configuration gave a pooled out-of-time PR-AUC of $0.6871$ on CPU and $0.6861$ on the T4; CatBoost $0.6878$ vs $0.6883$. These differences are far below the month-to-month noise ($\\pm 0.027$) and do not change any conclusion. For the same reason the champion rule never uses training time (it would change with the hardware): ties are broken by a fixed preference order."""))

    cells.append(new_code_cell("""# Execution environment recorded by the training run, and per-model final-fit cost
env = report["execution_environment"]
print(f"Platform : {env['platform']}")
print(f"Python   : {env['python']}")
print(f"GPU used : {env.get('gpu_training', False)}  (XGBoost -> CUDA, CatBoost -> GPU; others on CPU)")
print("Library versions:", report["versions"])
ops_df = pd.DataFrame(report["operational_tradeoffs"]).T[["train_time_sec", "artifact_size_kb", "p50_ms", "p95_ms"]]
ops_df.columns = ["Final fit on all 2025 (s)", "Artifact (KB)", "Inference p50 (ms)", "Inference p95 (ms)"]
display(ops_df.round(2))"""))

    cells.append(new_markdown_cell("""**Reading the table:** fit times are for the final refit on all 523,525 rows. Inference latency is measured on a single row on the CPU, which is what the FastAPI service does. Random Forest ($\\approx 12$ MB, $\\approx 52$ ms) and the Ensemble ($\\approx 48$ ms) are the only models that are slow enough to matter in the Kafka path; every single gradient-boosted model answers in $\\approx 7$–$9$ ms."""))

    # Cell 4: Model Comparison
    cells.append(new_code_cell("""# 8-model comparison: rolling-origin validation (Jul-Dec/2025), December alone, Nov-Dec, Brier and Bootstrap 95% CI
rows_comp = []
for name in model_names:
    cv_m = report["cross_validation"]["metrics"][name]
    te_05 = report["test_metrics_at_threshold_0_5"][name]
    te_opt = report["test_metrics_at_optimal_f1_threshold"][name]
    ch = report["chronological_validation_nov_dec"][name]
    ci = report["bootstrap_95ci_test"][name]
    ops = report["operational_tradeoffs"][name]
    rows_comp.append({
        "Model": f"{name} ★" if name == report["champion_model"] else name,
        "Monthly PR-AUC (mean ± sd, 6 months)": f"{cv_m['average_precision']['mean']:.4f} ± {cv_m['average_precision']['std']:.4f}",
        "Pooled out-of-time PR-AUC [95% CI*]": f"{te_05['average_precision']:.4f} [{ci['average_precision_95ci'][0]:.3f}, {ci['average_precision_95ci'][1]:.3f}]",
        "PR-AUC Nov-Dec": f"{ch['average_precision']:.4f}",
        "PR-AUC December only": f"{report['december_stress_test'][name]['at_0_5']['average_precision']:.4f}",
        "ROC-AUC": f"{te_05['roc_auc']:.4f}",
        "Brier Score": f"{te_05['brier_score']:.5f}",
        "F1 @0.50": f"{te_05['f1']:.4f}",
        "F1 @walk-forward thr.": f"{te_opt['f1']:.4f}",
        "p50 (ms)": f"{ops['p50_ms']:.2f}",
    })

comp_df = pd.DataFrame(rows_comp)
display(comp_df)
display(Image(filename=str(BASE_DIR / "deliverables" / "figures" / "fig2_roc_pr_curves.png")))"""))

    cells.append(new_markdown_cell("""### Model Comparison and Statistical Significance
1. **Out-of-time performance (Jul–Dec/2025, $263{,}913$ transactions):** tree-based models reach **ROC-AUC $\\approx 0.985$** and **PR-AUC $0.685$–$0.689$**, about **$17\\times$ the random baseline** ($\\approx 4.1\\%$). Logistic Regression is at $0.673$.
2. **Differences between tree models are noise:** monthly PR-AUC varies by $\\pm 0.027$ and the gaps between XGBoost, LightGBM, CatBoost and the Ensemble are $< 0.005$. There is no statistical winner; the champion (**LightGBM**) was chosen by the parsimony rule (tie within $1$ standard deviation → fixed preference order, LightGBM first), with p50 latency of $\\approx 8$ ms.
3. **Month-to-month variability is larger than previously reported:** the standard deviation of monthly PR-AUC is $0.013$–$0.028$ (not $< 0.0025$, as the previous version claimed from shuffled CV alone). Months range from $0.654$ (Nov) to $0.734$ (Dec).
4. **Why the numbers are lower than in the old protocol (controlled ablation, `deliverables/ablation_protocol_drop.md`):** changing one factor at a time for LightGBM, PR-AUC goes $0.694$ (legacy) → $0.692$ (new features, neutral) → $0.704$ (scoring only the Jul–Dec rows of the random test: those months are *easier*) → **$0.687$ when training on the past only** (−$0.017$; Logistic Regression −$0.033$) → $0.687$ (walk-forward threshold; only $-0.002$ F1). The headline drop of $\\approx 0.006$ is the net of a real $-0.017$ cost of training on the past only and a $+0.011$ favorable month mix. Training on the past also uses less data than 80%, so that step mixes leakage with training size. The legacy random-split PR-AUC varies $0.684$–$0.704$ across seeds, so the old and new headline numbers alone are not significantly different.
5. \\* The 95% CI (bootstrap, $[0.677;\\ 0.698]$ for the champion) resamples rows independently and ignores temporal correlation; it is optimistic."""))

    # Cell 4b: Seasonality
    cells.append(new_code_cell("""# Seasonality: actual rate vs mean predicted probability per month, calendar ablation and December stress test
seas = report["seasonality"]
champ = report["champion_model"]
cal = pd.DataFrame(seas["monthly_calibration_champion"]).T
cal.index.name = "Month (2025)"
cal["Calibration error (pp)"] = (cal["mean_predicted_probability"] - cal["actual_fraud_rate"]) * 100
cal = cal.rename(columns={"rows": "Transactions", "actual_fraud_rate": "Actual rate", "mean_predicted_probability": "Mean predicted prob.", "champion_pr_auc": "Champion PR-AUC"})
print(f"Out-of-time calibration of the champion ({champ}) by month:")
cal_fmt = cal.copy()
for col, fmt in {"Actual rate": "{:.2%}", "Mean predicted prob.": "{:.2%}", "Champion PR-AUC": "{:.4f}", "Calibration error (pp)": "{:+.2f}"}.items():
    cal_fmt[col] = cal_fmt[col].map(fmt.format)
display(cal_fmt)

abl = seas["calendar_ablation_lightgbm"]
abl_df = pd.DataFrame({"With calendar": abl["with_calendar"], "Without calendar": abl["without_calendar"], "Δ PR-AUC": abl["delta_pr_auc_by_month"]})
abl_df.index.name = "Month"
print(f"\\nLightGBM ablation (out-of-time PR-AUC) — pooled: with={abl['pooled_pr_auc_with']:.4f} | without={abl['pooled_pr_auc_without']:.4f}")
display(abl_df.round(4))

dec = report["december_stress_test"][champ]
print(f"\\nDecember stress test (model trained on Jan-Nov only), champion {champ}:")
for label, key in [("@0.50", "at_0_5"), (f"@walk-forward threshold ({dec['threshold_walk_forward']:.3f})", "at_walk_forward_threshold")]:
    m = dec[key]
    print(f"  {label:36s} Precision={m['precision']:.3f} Recall={m['recall']:.3f} F1={m['f1']:.3f} PR-AUC={m['average_precision']:.4f}")
print("\\nActual fraud rate by month in 2025 (%):", {k: round(v * 100, 2) for k, v in seas["monthly_fraud_rate_2025"].items()})
print("Limitation:", seas["limitation"])"""))

    cells.append(new_markdown_cell("""### Seasonality: What the Data Shows (and Does Not Show)
Initial hypothesis: holiday months, vacations and travel change transactional behavior. We tested it on real 2025 data:
1. **Volume, average ticket and new-device share are stable through the year** (average ticket $\\approx$ R\\$ 44 in every month; new devices $16$–$17\\%$). There is no seasonal shift in the inputs.
2. **Regimes R1 (fuel) and R2 (food) have stable fraud rates month to month** ($43$–$52\\%$). Real seasonality is **only in December**: R3 (e-commerce 20h–21h) exists only in December ($57\\%$) and R4 (22h–23h) rises from $\\approx 29\\%$ to $37\\%$. The overall rate goes from $3.7$–$3.9\\%$ (Jan–Nov) to $5.42\\%$ (Dec).
3. **Calendar features** (December, days to Christmas, holidays and eve, vacation season, payday window, day-of-year sine/cosine, and interactions with R4/e-commerce) were added and **ablated** against an identical LightGBM without them: pooled PR-AUC $0.6874$ (with) vs $0.6882$ (without), and December $0.7341$ vs $0.7348$. **The gain is zero, within noise.**
4. **Why:** in every test fold up to November the model has never seen December (the December features are constant in training), and December appears as a test month only once. With a single year, a "December effect" and a "holiday effect" cannot be separated, and no other month's seasonality can be validated out of time.
5. **Measured operational consequence:** the model trained on Jan–Nov **underestimates December** (predicted $4.55\\%$ vs actual $5.42\\%$; $-0.87$ pp). In December the $0.50$ *threshold* leaves Recall at $\\approx 50\\%$, while the walk-forward *threshold* ($0.288$) recovers $\\approx 76\\%$ Recall at $\\approx 62\\%$ Precision (F1 $0.683$) — **the Step-Up layer cushions the seasonality the model did not learn**.
6. **Recommendation:** (a) keep the calendar features (zero cost, already active in production, and the final model was refit with December included); (b) monitor alert rate and calibration in Nov/Dec 2026 and on peak dates; (c) re-evaluate with $\\ge 2$ years of history before claiming any learned seasonal effect."""))

    # Cell 4c: Ablation of the protocol change
    cells.append(new_code_cell("""# Controlled attribution of the metric drop between the legacy protocol and the current one (one factor per step)
abl_path = BASE_DIR / "deliverables" / "ablation_protocol_drop.json"
abl_all = json.loads(abl_path.read_text(encoding="utf-8"))
step_names = {
    "S1": "Legacy: legacy features, random 80/20, threshold tuned on test",
    "S2": "+ new features",
    "S3": "+ score only Jul-Dec rows of that random test (month mix)",
    "S4": "+ train on the past only (walk-forward), threshold still tuned on test",
    "S5": "+ walk-forward threshold from prior months (= current protocol)",
}
rows_abl = []
for model_name in ["lightgbm", "xgboost", "logistic_regression"]:
    prev = None
    for key, label in step_names.items():
        v = abl_all[model_name][key]
        rows_abl.append({
            "Model": model_name, "Step": key, "Condition": label,
            "PR-AUC": round(v["pr_auc"], 4),
            "Δ PR-AUC": "" if prev is None else f"{v['pr_auc'] - prev['pr_auc']:+.4f}",
            "F1 @threshold": round(v["f1_at_threshold"], 4),
            "Δ F1": "" if prev is None else f"{v['f1_at_threshold'] - prev['f1_at_threshold']:+.4f}",
        })
        prev = v
display(pd.DataFrame(rows_abl))
print("Random-split PR-AUC of the legacy setup across 3 seeds (LightGBM):", [round(x, 4) for x in abl_all["lightgbm"]["S1_seed_pr_auc"]])"""))

    cells.append(new_markdown_cell("""### Ablation: Why the Metrics Dropped
The old protocol reported PR-AUC $\\approx 0.692$ and the current one $0.687$. To make both numbers comparable, the ablation above changes **one factor per step** with the same models (random-split steps are averaged over 3 seeds; it ran on a CPU Colab VM):
- **Features (S1→S2): neutral** ($-0.0015$ to $+0.003$ PR-AUC). The new constants fit on training rows, the calendar features and the removal of raw `month`/`day` neither help nor hurt. Under walk-forward, legacy and new features give the same result ($0.6875$ vs $0.6874$).
- **Month mix (S2→S3): $+0.011$.** Inside a random test set the Jul–Dec rows are *easier* than the year as a whole. This favorable mix hid part of the real cost.
- **Training on the past only (S3→S4): $-0.017$ PR-AUC for the trees and $-0.033$ for Logistic Regression.** This is the real cost of the honest protocol. Caveat: this step also trains on less data (6–11 months instead of 80% of the year), so it mixes "no leakage from future/same-month rows and repeated customers" with "less training data"; the experiment cannot separate them.
- **Threshold protocol (S4→S5): only $\\approx -0.002$ F1.** Tuning the threshold on the test set was a smaller problem than the random split.
- **Net:** the headline drop ($\\approx -0.006$) is $-0.017$ (past-only) offset by $+0.011$ (month mix). Because the legacy PR-AUC itself varies $0.684$–$0.704$ across random seeds, the old and new headline numbers are not significantly different by themselves; the S4-vs-S3 gap is the robust finding."""))

    # Cell 5: Threshold Optimization, Confusion Matrix & Slice Analysis
    cells.append(new_code_cell("""# Confusion matrices of the champion model (out-of-time test, Jul-Dec/2025, 263,913 transactions) and slice analysis
champ = report["champion_model"]
champ_05 = report["test_metrics_at_threshold_0_5"][champ]
champ_opt = report["test_metrics_at_optimal_f1_threshold"][champ]

cm_05 = np.array(champ_05["confusion_matrix_labels_0_1"])
cm_opt = np.array(champ_opt["confusion_matrix_labels_0_1"])

cm_table = pd.DataFrame([
    {
        "Decision policy": "Default threshold (0.50) — automatic block",
        "True Negatives (TN)": cm_05[0, 0],
        "False Positives (FP)": cm_05[0, 1],
        "False Negatives (FN)": cm_05[1, 0],
        "True Positives (TP)": cm_05[1, 1],
        "FPR (legitimate-customer friction)": f"{champ_05['false_positive_rate']*100:.2f}%",
        "Precision": f"{champ_05['precision']*100:.2f}%",
        "Recall": f"{champ_05['recall']*100:.2f}%",
        "F1-Score": f"{champ_05['f1']:.4f}",
    },
    {
        "Decision policy": f"F1-optimal threshold ({champ_opt['threshold']:.3f}) — Step-Up Auth (2FA)",
        "True Negatives (TN)": cm_opt[0, 0],
        "False Positives (FP)": cm_opt[0, 1],
        "False Negatives (FN)": cm_opt[1, 0],
        "True Positives (TP)": cm_opt[1, 1],
        "FPR (legitimate-customer friction)": f"{champ_opt['false_positive_rate']*100:.2f}%",
        "Precision": f"{champ_opt['precision']*100:.2f}%",
        "Recall": f"{champ_opt['recall']*100:.2f}%",
        "F1-Score": f"{champ_opt['f1']:.4f}",
    },
])
display(cm_table)

# Slice analysis by region, device, merchant type and shift
slice_rows = []
for group_name, group_dict in report["slice_analysis_champion_test"].items():
    for subpop, vals in group_dict.items():
        slice_rows.append({
            "Dimension": group_name,
            "Segment": subpop,
            "Samples (Jul-Dec)": vals["count"],
            "Actual frauds": vals["fraud_count"],
            "Actual fraud rate (%)": round(vals["fraud_rate"] * 100, 2),
            "Precision @0.50 (%)": round(vals["precision_at_0_5"] * 100, 2),
            "Recall @0.50 (%)": round(vals["recall_at_0_5"] * 100, 2),
            "F1 @0.50": round(vals["f1_at_0_5"], 4),
        })
display(pd.DataFrame(slice_rows))
display(Image(filename=str(BASE_DIR / "deliverables" / "figures" / "fig3_feature_importance_threshold.png")))"""))

    cells.append(new_markdown_cell("""### Dual-Threshold Strategy and Operational Fairness (Slice Analysis)
To address **financial risk** and **legitimate-customer experience** together, we propose a layered decision policy on the estimated probability $p$:
- **Tier 1 — Instant approval ($p < 0.288$):** $\\approx 94.9\\%$ of transactions pass with no friction; $97.8\\%$ of legitimate customers are not bothered (FPR of $2.23\\%$ on the out-of-time test).
- **Tier 2 — Step-Up authentication / 2FA / biometrics ($0.288 \\le p < 0.500$):** captures **$+2{,}133$ extra frauds** (raising **Recall from $53.2\\%$ to $73.1\\%$** and **F1 from $0.608$ to $0.648$**) at the cost of **$+3{,}288$ legitimate customers challenged** ($\\approx 1.3\\%$ of the legitimate base), who only need to confirm in the app. Each month's *threshold* was chosen using prior months only.
- **Tier 3 — Preventive automatic block ($p \\ge 0.500$):** **$70.8\\%$ Precision** and **$0.93\\%$ False Positive rate** over the legitimate base, with Recall of $53.2\\%$."""))

    cells.append(new_markdown_cell("""### Choosing the Production Model
The five tree models are **statistically tied** (pooled out-of-time PR-AUC $0.686$–$0.689$, differences $< 0.003$, versus a month-to-month standard deviation of $\\approx 0.027$), so the choice is operational rather than a performance claim:
- **Champion: LightGBM** — the rule fixed before the final run (tie within one standard deviation → fixed preference order) selects it; it retrains in $\\approx 6$ s on CPU with no GPU dependency, has p50 $\\approx 7.8$ ms and a $554$ KB artifact, and the best December-only PR-AUC among single models ($0.7341$).
- **Credible alternative: CatBoost** — best Nov–Dec PR-AUC ($0.7005$), smallest artifact ($300$ KB) and lowest latency ($6.7$ ms), at a slower retrain. It is already in `models/` and can be activated with `FRAUD_MODEL=catboost` without retraining.
- **Rejected:** the Ensemble (about $+0.001$ pooled for $6\\times$ the latency), Random Forest ($12$ MB, $52$ ms) and Logistic Regression (twice as exposed to past-only training: $-0.033$ vs $-0.017$ PR-AUC).

### How to Reproduce Everything
```bash
GPU=T4 bash scripts/colab_train_and_score.sh            # full benchmark on a Colab T4 (GPU=none for CPU-only)
JOB=ablation bash scripts/colab_train_and_score.sh      # protocol ablation on a CPU Colab VM
.venv/bin/python scripts/render_artefact_charts.py      # figures (light, local)
.venv/bin/python scripts/build_notebook.py              # this notebook
docker compose up -d --build                            # real-time stack (see run.md)
```"""))

    # Cell 6: Scoring January 2026 & Business Insights
    cells.append(new_code_cell("""# Detailed analysis of the classified January/2026 file (44,451 transactions)
jan_fc = report["january_2026_forecast"]
print("=== JANUARY/2026 CLASSIFICATION SUMMARY ===")
print(f"Transactions evaluated: {jan_fc['total_transactions']:,}")
print(f"Classified as fraud (flag_fraude=True @ 0.50): {jan_fc['flagged_at_0_50']:,} ({jan_fc['flagged_rate_at_0_50']*100:.2f}%) | Protected volume: R$ {jan_fc['amount_flagged_at_0_50_brl']:,.2f}")
print(f"Step-Up + Block (@ {jan_fc['optimal_f1_threshold']:.3f}): {jan_fc['flagged_at_optimal_f1']:,} ({jan_fc['flagged_rate_at_optimal_f1']*100:.2f}%) | Monitored volume: R$ {jan_fc['amount_flagged_at_optimal_brl']:,.2f}")
print(f"Expected fraud volume (sum of probabilities): {jan_fc['expected_fraud_volume_sum_probs']:,.1f} transactions ({jan_fc['expected_fraud_rate_mean_prob']*100:.2f}%)")

print("\\nDistribution by risk tier (nivel_risco) in January/2026:")
tier_df = df_jan_scored.groupby("nivel_risco").agg(
    Transactions=("valor_transacao", "count"),
    Percent=("valor_transacao", lambda x: round(len(x) / len(df_jan_scored) * 100, 2)),
    Total_Amount_BRL=("valor_transacao", lambda x: round(x.sum(), 2)),
    Mean_Probability=("probabilidade_fraude", lambda x: round(x.mean() * 100, 2)),
).reindex(["BAIXO", "MODERADO", "ALTO", "CRITICO"])
display(tier_df)

print("\\nTop 10 highest-risk transactions in January/2026:")
display(df_jan_scored.sort_values("probabilidade_fraude", ascending=False).head(10)[
    ["datahora_transacao", "nome_estabelecimento", "tipo_estabelecimento", "valor_transacao", "nome_cliente", "cidade", "device_type", "is_new_device", "probabilidade_fraude", "flag_fraude", "nivel_risco"]
])
display(Image(filename=str(BASE_DIR / "deliverables" / "figures" / "fig4_jan2026_predictions.png")))"""))

    cells.append(new_markdown_cell("""### Executive Conclusion and Production Architecture
1. **Results on the January/2026 file ($44{,}451$ unlabeled transactions):**
   - The sum of probabilities points to **$\\approx 1{,}683$ frauds ($3.79\\%$)**, in line with January/2025 ($3.73\\%$) and with the regime profile (share of transactions in a risk regime: $11.2\\%$ in Jan/2026 vs $11.3\\%$ in 2025). This is an *estimate*, not a validation: January has no labels and assumes out-of-time calibration (see the seasonality section, where calibration fails in December).
   - Direct block ($p \\ge 0.50$): **$1{,}315$ transactions ($2.96\\%$)**, exposure of **$\\text{R\\$ } 39{,}958.90$**, expected precision $\\approx 71\\%$.
   - With Step-Up Auth ($p \\ge 0.288$): **$2{,}324$ transactions ($5.23\\%$)**, **$\\text{R\\$ } 69{,}400.10$** under active protection, expected recall $\\approx 73\\%$.
2. **Architectural innovation — real-time detection with Kafka messaging and a dashboard:**
   - Beyond the predictive model, we built a full containerized microservice architecture (`compose.yaml`):
     - **Transaction Gateway (Spring Boot + PostgreSQL):** receives transactions via REST (`POST /transactions`), persists the initial `QUEUED` state and publishes to the Kafka topic `transacoes-solicitadas`, partitioned by customer/card.
     - **Fraud Analyzer (Spring Boot + WebFlux + Kafka DLT):** consumes events asynchronously, calls the ML inference service with *retry* and a *Dead-Letter Topic* (`transacoes-solicitadas.DLT`), and publishes the verdict to `transacoes-analisadas`.
     - **ML Inference Service (FastAPI + Joblib):** loads the `.joblib` pipeline trained on Google Colab and runs feature engineering and prediction in $< 10\\text{ ms}$.
     - **Fraud Operations Dashboard (React + TypeScript + Vite):** real-time operations panel with a transaction queue, fraud-alert filters, a lifecycle inspector and a *Model Card* with validation metrics.
   - **Full solution repository:** [https://github.com/leorossi08/atf-challenge-fraud-detection](https://github.com/leorossi08/atf-challenge-fraud-detection)"""))

    nb.cells = cells
    NOTEBOOK_PATH.write_text(nbformat.writes(nb), encoding="utf-8")
    print(f"Created notebook at {NOTEBOOK_PATH}, executing cells...")

    client = NotebookClient(nb, timeout=300, kernel_name="python3", resources={"metadata": {"path": str(BASE_DIR)}})
    client.execute()

    NOTEBOOK_PATH.write_text(nbformat.writes(nb), encoding="utf-8")
    DELIVERABLE_NOTEBOOK_COPY.parent.mkdir(parents=True, exist_ok=True)
    DELIVERABLE_NOTEBOOK_COPY.write_text(nbformat.writes(nb), encoding="utf-8")
    print(f"Executed notebook saved to {NOTEBOOK_PATH} and {DELIVERABLE_NOTEBOOK_COPY}")


if __name__ == "__main__":
    build_notebook()
