# ATF Fraud Detection Case — ML Solution, Kafka Event Pipeline & Operations Dashboard

**Repository:** https://github.com/leorossi08/atf-challenge-fraud-detection-history

> **Demo / Portfolio Notice:** This repository is a technical case study and local demonstration architecture — **not a production fraud-detection service**. It uses synthetic transaction data, a single-node PLAINTEXT Kafka broker, unauthenticated local APIs and dashboard, and pre-trained `.joblib` model artifacts bound to `127.0.0.1`. Do not deploy it directly to production or point it at real payment data without adding authentication, TLS/SASL, secrets management, monitoring, and compliance controls.

End-to-end solution for the **Fraud Prevention Case (January/2026)**, combining:
1. **Data Science & Machine Learning (trained remotely via `colab-cli` on a High-RAM Google Colab VM, with optional GPU):**
   - Exploration of 523,525 synthetic historical transactions from 2025 (`data/transacoes_historico_2025.csv`) and identification of the **4 spatio-temporal fraud regimes** that hold 100% of the 20,485 frauds.
   - Feature engineering (`services/ml-inference-service/train.py`) with constants fit on training data only, and **month-by-month rolling-origin (walk-forward) validation, Jul–Dec/2025** (263,913 out-of-time transactions) comparing 8 models. Thresholds and the champion are chosen from prior months only. Champion: **LightGBM** (**ROC-AUC = 0.985**, **PR-AUC = 0.687**); the tree models are statistically tied (see [`model-evaluation.md`](model-evaluation.md)).
   - Seasonality handling (December, Christmas proximity, holidays, vacation season) with an ablation and a December stress test.
   - Pre-trained artifacts exported from Google Colab and versioned in `models/*.joblib` + `models/fraud_models_cv.metrics.json` + `models/domain_params.json`.
2. **Case Deliverables:**
   - **Single executed notebook:** [`Case_Fraude_Desenvolvimento.ipynb`](Case_Fraude_Desenvolvimento.ipynb) (code + analytical Markdown cells at every step + embedded charts).
   - **Scored January/2026 output:** [`deliverables/transacoes_jan2026_classificadas.csv`](deliverables/transacoes_jan2026_classificadas.csv) (44,451 transactions classified with `flag_fraude`, `probabilidade_fraude`, `flag_fraude_threshold_otimo`, and `nivel_risco`).
   - **Analysis & figures:** [`model-evaluation.md`](model-evaluation.md), [`deliverables/ablation_protocol_drop.md`](deliverables/ablation_protocol_drop.md), and charts in `deliverables/figures/`.
3. **Real-Time Detection System (Kafka + Microservices + Dashboard):**
   - **Operations Dashboard (`frontend/`):** React 19 + TypeScript + Nginx; monitors the transaction queue in real time, filters fraud alerts, inspects contextual attributes (merchant, city, device, score), and displays the *Model Card* with validation metrics.
   - **Transaction Gateway (`services/transaction-gateway/`):** Spring Boot 3 (Java 25) + JPA/PostgreSQL + Kafka Producer; validates case transactions, stores the `QUEUED` state, and publishes to `transacoes-solicitadas`, partitioned by customer (`cardId`).
   - **Apache Kafka (`compose.yaml`):** KRaft broker isolated on the Compose private network with request (`transacoes-solicitadas`), result (`transacoes-analisadas`), and Dead-Letter (`transacoes-solicitadas.DLT`) topics.
   - **Fraud Analyzer (`services/fraud-analyzer/`):** Spring Boot 3 (Java 25) + WebFlux + Kafka Consumer; consumes requests, calls the ML inference service with retries and DLT, and publishes `PROCESSING` and `COMPLETED` events.
   - **ML Inference Service (`services/ml-inference-service/`):** FastAPI service that loads the `.joblib` pipeline (plus `domain_params.json`) and classifies transactions in `< 10 ms`.

---

## System Architecture

![System Architecture](deliverables/figures/system_architecture.png)

For sequence diagrams, offline Colab training flow, and project layout details, see [`ARCHITECTURE.md`](ARCHITECTURE.md).

---

## Key Case Insights

| Discovered Spatio-Temporal Regime | Time Window | Geographic Scope | Volume (2025) | Frauds (2025) | Fraud Rate | Rate w/ New Mobile |
| --- | --- | --- | ---: | ---: | ---: | ---: |
| **R1: Fuel stations (`Fuel`)** | 00h–08h | São Paulo and Rio de Janeiro | 5,495 | 2,633 | **47.92%** | **80.90%** |
| **R2: Food & Beverage (`Food & Beverage`)** | 12h–14h | South and Southeast (5 capitals) | 9,274 | 4,449 | **47.97%** | **80.65%** |
| **R3: Seasonal year-end e-commerce** | 20h–21h (Dec) | Nationwide (7 capitals) | 779 | 446 | **57.25%** | **83.72%** |
| **R4: Multi-merchant late-night window** | 22h–23h | Nationwide (all sectors) | 43,614 | 12,957 | **29.71%** | **65.47%** |
| **Safe zone (outside the 4 regimes)** | All other hours | Nationwide | 464,363 | 0 | **0.00%** | **0.00%** |

- **Legacy score failure:** `score_interno` (0–1000) has a correlation of `-0.0028` with actual fraud (mean `500.4` on legitimate vs `499.3` on frauds).
- **Seasonality:** real seasonality exists only in December (R3 appears, R4 rises from ≈ 29% to 37%, overall rate 3.7–3.9% → 5.42%). Calendar features gave **no measurable gain** (PR-AUC 0.6874 vs 0.6882 without), and the Jan–Nov model underestimates December by ≈ 0.9 pp; the Step-Up tier absorbs it. With only one year of data, a December effect and a holiday effect cannot be separated.
- **January/2026 classification (`44,451` transactions, unlabeled):**
  - **Expected volume (sum of probabilities):** `1,682.8` frauds (`3.79%`), in line with January/2025 (`3.73%`) — an estimate, not a validation.
  - **Automatic block (`p >= 0.50`):** `1,315` transactions flagged (`2.96%`), protecting **R$ 39,958.90** at **70.8% precision** and **0.93% false-positive rate** (out-of-time test).
  - **Step-Up Auth / 2FA policy (`p >= 0.288`, walk-forward F1 optimum):** `2,324` transactions monitored (`5.23%`), **R$ 69,400.10** protected, raising **Recall from 53.2% to 73.1%** (+2,133 frauds, +3,288 legitimate customers challenged).

---

## Prerequisites

- **Running the full local stack:** Docker Engine and Docker Compose v2 (`docker compose`).
- **Running Python tests / demo scripts locally:** Python 3.12+ and a virtual environment with `services/ml-inference-service/requirements-test.txt` (or `requirements-train.txt` for chart/notebook scripts).
- **Running frontend tests / builds locally:** Node.js 20+ and npm.
- **Running Java microservice tests locally:** Java 25 and Apache Maven (`mvn`).
- **Optional remote retraining:** `colab-cli` configured with a Google Colab account.

---

## How to Run the Local Stack (Docker Compose)

```bash
cp .env.example .env
# Edit .env and set a local password for POSTGRES_PASSWORD
docker compose up --build
```

Services are published on loopback only (`127.0.0.1`):

| Service | URL |
| --- | --- |
| Operations Dashboard (React) | http://localhost:3000 |
| Transaction Gateway API (Spring Boot) | http://localhost:8080 |
| ML Inference API Docs (FastAPI) | http://localhost:8000/docs |
| ML Inference Health | http://localhost:8000/health |
| Model Evaluation Metrics | http://localhost:8000/metrics |

To send sample transactions from the January/2026 dataset through the Kafka queue and verify the end-to-end flow:

```bash
python3 scripts/send_demo_transactions.py 25
bash scripts/smoke-test-flow.sh
```

See [`run.md`](run.md) for a step-by-step walkthrough and VPN/Docker networking troubleshooting.

---

## How to Reproduce Training on Google Colab via `colab-cli`

Heavy ML training runs on Google Colab (`--high-mem`, T4 GPU by default for XGBoost/CatBoost); the local inference stack consumes the exported `.joblib`, `.metrics.json`, and `domain_params.json` artifacts in `models/`. To re-run training on Colab:

```bash
GPU=T4 bash scripts/colab_train_and_score.sh     # GPU=none for a CPU-only VM
```

Training runs as a background process on the VM and logs to `/content/train.log`; the script streams it. To follow it from a second terminal:

```bash
watch -n 10 'colab exec -s atf-fraud -f scripts/colab_tail.py --env N=30'
colab log -s atf-fraud -n 20
```

The protocol ablation (`deliverables/ablation_protocol_drop.md`) is reproduced with `JOB=ablation bash scripts/colab_train_and_score.sh`.

To regenerate the figures and the executed notebook locally from the artifacts (and optionally build the presentation/zip package):

```bash
.venv/bin/python scripts/render_artefact_charts.py
.venv/bin/python scripts/render_architecture_diagrams.py
.venv/bin/python scripts/build_notebook.py
.venv/bin/python scripts/build_presentation_and_zip.py
```

---

## Automated Tests

```bash
# Python ML inference service tests (requires requirements-test.txt)
.venv/bin/pytest services/ml-inference-service/test_inference.py

# Frontend unit tests and production build
cd frontend && npm test && npm run build

# Java microservice unit tests (requires JDK 25 + Maven)
mvn -f services/transaction-gateway/pom.xml test
mvn -f services/fraud-analyzer/pom.xml test
```

---

## Data, Artifacts & Limitations

- **Synthetic dataset:** The transaction CSVs (`data/transacoes_historico_2025.csv`, `data/transacoes_jan2026.csv`) use synthetic identifiers (`Cliente_XXXXX`), 10 generic merchant labels, and 7 Brazilian capitals. They do not represent real cardholders or production fraud distributions.
- **Large versioned artifacts:** `data/transacoes_historico_2025.csv` (~67 MB) and pre-trained models in `models/*.joblib` are included so the local inference stack and reproduction scripts work out of the box without external downloads.
- **Serialized models:** `models/*.joblib` files use Python `joblib`/pickle serialization. Only load `.joblib` artifacts from trusted sources.
- **Third-party case materials:** Case prompt and dataset provenance belong to the original case study context; verify redistribution permissions before reusing third-party data or branded deliverables.

---

## Additional Documentation

- [`ARCHITECTURE.md`](ARCHITECTURE.md) — System, sequence, and repository architecture diagrams.
- [`model-evaluation.md`](model-evaluation.md) — Full 8-model walk-forward benchmark and champion selection rationale.
- [`run.md`](run.md) — Local demo runbook and troubleshooting.

## License

No open-source license has been added to this repository yet. Until a `LICENSE` file is explicitly added by the repository owner, all rights remain reserved and third-party case materials remain subject to their original terms.
