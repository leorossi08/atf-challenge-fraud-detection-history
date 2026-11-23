# Guia de Execução Local da Demo (Case Prevenção a Fraudes — Janeiro/2026)

Este guia descreve como iniciar a arquitetura completa (React Dashboard + Spring Boot Gateway + Apache Kafka + Spring Boot Fraud Analyzer + FastAPI ML Service + PostgreSQL) para apresentação do case.

## 1. Pré-requisitos e Verificação dos Artefatos (`.joblib`)

Na raiz do repositório `atf-fraud-detection-case`:

```bash
test -f models/xgboost_fraud_model_cv.joblib
test -f models/lightgbm_fraud_model_cv.joblib
test -f models/logistic_regression_fraud_model_cv.joblib
test -f models/fraud_models_cv.metrics.json
test -f Case_Fraude_Desenvolvimento.ipynb
test -f Entrega_Case_Fraude_Jan2026.zip
```

## 2. Configurar `.env` e Subir os Containers

```bash
cp .env.example .env
# Edite .env com uma senha local segura em POSTGRES_PASSWORD
sudo docker compose up -d --build
sudo docker compose ps
```

Todos os serviços expostos fazem bind apenas em `127.0.0.1`:
- **Dashboard:** `http://localhost:3000`
- **Transaction Gateway:** `http://localhost:8080`
- **FastAPI ML Service:** `http://localhost:8000/docs`

## 3. Simular Fluxo em Tempo Real (Janeiro/2026)

1. Acesse `http://localhost:3000` e clique em **New demo transaction** para submeter uma transação customizada (escolhendo estabelecimento, cidade, tipo de dispositivo, se é dispositivo novo e horário).
2. Ou dispare um lote de transações reais de janeiro/2026 (`deliverables/transacoes_jan2026_classificadas.csv`) pelo terminal:

```bash
python3 scripts/send_demo_transactions.py 30
```

3. Valide o fluxo fim a fim com o smoke test:

```bash
bash scripts/smoke-test-flow.sh
```

## 4. Encerrar a Stack

```bash
sudo docker compose down
```
