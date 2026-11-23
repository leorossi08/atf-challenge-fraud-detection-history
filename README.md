# ATF Fraud Detection Case — ML Solution, Kafka Event Pipeline & Operations Dashboard

**Repositório:** https://github.com/leorossi08/atf-challenge-fraud-detection

Solução completa para o **Case de Prevenção a Fraudes (Janeiro/2026)**, combinando:
1. **Ciência de Dados & Machine Learning (executado remotamente via `colab-cli` em VM High-RAM do Google Colab):**
   - Exploração de 523.525 transações históricas de 2025 (`data/transacoes_historico_2025.csv`) e identificação dos **4 Regimes Espaço-Temporais de Fraude** que concentram 100% das 20.485 fraudes.
   - Engenharia de atributos determinística (`services/ml-inference-service/train.py`) e validação cruzada estratificada (5-Fold Stratified CV + Holdout intocado de 20% = 104.705 transações) comparando **XGBoost**, **LightGBM** e **Logistic Regression** (**ROC-AUC = 0,9855**, **PR-AUC = 0,6905–0,6963**).
   - Artefatos pré-treinados baixados do Google Colab e versionados em `models/*.joblib` + `models/fraud_models_cv.metrics.json`.
2. **Entregáveis Oficiais do Case:**
   - **Notebook Único Executado:** [`Case_Fraude_Desenvolvimento.ipynb`](Case_Fraude_Desenvolvimento.ipynb) (código + células analíticas Markdown em todas as etapas + gráficos embutidos).
   - **Arquivo `.zip` de Entrega:** [`Entrega_Case_Fraude_Jan2026.zip`](Entrega_Case_Fraude_Jan2026.zip) (também em `deliverables/`), contendo:
     - `transacoes_jan2026_classificadas.csv`: base de janeiro/2026 (44.451 transações) classificada com `flag_fraude`, `probabilidade_fraude`, `flag_fraude_threshold_otimo` e `nivel_risco`.
     - `Apresentacao_Case_Fraude_Jan2026.pdf`: apresentação executiva (7 slides widescreen 16:9) com diagnósticos de EDA, validação de modelos, política de duplo threshold e arquitetura em tempo real.
     - `Case_Fraude_Desenvolvimento.ipynb` e documentação complementar em `documentacao_extra/`.
3. **Inovação Arquitetural — Sistema de Detecção em Tempo Real (Kafka + Microsserviços + Dashboard):**
   - **Dashboard Operacional (`frontend/`):** React 19 + TypeScript + Nginx; monitora a fila de transações em tempo real, filtra alertas de fraude, inspeciona atributos contextuais (estabelecimento, cidade, dispositivo, score) e exibe o *Model Card* com métricas de CV e Holdout.
   - **Transaction Gateway (`services/transaction-gateway/`):** Spring Boot 3 + JPA/PostgreSQL + Kafka Producer; valida transações do case, grava o estado `QUEUED` e publica em `transacoes-solicitadas` particionado por cliente (`cardId`).
   - **Apache Kafka (`compose.yaml`):** broker KRaft isolado na rede privada do Compose com tópicos de solicitação (`transacoes-solicitadas`), resultado (`transacoes-analisadas`) e Dead-Letter Topic (`transacoes-solicitadas.DLT`).
   - **Fraud Analyzer (`services/fraud-analyzer/`):** Spring Boot + WebFlux + Kafka Consumer; consome solicitações, aciona o serviço de inferência ML com *retry* e DLT, e publica eventos `PROCESSING` e `COMPLETED`.
   - **ML Inference Service (`services/ml-inference-service/`):** FastAPI que carrega o pipeline `.joblib` treinado no Colab e classifica transações em `< 5 ms`.

---

## Principais Insights do Case

| Regime Espaço-Temporal Descoberto | Janela Horária | Escopo Geográfico | Volume (2025) | Fraudes (2025) | Taxa de Fraude | Taxa c/ Novo Mobile |
| --- | --- | --- | ---: | ---: | ---: | ---: |
| **R1: Postos de Combustível (`Fuel`)** | 00h às 08h | São Paulo e Rio de Janeiro | 5.495 | 2.633 | **47,92%** | **80,90%** |
| **R2: Alimentação (`Food & Beverage`)** | 12h às 14h | Sul e Sudeste (5 capitais) | 9.274 | 4.449 | **47,97%** | **80,65%** |
| **R3: E-commerce Sazonal de Fim de Ano** | 20h às 21h (Dez) | Nacional (7 capitais) | 779 | 446 | **57,25%** | **83,72%** |
| **R4: Janela Noturna Multi-Estabelecimento** | 22h às 23h | Nacional (Todos os setores) | 43.614 | 12.957 | **29,71%** | **65,47%** |
| **Zona Segura (Fora dos 4 Regimes)** | Demais horários | Nacional | 464.363 | 0 | **0,00%** | **0,00%** |

- **Falha do Score Legado:** O atributo `score_interno` (0–1000) possui correlação de `-0,0028` com a fraude real (média `500,4` em legítimas vs. `499,3` em fraudes).
- **Classificação de Janeiro/2026 (`44.451` transações):**
  - **Volume esperado (soma das probabilidades calibradas):** `1.681,3` fraudes (`3,78%`), alinhado à taxa histórica de janeiro/2025 (`3,73%`).
  - **Bloqueio Automático (`p >= 0,50`):** `1.314` transações sinalizadas (`2,96%`), protegendo **R$ 40.298,20** com **70,0% de precisão** e apenas **0,97% de falsos positivos**.
  - **Política com Step-Up Auth / 2FA (`p >= 0,314`, ótimo F1):** `2.018` transações monitoradas (`4,54%`), protegendo **R$ 61.274,61** e elevando o **Recall para 72,42%**.

---

## Como Executar a Stack Local (Docker Compose)

```bash
cp .env.example .env
# Defina uma senha local para POSTGRES_PASSWORD no arquivo .env
docker compose up --build
```

Serviços publicados exclusivamente em loopback (`127.0.0.1`):

| Serviço | URL |
| --- | --- |
| Dashboard Operacional (React) | http://localhost:3000 |
| Transaction Gateway API (Spring Boot) | http://localhost:8080 |
| ML Inference API Docs (FastAPI) | http://localhost:8000/docs |
| ML Inference Health | http://localhost:8000/health |
| Model Evaluation Metrics | http://localhost:8000/metrics |

Para enviar transações reais da base de janeiro/2026 pela fila Kafka:

```bash
python3 scripts/send_demo_transactions.py 25
bash scripts/smoke-test-flow.sh
```

---

## Como Reproduzir o Treinamento no Google Colab via `colab-cli`

Todo o processamento pesado de ML foi executado no Google Colab (`--high-mem`) e aqui no repositório consumimos apenas os arquivos `.joblib` e `.metrics.json`. Para reexecutar no Colab:

```bash
bash scripts/colab_train_and_score.sh
```

Para regerar o Notebook executado, a Apresentação `.pdf` e o pacote `.zip` localmente a partir dos artefatos `.joblib`:

```bash
.venv/bin/python scripts/build_notebook.py
.venv/bin/python scripts/build_presentation_and_zip.py
```

---

## Testes Automatizados

```bash
.venv/bin/pytest services/ml-inference-service/test_inference.py
cd frontend && npm test && npm run build
```
