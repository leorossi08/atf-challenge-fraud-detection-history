# Avaliação Comparativa de Modelos — Case Prevenção a Fraudes (Artefact)

Este documento apresenta a avaliação técnica e de negócio dos **8 modelos** treinados no Google Colab High-RAM (`colab-cli`) sobre o histórico de **523.525 transações de 2025** (`20.485` fraudes — `3,91%`), detalhando:
1. O protocolo rigoroso de validação (sem vazamento de dados).
2. A tabela comparativa consolidada.
3. A **escada evolutiva de ganhos** de cada modelo sobre o modelo imediatamente inferior.
4. O motivo técnico e operacional pelo qual escolhemos o **LightGBM** como modelo campeão em produção (e por que descartamos cada um dos outros 7 concorrentes).

---

## 1. Protocolo de Validação e Critérios de Decisão

Para garantir que a escolha do modelo reflita o comportamento real em produção (especialmente ao prever um mês futuro como **Janeiro/2026**), todos os 8 modelos foram avaliados nos **mesmos splits fixos** (`seed=2026`) com **Strict Featurization Ordering** (pré-processamento ajustado exclusivamente no treino):

1. **Validação Cruzada Estratificada (5-Fold CV)** sobre `418.820` transações de desenvolvimento (mede estabilidade e variância entre folds).
2. **Holdout Intocado (20% = `104.705` transações, `4.097` fraudes reais)** com **Intervalos de Confiança Bootstrap 95%** (200 reamostragens).
3. **Validação Cronológica (Out-of-Time):** treino em **Janeiro–Outubro/2025 (`436.310` linhas)** e teste estritamente futuro em **Novembro–Dezembro/2025 (`87.215` linhas)** — onde ocorre o pico sazonal de E-commerce em dezembro. Essa é a métrica mais fiel ao cenário real de prever **Janeiro/2026**.
4. **Calibração e Trade-offs Operacionais:** Brier Score, Expected Calibration Error (ECE), tempo de treino, tamanho do artefato `.joblib` e latência `p50`/`p95` por transação (requisito crítico para a fila Kafka + FastAPI em tempo real).

---

## 2. Tabela Consolidada dos 8 Modelos

| # | Modelo | CV PR-AUC (5-Fold) | Holdout PR-AUC [95% CI] | **Chrono PR-AUC (Nov–Dez)** | **Chrono F1 @0.50** | Holdout ROC-AUC | Brier (Holdout / Chrono) | Holdout F1 @0.50 | Holdout F1 @Ótimo | Latência p50 | Tamanho `.joblib` |
| :-: | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | **Naive Baseline** (`Dummy`) | `0.0391 ± 0.0000` | `0.0391 [0.038, 0.040]` | `0.0456` | `0.0000` | `0.5000` | `0.03760 / 0.04360` | `0.0000` | `0.0000` | `4.76 ms` | `6.6 KB` |
| 2 | **Logistic Regression** | `0.6879 ± 0.0037` | `0.6954 [0.683, 0.711]` | `0.6614` | `0.5673` | `0.9856` | `0.01837 / 0.02364` | `0.6237` | `0.6527` | `5.25 ms` | `8.1 KB` |
| 3 | **Random Forest** | `0.6854 ± 0.0043` | `0.6921 [0.678, 0.708]` | `0.6916` | `0.6030` | `0.9855` | `0.01842 / 0.02128` | `0.6065` | `0.6552` | `55.29 ms` | `11.6 MB` |
| 4 | **HistGradientBoosting** | `0.6879 ± 0.0047` | `0.6918 [0.678, 0.707]` | `0.6934` | `0.6045` | `0.9856` | `0.01838 / 0.02117` | `0.6189` | `0.6560` | `6.63 ms` | `525.8 KB` |
| 5 | **XGBoost (Regularizado)** | `0.6889 ± 0.0053` | `0.6942 [0.680, 0.710]` | `0.6928` | `0.6109` | `0.9857` | `0.01833 / 0.02115` | `0.6262` | `0.6569` | `5.47 ms` | `536.3 KB` |
| 6 | **CatBoost** | `0.6890 ± 0.0045` | `0.6928 [0.678, 0.709]` | `0.6984` | `0.6131` | `0.9856` | `0.01838 / 0.02097` | `0.6204` | `0.6571` | `4.89 ms` | `320.7 KB` |
| 7 | **Soft-Voting Ensemble** | `0.6891 ± 0.0047` | `0.6949 [0.680, 0.711]` | `0.6983` | `0.6129` | `0.9857` | `0.01833 / 0.02095` | `0.6254` | `0.6584` | `18.70 ms` | `1.4 MB` |
| 8 | **LightGBM ★ (Campeão)** | **`0.6895 ± 0.0042`** | **`0.6947 [0.680, 0.711]`** | **`0.7012`** | **`0.6141`** | **`0.9857`** | **`0.01833 / 0.02087`** | **`0.6246`** | **`0.6583`** | **`6.10 ms`** | **`554.5 KB`** |

---

## 3. Análise Individual e Escada Evolutiva de Ganhos

Abaixo, avaliamos cada modelo na ordem crescente de sofisticação e capacidade de generalização temporal, destacando **o que cada modelo ganha sobre o anterior** e **por que ele foi ou não escolhido**.

### Nível 0 — `Naive Baseline` (`DummyClassifier(strategy="prior")`)
- **Função:** Piso mínimo estatístico (prevê sempre a probabilidade a priori da classe, `3,91%`).
- **Resultados:** `Holdout PR-AUC = 0,0391`, `ROC-AUC = 0,5000`, `Recall = 0%`, `F1 = 0,0000`, `Brier = 0,03760`.
- **Diagnóstico:** Atinge `96,09%` de acurácia ingênua sem detectar **nenhuma** das `4.097` fraudes do holdout (`TP = 0`, `FN = 4.097`). Serve exclusivamente para provar o desbalanceamento severo e estabelecer a linha de base.

---

### Nível 1 — `Logistic Regression` (Baseline Linear de ML)
- **Ganho sobre o Naive Baseline:**
  - **PR-AUC (Holdout):** `0,0391 → 0,6954` (**+0,6563** / **17,8x** acima do piso).
  - **ROC-AUC:** `0,5000 → 0,9856` (**+0,4856**).
  - **Brier Score:** reduzido pela metade (`0,03760 → 0,01837`).
  - **Detecção Real:** passa de `0` para `2.272` fraudes capturadas no holdout (`Precision = 71,24%`, `Recall = 55,46%`).
- **Por que NÃO foi escolhido (armadilha crítica descoberta na validação temporal):**
  - Apesar de parecer o melhor no Holdout aleatório (`0,6954`), a Regressão Logística **colapsa na validação cronológica (Nov–Dez)**: cai para **`Chrono PR-AUC = 0,6614`** e **`Chrono Recall = 47,23%`** (`Chrono F1 = 0,5673`, `Chrono Brier = 0,02364`).
  - **Motivo:** por ser um modelo estritamente aditivo/linear, ela depende de coeficientes fixos nas features de domínio e não modela bem mudanças de distribuição não-lineares no tempo (como a curva em sino de `valor_transacao` combinada com o regime sazonal de dezembro). Escolher a Regressão Logística apenas pelo Holdout aleatório teria sido um erro clássico de modelagem.

---

### Nível 2 — `Random Forest` (Bagging de Árvores Regularizado)
- **Ganho sobre a Logistic Regression:**
  - **Salto expressivo em Validação Cronológica:** `Chrono PR-AUC` salta de `0,6614 → 0,6916` (**+3,02 p.p.**) e `Chrono F1` sobe de `0,5673 → 0,6030` (**+3,57 p.p.**), provando que árvores de decisão capturam não-linearidades de valor e interações que o modelo linear perde no tempo.
  - **Menor Taxa de Falsos Positivos no Holdout @0.50:** `FPR = 0,82%` (`Precision = 72,26%`).
- **Por que NÃO foi escolhido:**
  - **Pior equilíbrio Precision/Recall no threshold padrão (`F1 @0.50 = 0,6065`, `Recall = 52,26%`)** por ser excessivamente conservador em árvores independentes (bagging não corrige erros residuais).
  - **Custo operacional proibitivo para tempo real:** artefato de **`11,6 MB`** (~21x maior que LightGBM) e latência **`p50 = 55,29 ms`** (**9x mais lento** que LightGBM/XGBoost/CatBoost), incompatível com inferência de alta vazão via Kafka.

---

### Nível 3 — `HistGradientBoostingClassifier` (Boosting Nativo do scikit-learn)
- **Ganho sobre o Random Forest:**
  - **Boosting vs. Bagging:** ao corrigir iterativamente os resíduos dos erros anteriores, eleva `Holdout F1 @0.50` de `0,6065 → 0,6189` (**+1,24 p.p.**), `Chrono PR-AUC` de `0,6916 → 0,6934` (**+0,18 p.p.**) e melhora a calibração (`ECE = 0,00077`, melhor ECE do benchmark).
  - **Eficiência drástica:** reduz o tamanho do modelo em **22x** (`11,6 MB → 525,8 KB`) e a latência em **8,3x** (`55,29 ms → 6,63 ms`).
- **Por que NÃO foi escolhido:**
  - Fica ligeiramente atrás dos 3 grandes boosters dedicados (XGBoost, CatBoost e LightGBM) em `CV PR-AUC` (`0,6879`), `Holdout PR-AUC` (`0,6918`), `Chrono PR-AUC` (`0,6934`) e `Chrono F1` (`0,6045`), sem oferecer vantagem de latência sobre eles.

---

### Nível 4 — `XGBoost` (Regularizado: `max_depth=5`, `min_child_weight=15`, `L1/L2`)
- **Ganho sobre o HistGradientBoosting:**
  - **Salto em PR-AUC e F1:** `Holdout PR-AUC` sobe de `0,6918 → 0,6942` (**+0,24 p.p.**), `Holdout ROC-AUC` atinge o topo (`0,9857`), `Holdout F1 @0.50` atinge o maior valor absoluto (`0,6262`, capturando `2.298` fraudes no holdout) e `Chrono F1` sobe de `0,6045 → 0,6109` (**+0,64 p.p.**).
  - **Calibração superior:** `Brier Score` cai para `0,01833` (empate no melhor valor do benchmark).
  - **Mais rápido:** `p50 = 5,47 ms` (vs. `6,63 ms`).
- **Por que NÃO foi escolhido como 1º lugar (ficou como excelente vice-campeão técnico):**
  - Na validação cronológica (`Nov–Dez`), o XGBoost (`Chrono PR-AUC = 0,6928`, `Chrono Brier = 0,02115`) foi superado pelo CatBoost (`0,6984`) e pelo LightGBM (`0,7012`), indicando leve sensibilidade maior à mudança sazonal de dezembro.

---

### Nível 5 — `CatBoost` (Ordered Boosting, `depth=5`, `l2_leaf_reg=5.0`)
- **Ganho sobre o XGBoost:**
  - **Generalização Temporal Superior:** o *ordered boosting* (que combate *prediction shift*) elevou o `Chrono PR-AUC` de `0,6928 → 0,6984` (**+0,56 p.p.**), `Chrono F1` de `0,6109 → 0,6131` e `Chrono Brier` de `0,02115 → 0,02097`.
  - **Melhor eficiência de inferência entre os boosters:** menor artefato de árvore (`320,7 KB`) e menor latência `p50` (`4,89 ms`, `p95 = 5,37 ms`).
- **Por que NÃO foi escolhido como campeão:**
  - Tempo de treino **10x maior** que o LightGBM (`32,19 s` vs. `3,29 s`), `Holdout PR-AUC` ligeiramente menor (`0,6928` vs. `0,6947`) e ainda superado pelo LightGBM em todas as métricas cronológicas (`0,6984` vs. `0,7012`).

---

### Nível 6 — `Soft-Voting Ensemble` (`CatBoost + LightGBM + XGBoost`)
- **Ganho sobre os modelos individuais no Holdout:**
  - Reduz a variância combinando as probabilidades médias dos 3 melhores boosters, alcançando o maior `Holdout PR-AUC` entre modelos baseados em árvores (`0,6949`) e o maior `Holdout F1 @Ótimo` (`0,6584`, com `Recall = 73,93%`).
- **Por que NÃO foi escolhido para produção:**
  - **Custo operacional 3x maior sem ganho real sobre o LightGBM:**
    - Latência `p50 = 18,70 ms` (`p95 = 25,05 ms`) contra `6,10 ms` do LightGBM (**3,1x mais lento**).
    - Artefato de `1,4 MB` (**2,5x maior**) e tempo de treino de `40,81 s` (**12,4x mais lento**).
    - **Pior na validação temporal:** `Chrono PR-AUC = 0,6983` contra **`0,7012`** do LightGBM (a média com XGBoost puxou levemente para baixo a performance em dezembro).
  - Pela regra de parcimônia em produção (*Occam's Razor* operacional), não se justifica triplicar a latência e a complexidade de manutenção para perder `0,0029` em PR-AUC temporal.

---

### Nível 7 (CAMPEÃO ★) — `LightGBM` (Regularizado: `num_leaves=23`, `max_depth=5`, `min_child_samples=60`, `reg_alpha=0.5`, `reg_lambda=3.0`)
- **Por que o LightGBM venceu o benchmark de 8 modelos:**
  1. **Líder Absoluto em Validação Cruzada (5-Fold CV):** maior `CV PR-AUC = 0,6895 ± 0,0042` (menor variância entre todos os modelos de árvore).
  2. **Líder Absoluto em Validação Cronológica (Out-of-Time Nov–Dez):**
     - **`Chrono PR-AUC = 0,7012`** (+3,98 p.p. sobre Logistic Regression, +0,96 p.p. sobre Random Forest, +0,84 p.p. sobre XGBoost, +0,28 p.p. sobre CatBoost e +0,29 p.p. sobre o Ensemble).
     - **`Chrono ROC-AUC = 0,9844`**, **`Chrono F1 = 0,6141`** e **`Chrono Brier = 0,02087`** — 1º lugar isolado em **todas** as métricas de generalização temporal.
  3. **Empate Técnico no Topo do Holdout Intocado (20%):**
     - `Holdout PR-AUC = 0,6947 [0,6801, 0,7106]`, `ROC-AUC = 0,9857`, `Brier Score = 0,01833` e `F1 @Ótimo = 0,6583` (`threshold = 0,3247` com `Precision = 61,77%`, `Recall = 70,47%` e `FPR = 1,78%` — **menor taxa de falsos positivos** no ponto ótimo do que XGBoost, CatBoost e Ensemble, que ficam em `2,06%–2,08%`).
  4. **Prontidão Operacional para Streaming Kafka + FastAPI:**
     - **Treino ultrarrápido:** `3,29 s` em 418k linhas (permite retreinamento diário/semanal com custo mínimo).
     - **Baixa latência:** `6,10 ms` (`p50`) em inferência unitária e artefato enxuto de `554,5 KB`.

---

## 4. Conclusão e Impacto em Janeiro/2026

A convergência dos modelos mais fortes em torno de `PR-AUC ≈ 0,695` e `ROC-AUC ≈ 0,9857` no holdout demonstra que **atingimos o teto Bayesiano (estatístico) do conjunto de dados** — ou seja, o ruído residual dentro dos 4 regimes espaço-temporais é irredutível com as colunas atuais, e ganhos futuros virão de **novas fontes de dados em tempo real** (como contadores de velocidade por cliente/dispositivo em janela deslizante de 5–15 min via Feature Store Redis/Flink), e não de arquiteturas mais complexas.

Com o **LightGBM campeão** implantado no serviço FastAPI (`FRAUD_MODEL=lightgbm`) e conectado ao Kafka:
- **Janeiro/2026 (`44.451` transações):**
  - **Bloqueio Automático (`p >= 0,50`):** `1.326` transações sinalizadas (`2,98%`), protegendo **R$ 40.455,61** com `FPR < 1%`.
  - **Camada Step-Up / 2FA (`0,325 <= p < 0,50`):** `+569` transações verificadas (total de `1.895` sob proteção, **R$ 56.780,21**), mantendo **`40.286` transações (`90,6%`) aprovadas instantaneamente** no tier `BAIXO` sem atrito ao cliente legítimo.
