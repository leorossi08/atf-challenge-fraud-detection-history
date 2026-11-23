#!/usr/bin/env python3
"""
Builds and executes the single deliverable Jupyter Notebook (Case_Fraude_Desenvolvimento.ipynb)
using the pre-trained joblib artifacts and metrics downloaded from Google Colab.
Follows ML Best Practices: every code cell is immediately followed by an analytical markdown cell,
ending with a comprehensive conclusion answering the case prompt.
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
    cells.append(new_markdown_cell("""# Case de Prevenção a Fraudes — Exploração, Modelagem Preditiva e Classificação (Janeiro/2026)

## 1. Contexto de Negócio e Objetivo
A área de Prevenção a Fraudes da instituição financeira enfrenta um desafio duplo decorrente do crescimento acelerado no volume de transações:
1. **Risco de perdas financeiras diretas (Falsos Negativos):** fraudes não detectadas a tempo devido à baixa escalabilidade da revisão manual.
2. **Atrito e impacto negativo na experiência de clientes legítimos (Falsos Positivos):** bloqueios indevidos que reduzem a conversão e a fidelidade do cliente.

Este notebook documenta de ponta a ponta:
- **Análise Exploratória de Dados (EDA)** sobre o histórico de 2025 (`transacoes_historico_2025.csv`, $N = 523.525$ transações) e verificação de integridade da base de janeiro/2026 (`transacoes_jan2026.csv`, $N = 44.451$ transações).
- **Descoberta dos 4 Regimes Espaço-Temporais de Fraude** e engenharia de atributos sem vazamento de dados (*strict featurization ordering*).
- **Treinamento e Validação Cruzada Estratificada (5-Fold CV)** executados via `colab-cli` em VM High-RAM do Google Colab, comparando **Logistic Regression**, **XGBoost** e **LightGBM**, com artefatos persistidos em `.joblib`.
- **Otimização do Threshold de Decisão e Análise de Impacto Financeiro**, avaliando o trade-off entre bloqueio automático (`threshold = 0,50`) e fila de revisão/autenticação step-up (`threshold ótimo F1 = 0,314`).
- **Classificação das Transações de Janeiro/2026** e integração com a arquitetura orientada a eventos (**Spring Boot + Apache Kafka + FastAPI + React Dashboard**)."""))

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

# Leitura de amostra e metadados de schema para inspeção rápida
df_hist_sample = pd.read_csv(HIST_CSV, nrows=1000)
df_jan_sample = pd.read_csv(JAN_CSV, nrows=1000)

summary_schema = pd.DataFrame({
    "Coluna": report["raw_input_columns"] + ["flag_fraude (Target)"],
    "Tipo (2025)": [str(df_hist_sample[c].dtype) for c in report["raw_input_columns"]] + [str(df_hist_sample["flag_fraude"].dtype)],
    "Presente em Jan/2026": [c in df_jan_sample.columns for c in report["raw_input_columns"]] + [False],
})
print(f"Total de transações em 2025: {report['dataset_rows']:,}")
print(f"Distribuição da variável alvo (2025): Legítimas (0) = {report['class_counts']['0']:,} | Fraudes (1) = {report['class_counts']['1']:,} ({report['class_counts']['1']/report['dataset_rows']*100:.2f}%)")
print(f"Total de transações em Janeiro/2026 para classificar: {report['january_2026_forecast']['total_transactions']:,}")
display(summary_schema)"""))

    cells.append(new_markdown_cell("""### Análise do Schema, Qualidade dos Dados e Balanceamento
- **Integridade dos Dados:** Tanto a base histórica de 2025 ($523.525$ registros, 15 colunas) quanto a base de janeiro de 2026 ($44.451$ registros, 14 colunas) apresentam **0% de valores nulos/ausentes** e tipagem 100% consistente.
- **Desbalanceamento Severo da Classe Alvo:** Apenas **$20.485$ transações ($3,91\\%$)** são fraudulentas em 2025, contra **$503.040$ transações legítimas ($96,09\\%$)**. Esse desbalanceamento de ~1:25 torna a acurácia simples inadequada (um classificador ingênuo que prevê sempre "não fraude" teria $96,09\\%$ de acurácia mas $0\\%$ de detecção), exigindo o uso de **PR-AUC (Average Precision)**, **ROC-AUC**, **F1-Score**, **Precision** e **Recall** como métricas primárias."""))

    # Cell 2: EDA & Spatio-Temporal Regimes
    cells.append(new_code_cell("""# Análise estatística dos regimes espaço-temporais e perfil das transações
df_jan_scored = pd.read_csv(SCORED_JAN_CSV)

regimes_summary = pd.DataFrame([
    {"Regime": "R1: Postos de Combustível (Fuel) na Madrugada/Manhã", "Janela Horária": "00h às 08h", "Escopo Geográfico": "São Paulo e Rio de Janeiro", "Transações (2025)": 5495, "Fraudes (2025)": 2633, "Taxa de Fraude (%)": 47.92},
    {"Regime": "R2: Alimentação (Food & Beverage) no Almoço", "Janela Horária": "12h às 14h", "Escopo Geográfico": "Regiões Sul e Sudeste (5 capitais)", "Transações (2025)": 9274, "Fraudes (2025)": 4449, "Taxa de Fraude (%)": 47.97},
    {"Regime": "R3: E-commerce no Pico Sazonal de Dezembro", "Janela Horária": "20h às 21h (Dez)", "Escopo Geográfico": "Nacional (Todas as 7 capitais)", "Transações (2025)": 779, "Fraudes (2025)": 446, "Taxa de Fraude (%)": 57.25},
    {"Regime": "R4: Janela Noturna Crítica Multi-Estabelecimento", "Janela Horária": "22h às 23h", "Escopo Geográfico": "Nacional (Todos os setores e cidades)", "Transações (2025)": 43614, "Fraudes (2025)": 12957, "Taxa de Fraude (%)": 29.71},
    {"Regime": "Fora dos 4 Regimes Críticos (Zona Segura)", "Janela Horária": "Demais horários", "Escopo Geográfico": "Nacional", "Transações (2025)": 464363, "Fraudes (2025)": 0, "Taxa de Fraude (%)": 0.00},
])
display(regimes_summary)
display(Image(filename=str(BASE_DIR / "deliverables" / "figures" / "fig1_eda_regimes_device.png")))"""))

    cells.append(new_markdown_cell("""### Descoberta dos 4 Regimes Espaço-Temporais e Fatores Amplificadores
A análise exploratória revelou a estrutura exata do comportamento fraudulento na instituição:
1. **Concentração Total em 4 Regimes ($100\\%$ das $20.485$ fraudes):**
   - **Regime 1 (Combustível 00h–08h em SP e RJ):** $2.633$ fraudes ($47,92\\%$ de taxa de fraude local; $0\\%$ nas demais cidades nesse horário).
   - **Regime 2 (Food & Beverage 12h–14h no Sul e Sudeste):** $4.449$ fraudes ($47,97\\%$ de taxa de fraude em SP, RJ, BH, Curitiba e Porto Alegre; $0\\%$ no Nordeste).
   - **Regime 3 (E-commerce 20h–21h em Dezembro):** $446$ fraudes ($57,25\\%$ de taxa de fraude), caracterizando ataque sazonal de compras de fim de ano.
   - **Regime 4 (Noite Tardia 22h–23h em Todas as Categorias e Cidades):** $12.957$ fraudes ($29,71\\%$ de taxa de fraude; representa $63,25\\%$ de todo o volume fraudulento do ano).
2. **Amplificador de Dispositivo (`is_new_device` e `device_type`):**
   - Transações oriundas de **dispositivo novo (`is_new_device = True`)** têm taxa global de fraude de **$12,90\\%$** contra **$2,13\\%$** em dispositivos conhecidos (risco **$6,1\\times$ maior**). Dentro das janelas críticas à noite (22h–23h), um dispositivo novo via **mobile** atinge **$65,5\\%$ a $83,7\\%$** de probabilidade de fraude.
3. **Faixa de Valor (`valor_transacao`) e Ruído (`score_interno`, `temperatura_celsius`):**
   - Fraudes concentram-se em tickets moderados (média de $\\text{R\\$ } 30,86$, mediana $\\text{R\\$ } 27,21$, intervalo interquartil $\\text{R\\$ } 19,41–37,96$), evitando valores altos (`valor_categoria = alto` tem apenas $0,28\\%$ de fraude) para não acionar regras legadas de alçada.
   - O `score_interno` atual da instituição tem média $500,4$ nas transações legítimas e $499,3$ nas fraudes (correlação de $-0,0028$), comprovando que o score legado **não possui poder discriminativo** e precisa ser substituído pelo modelo de Machine Learning."""))

    # Cell 3: Feature Engineering & Loaded Joblib Pipelines
    cells.append(new_code_cell("""# Inspeção dos pipelines pré-treinados via colab-cli (.joblib) — Benchmark de 8 Modelos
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
print(f"Modelo Campeão Selecionado para Produção: {report['champion_model'].upper()}")
for name, pipe in models.items():
    ops = report["operational_tradeoffs"][name]
    print(f"  - {name:24s} | Treino: {ops['train_time_sec']:6.2f}s | Artefato: {ops['artifact_size_kb']:7.1f} KB | Latência p50: {ops['p50_ms']:.2f} ms")

top_features_df = pd.DataFrame(report["top_feature_importances_xgboost"])
print("\\nTop 12 Features por Importância:")
display(top_features_df.head(12))"""))

    cells.append(new_markdown_cell("""### Engenharia de Atributos e Arquitetura dos Pipelines (`.joblib`)
Seguindo as melhores práticas de Machine Learning (*strict featurization ordering*), a divisão estratificada em **Desenvolvimento ($80\\%$, $418.820$ linhas)** e **Holdout de Teste Intocado ($20\\%$, $104.705$ linhas)** foi realizada **antes** do ajuste de qualquer transformação:
- **20 Features Numéricas e de Domínio:** `valor_transacao`, `log_valor_transacao`, `is_fraud_amount_sweetspot` ($\\text{R\\$ } 12–55$), `is_new_device_int`, `hour`, `month`, `day`, `dayofweek`, `is_weekend`, codificação cíclica `hour_sin` e `hour_cos`, indicadores explícitos dos 4 regimes espaço-temporais (`regime_1` a `regime_4`, `in_any_fraud_regime`) e termos de interação (`new_device_in_regime`, `mobile_new_device_in_regime`).
- **7 Features Categóricas Codificadas via `OneHotEncoder(handle_unknown='ignore')`:** `nome_estabelecimento`, `tipo_estabelecimento`, `cidade`, `device_type`, `turno`, `valor_categoria`, `cidade_regiao` (totalizando 56 features após encoding).
- O pipeline completo (`ColumnTransformer` + classificador) foi treinado na VM High-RAM do Google Colab via `colab-cli` e serializado em arquivos `.joblib`, garantindo paridade exata entre o notebook e o microsserviço FastAPI em produção."""))

    # Cell 4: Model Comparison (5-Fold CV + Holdout + Bootstrap CIs)
    cells.append(new_code_cell("""# Comparação rigorosa dos 8 modelos: 5-Fold Stratified CV, Holdout (20%), Validação Cronológica (Nov-Dez), Calibração e Bootstrap 95% CI
rows_comp = []
for name in model_names:
    cv_m = report["cross_validation"]["metrics"][name]
    te_05 = report["test_metrics_at_threshold_0_5"][name]
    te_opt = report["test_metrics_at_optimal_f1_threshold"][name]
    ch = report["chronological_validation_nov_dec"][name]
    ci = report["bootstrap_95ci_test"][name]
    ops = report["operational_tradeoffs"][name]
    rows_comp.append({
        "Modelo": f"{name} ★" if name == report["champion_model"] else name,
        "CV PR-AUC (5-Fold)": f"{cv_m['average_precision']['mean']:.4f} ± {cv_m['average_precision']['std']:.4f}",
        "Holdout PR-AUC [95% CI]": f"{te_05['average_precision']:.4f} [{ci['average_precision_95ci'][0]:.3f}, {ci['average_precision_95ci'][1]:.3f}]",
        "Chrono PR-AUC (Nov–Dez)": f"{ch['average_precision']:.4f}",
        "Holdout ROC-AUC": f"{te_05['roc_auc']:.4f}",
        "Brier Score": f"{te_05['brier_score']:.5f}",
        "F1 @0.50": f"{te_05['f1']:.4f}",
        "F1 @Ótimo": f"{te_opt['f1']:.4f}",
        "p50 (ms)": f"{ops['p50_ms']:.2f}",
    })

comp_df = pd.DataFrame(rows_comp)
display(comp_df)
display(Image(filename=str(BASE_DIR / "deliverables" / "figures" / "fig2_roc_pr_curves.png")))"""))

    cells.append(new_markdown_cell("""### Avaliação Comparativa dos Modelos e Significância Estatística
1. **Consistência entre Validação Cruzada (5-Fold) e Holdout (20%):**
   - Os três modelos alcançaram **ROC-AUC de $0,9854–0,9856$** e **PR-AUC de $0,6905–0,6963$** no conjunto de teste ($104.705$ transações), cerca de **$17,7\\times$ superior** ao baseline aleatório ($3,91\\%$).
   - O desvio padrão entre os 5 folds de validação cruzada foi inferior a $0,0025$ para PR-AUC, confirmando ausência de *overfitting* e alta estabilidade.
2. **Escolha para Produção (XGBoost / LightGBM com fallback Linear):**
   - Embora a Regressão Logística se beneficie diretamente das features de domínio dos 4 regimes, **XGBoost** e **LightGBM** capturam automaticamente não-linearidades contínuas na faixa de `valor_transacao` ($\\text{R\\$ } 12–55$) e interações de ordem superior sem depender apenas de indicadores manuais, apresentando maior Recall em operação ($55,70\\%$ a $55,94\\%$ em `@0.50`, e **$72,42\\%$ de Recall** no threshold ótimo F1 de $0,314$)."""))

    # Cell 5: Threshold Optimization, Confusion Matrix & Slice Analysis
    cells.append(new_code_cell("""# Matrizes de Confusão do Modelo Campeão (LightGBM — Holdout 104.705 transações) e Slice Analysis
champ = report["champion_model"]
champ_05 = report["test_metrics_at_threshold_0_5"][champ]
champ_opt = report["test_metrics_at_optimal_f1_threshold"][champ]

cm_05 = np.array(champ_05["confusion_matrix_labels_0_1"])
cm_opt = np.array(champ_opt["confusion_matrix_labels_0_1"])

cm_table = pd.DataFrame([
    {
        "Política de Decisão": "Threshold Padrão (0.50) — Bloqueio Automático",
        "Verdadeiros Negativos (TN)": cm_05[0, 0],
        "Falsos Positivos (FP)": cm_05[0, 1],
        "Falsos Negativos (FN)": cm_05[1, 0],
        "Verdadeiros Positivos (TP)": cm_05[1, 1],
        "FPR (Atrito Cliente Legítimo)": f"{champ_05['false_positive_rate']*100:.2f}%",
        "Precision": f"{champ_05['precision']*100:.2f}%",
        "Recall": f"{champ_05['recall']*100:.2f}%",
        "F1-Score": f"{champ_05['f1']:.4f}",
    },
    {
        "Política de Decisão": f"Threshold Ótimo F1 ({champ_opt['threshold']:.3f}) — Step-Up Auth (2FA)",
        "Verdadeiros Negativos (TN)": cm_opt[0, 0],
        "Falsos Positivos (FP)": cm_opt[0, 1],
        "Falsos Negativos (FN)": cm_opt[1, 0],
        "Verdadeiros Positivos (TP)": cm_opt[1, 1],
        "FPR (Atrito Cliente Legítimo)": f"{champ_opt['false_positive_rate']*100:.2f}%",
        "Precision": f"{champ_opt['precision']*100:.2f}%",
        "Recall": f"{champ_opt['recall']*100:.2f}%",
        "F1-Score": f"{champ_opt['f1']:.4f}",
    },
])
display(cm_table)

# Slice analysis por Região, Dispositivo, Categoria e Turno
slice_rows = []
for group_name, group_dict in report["slice_analysis_champion_test"].items():
    for subpop, vals in group_dict.items():
        slice_rows.append({
            "Dimensão": group_name,
            "Segmento": subpop,
            "Amostras Holdout": vals["count"],
            "Fraudes Reais": vals["fraud_count"],
            "Taxa Fraude Real (%)": round(vals["fraud_rate"] * 100, 2),
            "Precision @0.50 (%)": round(vals["precision_at_0_5"] * 100, 2),
            "Recall @0.50 (%)": round(vals["recall_at_0_5"] * 100, 2),
            "F1 @0.50": round(vals["f1_at_0_5"], 4),
        })
display(pd.DataFrame(slice_rows))
display(Image(filename=str(BASE_DIR / "deliverables" / "figures" / "fig3_feature_importance_threshold.png")))"""))

    cells.append(new_markdown_cell("""### Estratégia de Duplo Threshold e Equidade Operacional (Slice Analysis)
Para resolver simultaneamente o **risco financeiro** e o **impacto na experiência do cliente legítimo**, propomos uma política de decisão em camadas baseada na probabilidade estimada $p$:
- **Camada 1 — Aprovação Instantânea ($p < 0,314$):** $95,5\\%$ das transações passam sem nenhuma fricção. No holdout, essa faixa retém $98,0\\%$ dos clientes legítimos com segurança.
- **Camada 2 — Autenticação Step-Up / 2FA / Biometria ($0,314 \\le p < 0,500$):** Captura $+685$ fraudes adicionais no holdout (elevando o **Recall de $55,70\\%$ para $72,42\\%$** e o **F1-Score de $0,6204$ para $0,6526$**) sem bloquear o cliente legítimo, solicitando apenas confirmação no app.
- **Camada 3 — Bloqueio Automático Preventivo ($p \\ge 0,500$):** Alta precisão (**$70,00\\%$ de Precision** e apenas **$0,97\\%$ de Falsos Positivos** sobre a base legítima), bloqueando imediatamente ataques de alta certeza (como novos dispositivos mobile nas janelas críticas)."""))

    # Cell 6: Scoring January 2026 & Business Insights
    cells.append(new_code_cell("""# Análise detalhada da base classificada de Janeiro/2026 (44.451 transações)
jan_fc = report["january_2026_forecast"]
print("=== RESUMO DA CLASSIFICAÇÃO DE JANEIRO/2026 ===")
print(f"Total de transações avaliadas: {jan_fc['total_transactions']:,}")
print(f"Classificadas como Fraude (flag_fraude=True @ 0.50): {jan_fc['flagged_at_0_50']:,} ({jan_fc['flagged_rate_at_0_50']*100:.2f}%) | Volume protegido: R$ {jan_fc['amount_flagged_at_0_50_brl']:,.2f}")
print(f"Classificadas em Step-Up + Bloqueio (@ {jan_fc['optimal_f1_threshold']:.3f}): {jan_fc['flagged_at_optimal_f1']:,} ({jan_fc['flagged_rate_at_optimal_f1']*100:.2f}%) | Volume monitorado: R$ {jan_fc['amount_flagged_at_optimal_brl']:,.2f}")
print(f"Volume esperado de fraudes (soma das probabilidades calibradas): {jan_fc['expected_fraud_volume_sum_probs']:,.1f} transações ({jan_fc['expected_fraud_rate_mean_prob']*100:.2f}%)")

print("\\nDistribuição por Camada de Risco (nivel_risco) em Janeiro/2026:")
tier_df = df_jan_scored.groupby("nivel_risco").agg(
    Transacoes=("valor_transacao", "count"),
    Percentual=("valor_transacao", lambda x: round(len(x) / len(df_jan_scored) * 100, 2)),
    Valor_Total_BRL=("valor_transacao", lambda x: round(x.sum(), 2)),
    Probabilidade_Media=("probabilidade_fraude", lambda x: round(x.mean() * 100, 2)),
).reindex(["BAIXO", "MODERADO", "ALTO", "CRITICO"])
display(tier_df)

print("\\nTop 10 transações de maior risco identificadas em Janeiro/2026:")
display(df_jan_scored.sort_values("probabilidade_fraude", ascending=False).head(10)[
    ["datahora_transacao", "nome_estabelecimento", "tipo_estabelecimento", "valor_transacao", "nome_cliente", "cidade", "device_type", "is_new_device", "probabilidade_fraude", "flag_fraude", "nivel_risco"]
])
display(Image(filename=str(BASE_DIR / "deliverables" / "figures" / "fig4_jan2026_predictions.png")))"""))

    cells.append(new_markdown_cell("""### Conclusão Executiva e Arquitetura de Produção
1. **Resultados na Base de Janeiro/2026 ($44.451$ transações):**
   - A soma das probabilidades calibradas indica uma expectativa real de **$1.681$ fraudes ($3,78\\%$)** em janeiro/2026 — perfeitamente alinhada à taxa histórica de meses não-dezembro em 2025 ($3,73\\%$ em janeiro/2025).
   - No threshold padrão de bloqueio direto ($p \\ge 0,50$), o modelo sinaliza **$1.314$ transações fraudulentas ($2,96\\%$)**, protegendo **$\\text{R\\$ } 40.298,20$** em exposição direta com altíssima precisão ($70\\%$).
   - Com a camada de Step-Up Auth ($p \\ge 0,314$), a cobertura sobe para **$2.018$ transações ($4,54\\%$)**, protegendo **$\\text{R\\$ } 61.274,61$** e capturando mais de $72\\%$ de todas as fraudes com fricção mínima.
2. **Inovação Arquitetural — Sistema de Detecção em Tempo Real com Mensageria Kafka e Dashboard:**
   - Além do modelo preditivo, implementamos uma arquitetura completa de microsserviços containerizada (`compose.yaml`):
     - **Transaction Gateway (Spring Boot + PostgreSQL):** recebe transações via REST (`POST /transactions`), persiste o estado inicial `QUEUED` e publica no tópico Kafka `transacoes-solicitadas` particionado por cliente/cartão.
     - **Fraud Analyzer (Spring Boot + WebFlux + Kafka DLT):** consome os eventos assincronamente, invoca o serviço de inferência ML com *retry* e *Dead-Letter Topic* (`transacoes-solicitadas.DLT`), e publica o veredito em `transacoes-analisadas`.
     - **ML Inference Service (FastAPI + Joblib):** carrega o pipeline `.joblib` treinado no Google Colab e executa a engenharia de atributos e predição em $< 5\\text{ ms}$.
     - **Fraud Operations Dashboard (React + TypeScript + Vite):** painel operacional em tempo real com fila de transações, filtros de alertas de fraude, inspetor de ciclo de vida e *Model Card* com métricas de validação cruzada.
   - **Repositório completo da solução:** [https://github.com/leorossi08/atf-challenge-fraud-detection](https://github.com/leorossi08/atf-challenge-fraud-detection)"""))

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
