#!/usr/bin/env python3
"""
Generates a modern 8-slide widescreen (16:9) Executive Presentation PDF for the Artefact (ATF)
Fraud Detection Case:
- Modern geometric typography via embedded NotoSansDisplay & NotoSans TrueType fonts
- Full dark Midnight Navy (#0D1634) executive cover slide with geometric Artefact data-grid accents
- Subtle geometric consulting backgrounds, layered drop shadows, rounded KPI pills, and high-contrast tables
- Embeds the freshly rendered Artefact-branded 240-DPI matplotlib figures
- Repackages the official deliverable .zip archive.
"""
import json
import zipfile
from pathlib import Path

from reportlab.lib import colors
from reportlab.lib.pagesizes import landscape
from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
from reportlab.lib.units import inch
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont
from reportlab.pdfgen import canvas
from reportlab.platypus import Paragraph, Table, TableStyle

BASE_DIR = Path(__file__).resolve().parents[1]
DELIVERABLES_DIR = BASE_DIR / "deliverables"
FIGURES_DIR = DELIVERABLES_DIR / "figures"
METRICS_PATH = BASE_DIR / "models" / "fraud_models_cv.metrics.json"
PDF_PATH = DELIVERABLES_DIR / "Apresentacao_Case_Fraude_Jan2026.pdf"
ZIP_PATH = BASE_DIR / "Entrega_Case_Fraude_Jan2026.zip"
ZIP_DELIVERABLE_COPY = DELIVERABLES_DIR / "Entrega_Case_Fraude_Jan2026.zip"

SLIDE_W = 13.333 * inch
SLIDE_H = 7.5 * inch

# Artefact Brand Palette
NAVY = colors.HexColor("#0D1634")
NAVY_MID = colors.HexColor("#162350")
ROYAL = colors.HexColor("#001994")
ELECTRIC = colors.HexColor("#0046E1")
CYAN = colors.HexColor("#1890D7")
MAGENTA = colors.HexColor("#FF0066")
SOFT_PINK = colors.HexColor("#FFF0F6")
ICE_BLUE = colors.HexColor("#EEF3FF")
CANVAS_BG = colors.HexColor("#F3F6FC")
PAPER = colors.HexColor("#FFFFFF")
INK = colors.HexColor("#0F172A")
MUTED = colors.HexColor("#52607D")
BORDER = colors.HexColor("#DCE4F4")
SHADOW = colors.HexColor("#DFE6F5")

# Register modern Noto Sans / Noto Sans Display fonts
FONT_REG = "NotoSans"
FONT_MED = "NotoSansMed"
FONT_SEMI = "NotoSansSemi"
FONT_BOLD = "NotoSansBold"
FONT_DISP = "NotoDisplayBold"
FONT_DISP_BLACK = "NotoDisplayBlack"


def register_fonts():
    font_map = {
        FONT_REG: "/usr/share/fonts/truetype/noto/NotoSans-Regular.ttf",
        FONT_MED: "/usr/share/fonts/truetype/noto/NotoSans-Medium.ttf",
        FONT_SEMI: "/usr/share/fonts/truetype/noto/NotoSans-SemiBold.ttf",
        FONT_BOLD: "/usr/share/fonts/truetype/noto/NotoSans-Bold.ttf",
        FONT_DISP: "/usr/share/fonts/truetype/noto/NotoSansDisplay-Bold.ttf",
        FONT_DISP_BLACK: "/usr/share/fonts/truetype/noto/NotoSansDisplay-ExtraBold.ttf",
    }
    for alias, path in font_map.items():
        if Path(path).is_file():
            pdfmetrics.registerFont(TTFont(alias, path))
    pdfmetrics.registerFontFamily(
        FONT_REG,
        normal=FONT_REG,
        bold=FONT_BOLD,
        italic=FONT_REG,
        boldItalic=FONT_BOLD,
    )


def draw_artefact_mark(c: canvas.Canvas, x, y, dark_bg=True, scale=1.0):
    c.saveState()
    c.setFont(FONT_DISP_BLACK, 12.5 * scale)
    c.setFillColor(PAPER if dark_bg else NAVY)
    c.drawString(x, y, "ARTEFACT")
    c.setFillColor(MAGENTA)
    c.roundRect(x + 1.15 * inch * scale, y + 0.01 * inch * scale, 0.10 * inch * scale, 0.10 * inch * scale, 2, stroke=0, fill=1)
    c.setFont(FONT_SEMI, 7.5 * scale)
    c.setFillColor(colors.HexColor("#8FA3D6") if dark_bg else MUTED)
    c.drawString(x + 1.33 * inch * scale, y + 0.02 * inch * scale, "DATA & AI CASE")
    c.restoreState()


def draw_modern_content_bg(c: canvas.Canvas, title: str, kicker: str, page_num: int, total_pages: int = 9):
    # Cool ice-gray background
    c.setFillColor(CANVAS_BG)
    c.rect(0, 0, SLIDE_W, SLIDE_H, stroke=0, fill=1)

    # Subtle modern geometric corner glow / grid accents
    c.saveState()
    c.setFillColor(colors.HexColor("#E7EEFA"))
    c.circle(SLIDE_W - 0.6 * inch, 0.9 * inch, 2.3 * inch, stroke=0, fill=1)
    c.setFillColor(colors.HexColor("#FCECF3"))
    c.circle(0.5 * inch, 0.4 * inch, 1.3 * inch, stroke=0, fill=1)
    # Subtle dot matrix top right below header
    c.setFillColor(colors.HexColor("#D2DCF0"))
    for gx in range(8):
        for gy in range(3):
            c.circle(SLIDE_W - 0.45 * inch - gx * 0.16 * inch, SLIDE_H - 1.18 * inch - gy * 0.16 * inch, 1.1, stroke=0, fill=1)
    c.restoreState()

    # Sleek Dark Navy Header Bar
    c.setFillColor(NAVY)
    c.rect(0, SLIDE_H - 0.96 * inch, SLIDE_W, 0.96 * inch, stroke=0, fill=1)

    # Dynamic Magenta + Electric Blue Gradient-like Accent Line
    c.setFillColor(MAGENTA)
    c.rect(0, SLIDE_H - 0.96 * inch, 0.13 * inch, 0.96 * inch, stroke=0, fill=1)
    c.rect(0, SLIDE_H - 1.00 * inch, 3.4 * inch, 0.04 * inch, stroke=0, fill=1)
    c.setFillColor(ELECTRIC)
    c.rect(3.4 * inch, SLIDE_H - 1.00 * inch, 6.2 * inch, 0.04 * inch, stroke=0, fill=1)
    c.setFillColor(CYAN)
    c.rect(9.6 * inch, SLIDE_H - 1.00 * inch, SLIDE_W - 9.6 * inch, 0.04 * inch, stroke=0, fill=1)

    # Kicker pill
    c.setFillColor(colors.HexColor("#FF4D94"))
    c.setFont(FONT_BOLD, 8.2)
    c.drawString(0.55 * inch, SLIDE_H - 0.34 * inch, kicker.upper())

    # Slide Title in Noto Sans Display
    c.setFillColor(PAPER)
    c.setFont(FONT_DISP, 18.5)
    c.drawString(0.55 * inch, SLIDE_H - 0.70 * inch, title)

    draw_artefact_mark(c, SLIDE_W - 2.65 * inch, SLIDE_H - 0.56 * inch, dark_bg=True)

    # Minimalist Footer
    c.setStrokeColor(BORDER)
    c.setLineWidth(0.8)
    c.line(0.55 * inch, 0.44 * inch, SLIDE_W - 0.55 * inch, 0.44 * inch)
    c.setFillColor(MUTED)
    c.setFont(FONT_REG, 8.2)
    c.drawString(0.55 * inch, 0.21 * inch, "Case Prevenção a Fraudes (Artefact)  ·  Machine Learning, Apache Kafka & Real-Time Operations Dashboard")
    c.setFillColor(NAVY)
    c.setFont(FONT_BOLD, 8.5)
    c.drawRightString(SLIDE_W - 0.55 * inch, 0.21 * inch, f"{page_num:02d} / {total_pages:02d}")


def draw_card(c: canvas.Canvas, x, y, w, h, title=None, bg=PAPER, border_color=BORDER, accent_bar=None):
    # Soft elevation shadow
    c.setFillColor(SHADOW)
    c.roundRect(x + 2, y - 2.5, w, h, 9, stroke=0, fill=1)
    # Main card
    c.setFillColor(bg)
    c.setStrokeColor(border_color)
    c.setLineWidth(0.9)
    c.roundRect(x, y, w, h, 9, stroke=1, fill=1)
    if accent_bar:
        c.setFillColor(accent_bar)
        c.roundRect(x, y + h - 0.065 * inch, w, 0.065 * inch, 3, stroke=0, fill=1)
    if title:
        c.setFillColor(ROYAL)
        c.setFont(FONT_DISP, 11)
        c.drawString(x + 0.20 * inch, y + h - 0.34 * inch, title)


def draw_kpi_box(c: canvas.Canvas, x, y, w, h, label, value, sub, highlight=False):
    draw_card(
        c,
        x,
        y,
        w,
        h,
        bg=SOFT_PINK if highlight else PAPER,
        border_color=MAGENTA if highlight else BORDER,
        accent_bar=MAGENTA if highlight else ELECTRIC,
    )
    c.setFillColor(MUTED)
    c.setFont(FONT_SEMI, 8.4)
    c.drawString(x + 0.20 * inch, y + h - 0.31 * inch, label.upper())

    c.setFillColor(MAGENTA if highlight else NAVY)
    c.setFont(FONT_DISP_BLACK, 22)
    c.drawString(x + 0.20 * inch, y + h - 0.72 * inch, value)

    c.setFillColor(INK)
    c.setFont(FONT_REG, 8.8)
    c.drawString(x + 0.20 * inch, y + 0.18 * inch, sub)


def draw_cover_slide(c: canvas.Canvas, jan: dict):
    # Full Dark Midnight Navy Background
    c.setFillColor(NAVY)
    c.rect(0, 0, SLIDE_W, SLIDE_H, stroke=0, fill=1)

    # Geometric Modern Data-Consulting Background Shapes
    c.saveState()
    c.setFillColor(NAVY_MID)
    c.circle(SLIDE_W - 1.2 * inch, SLIDE_H - 1.5 * inch, 4.2 * inch, stroke=0, fill=1)
    c.setFillColor(colors.HexColor("#1B2B63"))
    c.circle(SLIDE_W - 0.4 * inch, 1.0 * inch, 2.8 * inch, stroke=0, fill=1)

    # Subtle glowing accent lines
    c.setStrokeColor(ELECTRIC)
    c.setLineWidth(1.5)
    c.line(0, 0.95 * inch, SLIDE_W, 0.95 * inch)
    c.setFillColor(MAGENTA)
    c.rect(0, 0, 0.22 * inch, SLIDE_H, stroke=0, fill=1)
    c.rect(0.85 * inch, 4.45 * inch, 1.15 * inch, 0.07 * inch, stroke=0, fill=1)

    # Dot grid accent right side
    c.setFillColor(colors.HexColor("#2D4285"))
    for gx in range(10):
        for gy in range(8):
            c.circle(SLIDE_W - 0.8 * inch - gx * 0.25 * inch, SLIDE_H - 1.0 * inch - gy * 0.25 * inch, 1.5, stroke=0, fill=1)
    c.restoreState()

    # Top Wordmark
    draw_artefact_mark(c, 0.85 * inch, SLIDE_H - 0.95 * inch, dark_bg=True, scale=1.25)

    # Pill Tag
    c.setFillColor(colors.HexColor("#23336B"))
    c.roundRect(0.85 * inch, 5.65 * inch, 3.55 * inch, 0.34 * inch, 12, stroke=0, fill=1)
    c.setFillColor(colors.HexColor("#FF4D94"))
    c.setFont(FONT_BOLD, 8.8)
    c.drawString(1.03 * inch, 5.77 * inch, "CASE DATA SCIENCE  ·  PREVENÇÃO A FRAUDES")

    # Hero Title
    c.setFillColor(PAPER)
    c.setFont(FONT_DISP_BLACK, 34)
    c.drawString(0.85 * inch, 5.05 * inch, "Detecção de Fraudes em Tempo Real")
    c.setFont(FONT_DISP, 24)
    c.setFillColor(colors.HexColor("#BFD3FF"))
    c.drawString(0.85 * inch, 4.62 * inch, "Modelagem Preditiva, Streaming Kafka & Operação Janeiro/2026")

    # Subtitle
    c.setFillColor(colors.HexColor("#CBD5E1"))
    c.setFont(FONT_REG, 11.5)
    c.drawString(0.85 * inch, 3.92 * inch, "Solução ponta a ponta combinando Engenharia de Atributos sobre 523.525 transações históricas,")
    c.drawString(0.85 * inch, 3.66 * inch, "política de decisão em Duplo Threshold e arquitetura assíncrona Spring Boot + Kafka + FastAPI + React.")

    # 3 Hero Metric Badges on Cover
    cover_kpis = [
        ("0,9855", "ROC-AUC no Holdout (20%)", ELECTRIC),
        ("100%", "Das fraudes mapeadas em 4 regimes", MAGENTA),
        (f"{jan['flagged_at_0_50']:,} / {jan['flagged_at_optimal_f1']:,}", "Fraudes sinalizadas Jan/2026", CYAN),
    ]
    for idx, (val, lbl, col) in enumerate(cover_kpis):
        bx = 0.85 * inch + idx * 3.85 * inch
        by = 1.65 * inch
        c.setFillColor(colors.HexColor("#14204A"))
        c.setStrokeColor(col)
        c.setLineWidth(1.2)
        c.roundRect(bx, by, 3.55 * inch, 1.35 * inch, 10, stroke=1, fill=1)
        c.setFillColor(col)
        c.rect(bx, by + 1.27 * inch, 3.55 * inch, 0.08 * inch, stroke=0, fill=1)
        c.setFillColor(PAPER)
        c.setFont(FONT_DISP_BLACK, 24)
        c.drawString(bx + 0.24 * inch, by + 0.65 * inch, val)
        c.setFillColor(colors.HexColor("#A9BBE0"))
        c.setFont(FONT_MED, 9.8)
        c.drawString(bx + 0.24 * inch, by + 0.28 * inch, lbl)

    # Bottom Metadata
    c.setFillColor(colors.HexColor("#8FA3D6"))
    c.setFont(FONT_REG, 9.2)
    c.drawString(0.85 * inch, 0.42 * inch, "Leonardo Rossi  ·  https://github.com/leorossi08/atf-challenge-fraud-detection")
    c.setFillColor(PAPER)
    c.setFont(FONT_BOLD, 9.2)
    c.drawRightString(SLIDE_W - 0.65 * inch, 0.42 * inch, "01 / 09")
    c.showPage()


def build_pdf():
    register_fonts()
    report = json.loads(METRICS_PATH.read_text(encoding="utf-8"))
    jan = report["january_2026_forecast"]
    xgb_05 = report["test_metrics_at_threshold_0_5"]["xgboost"]
    xgb_opt = report["test_metrics_at_optimal_f1_threshold"]["xgboost"]
    lgb_05 = report["test_metrics_at_threshold_0_5"]["lightgbm"]
    lr_05 = report["test_metrics_at_threshold_0_5"]["logistic_regression"]

    DELIVERABLES_DIR.mkdir(parents=True, exist_ok=True)
    c = canvas.Canvas(str(PDF_PATH), pagesize=landscape((SLIDE_W, SLIDE_H)))

    styles = getSampleStyleSheet()
    body_style = ParagraphStyle(
        "Body",
        parent=styles["Normal"],
        fontName=FONT_REG,
        fontSize=9.8,
        leading=14.0,
        textColor=INK,
        spaceAfter=5,
    )
    bullet_style = ParagraphStyle(
        "Bullet",
        parent=body_style,
        leftIndent=8,
        spaceAfter=5,
    )

    # ================= SLIDE 1: MODERN EXECUTIVE COVER =================
    draw_cover_slide(c, jan)

    # ================= SLIDE 2: EXECUTIVE SUMMARY =================
    draw_modern_content_bg(
        c,
        "Resumo Executivo: O Desafio e a Solução Proposta",
        "Visão Geral · Contexto de Negócio e Impacto Esperado",
        2,
    )
    draw_kpi_box(c, 0.55 * inch, 5.05 * inch, 2.9 * inch, 1.22 * inch, "Base Histórica 2025", "523.525", "20.485 fraudes (3,91% da base)")
    draw_kpi_box(c, 3.65 * inch, 5.05 * inch, 2.9 * inch, 1.22 * inch, "Performance Holdout (20%)", "0,9855 AUC", "PR-AUC: 0,6905 (17,7x sobre baseline)")
    draw_kpi_box(c, 6.75 * inch, 5.05 * inch, 2.9 * inch, 1.22 * inch, "Base Janeiro/2026", "44.451", "100% classificada com score e tier")
    draw_kpi_box(c, 9.85 * inch, 5.05 * inch, 2.9 * inch, 1.22 * inch, "Fraudes Detectadas Jan/26", "1.314 / 2.018", "R$ 40,3k (@0.50) a R$ 61,3k (@0.314)", highlight=True)

    draw_card(c, 0.55 * inch, 0.70 * inch, 5.95 * inch, 4.10 * inch, "1. O Desafio de Negócio", accent_bar=NAVY)
    p1 = Paragraph(
        "• <b>Escala vs. Precisão:</b> O processo manual atual é gargalo frente ao volume de ~44,5 mil transações/mês, gerando perdas por fraudes não detectadas a tempo.<br/><br/>"
        "• <b>Experiência do Cliente Legítimo:</b> Bloqueios preventivos mal calibrados geram atrito severo e perda de receita em clientes bons.<br/><br/>"
        "• <b>Falha do Score Legado:</b> Nossa análise comprovou que o <i>score_interno</i> atual (0–1000) possui correlação nula (-0,0028) com a ocorrência real de fraude.<br/><br/>"
        "• <b>Nossa Solução:</b> Modelo de Gradient Boosting + Pipeline de Mensageria Assíncrona (Apache Kafka + Spring Boot + FastAPI + React Dashboard) com decisão em camadas.",
        bullet_style,
    )
    p1.wrapOn(c, 5.55 * inch, 3.3 * inch)
    p1.drawOn(c, 0.75 * inch, 1.25 * inch)

    draw_card(c, 6.80 * inch, 0.70 * inch, 5.95 * inch, 4.10 * inch, "2. Principais Entregas e Destaques Técnicos", accent_bar=MAGENTA)
    p2 = Paragraph(
        "• <b>Descoberta dos 4 Regimes Espaço-Temporais:</b> Identificamos que 100% das fraudes históricas ocorrem em 4 janelas horárias/regionais específicas, fortemente amplificadas por novos dispositivos mobile (risco até 83,7%).<br/><br/>"
        "• <b>Validação Cruzada Rigorosa (Colab High-RAM):</b> 5-Fold Stratified CV sobre 418.820 transações de desenvolvimento e avaliação cega em 104.705 transações de holdout.<br/><br/>"
        "• <b>Política de Duplo Threshold:</b> Bloqueio automático em p >= 0,50 (70,0% de precisão, <1% de falso positivo) e Autenticação Step-Up (2FA) em 0,314 <= p < 0,50 (elevando o Recall para 72,4%).<br/><br/>"
        "• <b>Plataforma Full-Stack Pronta para Produção:</b> Microsserviços desacoplados via Kafka com Dead-Letter Topic (DLT) e Dashboard operacional em tempo real.",
        bullet_style,
    )
    p2.wrapOn(c, 5.55 * inch, 3.3 * inch)
    p2.drawOn(c, 7.00 * inch, 1.08 * inch)
    c.showPage()

    # ================= SLIDE 3: EDA & 4 SPATIO-TEMPORAL REGIMES =================
    draw_modern_content_bg(
        c,
        "Diagnóstico Exploratório: Os 4 Regimes Espaço-Temporais de Fraude",
        "Análise Exploratória de Dados (EDA) · Histórico 2025 (523.525 Transações)",
        3,
    )
    draw_card(c, 0.55 * inch, 2.72 * inch, 12.2 * inch, 3.58 * inch)
    fig1 = FIGURES_DIR / "fig1_eda_regimes_device.png"
    if fig1.is_file():
        c.drawImage(str(fig1), 0.70 * inch, 2.80 * inch, width=11.9 * inch, height=3.42 * inch, preserveAspectRatio=True)

    draw_card(c, 0.55 * inch, 0.62 * inch, 12.2 * inch, 1.92 * inch, "Síntese dos 4 Regimes Críticos Descobertos na Base 2025", accent_bar=ELECTRIC)
    table_data = [
        ["Regime Identificado", "Janela Horária", "Escopo Geográfico", "Volume 2025", "Fraudes 2025", "Taxa de Fraude", "Taxa c/ Novo Mobile"],
        ["R1: Postos de Combustível (Fuel)", "00h às 08h", "São Paulo e Rio de Janeiro", "5.495", "2.633", "47,92%", "80,90%"],
        ["R2: Alimentação (Food & Beverage)", "12h às 14h", "Sul e Sudeste (5 capitais)", "9.274", "4.449", "47,97%", "80,65%"],
        ["R3: E-commerce Sazonal Natal", "20h às 21h (Dez)", "Nacional (7 capitais)", "779", "446", "57,25%", "83,72%"],
        ["R4: Janela Noturna Multi-Setor", "22h às 23h", "Nacional (Todos os setores)", "43.614", "12.957", "29,71%", "65,47%"],
    ]
    t = Table(table_data, colWidths=[2.5 * inch, 1.3 * inch, 2.2 * inch, 1.2 * inch, 1.2 * inch, 1.4 * inch, 1.8 * inch])
    t.setStyle(
        TableStyle(
            [
                ("BACKGROUND", (0, 0), (-1, 0), NAVY),
                ("TEXTCOLOR", (0, 0), (-1, 0), PAPER),
                ("FONTNAME", (0, 0), (-1, 0), FONT_BOLD),
                ("FONTNAME", (0, 1), (-1, -1), FONT_REG),
                ("FONTSIZE", (0, 0), (-1, -1), 8.2),
                ("ALIGN", (3, 0), (-1, -1), "CENTER"),
                ("GRID", (0, 0), (-1, -1), 0.5, BORDER),
                ("ROWBACKGROUNDS", (0, 1), (-1, -1), [PAPER, ICE_BLUE]),
                ("TEXTCOLOR", (6, 1), (6, -1), MAGENTA),
                ("FONTNAME", (6, 1), (6, -1), FONT_BOLD),
                ("BOTTOMPADDING", (0, 0), (-1, -1), 3),
                ("TOPPADDING", (0, 0), (-1, -1), 3),
            ]
        )
    )
    t.wrapOn(c, 11.8 * inch, 1.4 * inch)
    t.drawOn(c, 0.75 * inch, 0.74 * inch)
    c.showPage()

    # ================= SLIDE 4: MODEL BENCHMARK =================
    draw_modern_content_bg(
        c,
        "Modelagem Preditiva e Validação Cruzada (5-Fold CV & Holdout 20%)",
        "Engenharia de Atributos · Treinamento no Google Colab High-RAM",
        4,
    )
    draw_card(c, 0.55 * inch, 2.72 * inch, 12.2 * inch, 3.58 * inch)
    fig2 = FIGURES_DIR / "fig2_roc_pr_curves.png"
    if fig2.is_file():
        c.drawImage(str(fig2), 0.70 * inch, 2.80 * inch, width=11.9 * inch, height=3.42 * inch, preserveAspectRatio=True)

    draw_card(c, 0.55 * inch, 0.62 * inch, 12.2 * inch, 1.92 * inch, "Comparativo de Performance: 5-Fold Stratified CV (418.820 linhas) vs. Holdout Intocado (104.705 linhas)", accent_bar=ELECTRIC)
    m_data = [
        ["Modelo", "CV PR-AUC (5-Fold)", "Holdout PR-AUC [95% CI]", "Holdout ROC-AUC", "Precision @0.50", "Recall @0.50", "F1 @0.50", "Recall @Ótimo (0.314)", "F1 @Ótimo"],
        [
            "XGBoost (Produção)",
            f"{report['cross_validation']['metrics']['xgboost']['average_precision']['mean']:.4f} ± {report['cross_validation']['metrics']['xgboost']['average_precision']['std']:.4f}",
            f"{xgb_05['average_precision']:.4f} [0.680, 0.701]",
            f"{xgb_05['roc_auc']:.4f}",
            f"{xgb_05['precision']*100:.2f}%",
            f"{xgb_05['recall']*100:.2f}%",
            f"{xgb_05['f1']:.4f}",
            f"{xgb_opt['recall']*100:.2f}%",
            f"{xgb_opt['f1']:.4f}",
        ],
        [
            "LightGBM",
            f"{report['cross_validation']['metrics']['lightgbm']['average_precision']['mean']:.4f} ± {report['cross_validation']['metrics']['lightgbm']['average_precision']['std']:.4f}",
            f"{lgb_05['average_precision']:.4f} [0.681, 0.702]",
            f"{lgb_05['roc_auc']:.4f}",
            f"{lgb_05['precision']*100:.2f}%",
            f"{lgb_05['recall']*100:.2f}%",
            f"{lgb_05['f1']:.4f}",
            f"{report['test_metrics_at_optimal_f1_threshold']['lightgbm']['recall']*100:.2f}%",
            f"{report['test_metrics_at_optimal_f1_threshold']['lightgbm']['f1']:.4f}",
        ],
        [
            "Logistic Regression",
            f"{report['cross_validation']['metrics']['logistic_regression']['average_precision']['mean']:.4f} ± {report['cross_validation']['metrics']['logistic_regression']['average_precision']['std']:.4f}",
            f"{lr_05['average_precision']:.4f} [0.686, 0.706]",
            f"{lr_05['roc_auc']:.4f}",
            f"{lr_05['precision']*100:.2f}%",
            f"{lr_05['recall']*100:.2f}%",
            f"{lr_05['f1']:.4f}",
            f"{report['test_metrics_at_optimal_f1_threshold']['logistic_regression']['recall']*100:.2f}%",
            f"{report['test_metrics_at_optimal_f1_threshold']['logistic_regression']['f1']:.4f}",
        ],
    ]
    tm = Table(m_data, colWidths=[1.8 * inch, 1.5 * inch, 1.9 * inch, 1.3 * inch, 1.15 * inch, 1.05 * inch, 0.95 * inch, 1.45 * inch, 0.9 * inch])
    tm.setStyle(
        TableStyle(
            [
                ("BACKGROUND", (0, 0), (-1, 0), NAVY),
                ("TEXTCOLOR", (0, 0), (-1, 0), PAPER),
                ("FONTNAME", (0, 0), (-1, 0), FONT_BOLD),
                ("FONTNAME", (0, 1), (-1, -1), FONT_REG),
                ("FONTSIZE", (0, 0), (-1, -1), 8.2),
                ("ALIGN", (1, 0), (-1, -1), "CENTER"),
                ("GRID", (0, 0), (-1, -1), 0.5, BORDER),
                ("ROWBACKGROUNDS", (0, 1), (-1, -1), [ICE_BLUE, PAPER, PAPER]),
                ("FONTNAME", (0, 1), (0, 1), FONT_BOLD),
                ("TEXTCOLOR", (0, 1), (0, 1), ROYAL),
                ("BOTTOMPADDING", (0, 0), (-1, -1), 4),
                ("TOPPADDING", (0, 0), (-1, -1), 4),
            ]
        )
    )
    tm.wrapOn(c, 12.0 * inch, 1.3 * inch)
    tm.drawOn(c, 0.65 * inch, 0.78 * inch)
    c.showPage()

    # ================= SLIDE 5: INTERPRETABILITY & THRESHOLD STRATEGY =================
    draw_modern_content_bg(
        c,
        "Interpretabilidade e Política de Decisão em Duplo Threshold",
        "Equilíbrio entre Prevenção de Perdas e Experiência do Cliente Legítimo",
        5,
    )
    draw_card(c, 0.55 * inch, 2.72 * inch, 12.2 * inch, 3.58 * inch)
    fig3 = FIGURES_DIR / "fig3_feature_importance_threshold.png"
    if fig3.is_file():
        c.drawImage(str(fig3), 0.70 * inch, 2.80 * inch, width=11.9 * inch, height=3.42 * inch, preserveAspectRatio=True)

    draw_card(c, 0.55 * inch, 0.62 * inch, 12.2 * inch, 1.92 * inch, "Política Operacional Recomendada por Faixa de Score (Probabilidade Calibrada p)", accent_bar=MAGENTA)
    policy_data = [
        ["Faixa de Score (p)", "Nível de Risco", "Ação Operacional Recomendada", "Experiência do Cliente", "Performance no Holdout (104.705 tx)"],
        ["p < 0,10", "BAIXO (90,7%)", "Aprovação Instantânea (Straight-Through)", "Zero atrito (< 10 ms)", "Zero fraudes fora dos 4 regimes críticos"],
        ["0,10 <= p < 0,314", "MODERADO (4,8%)", "Aprovação com Monitoramento Passivo", "Zero bloqueio no checkout", "Retém 98,0% de especificidade global"],
        ["0,314 <= p < 0,500", "ALTO (1,6%)", "Autenticação Step-Up (Push 2FA / Biometria App)", "Confirmação rápida em 1 clique", "Eleva Recall de 55,7% para 72,4% (+685 fraudes)"],
        ["p >= 0,500", "CRÍTICO (2,9%)", "Bloqueio Preventivo Automático + Alerta", "Proteção imediata da conta", "Precision de 70,0% e FPR de apenas 0,97%"],
    ]
    tp = Table(policy_data, colWidths=[1.5 * inch, 1.5 * inch, 3.1 * inch, 2.3 * inch, 3.6 * inch])
    tp.setStyle(
        TableStyle(
            [
                ("BACKGROUND", (0, 0), (-1, 0), NAVY),
                ("TEXTCOLOR", (0, 0), (-1, 0), PAPER),
                ("FONTNAME", (0, 0), (-1, 0), FONT_BOLD),
                ("FONTNAME", (0, 1), (-1, -1), FONT_REG),
                ("FONTSIZE", (0, 0), (-1, -1), 8.2),
                ("GRID", (0, 0), (-1, -1), 0.5, BORDER),
                ("ROWBACKGROUNDS", (0, 1), (-1, -1), [PAPER, PAPER, ICE_BLUE, SOFT_PINK]),
                ("TEXTCOLOR", (1, 4), (1, 4), MAGENTA),
                ("FONTNAME", (1, 4), (1, 4), FONT_BOLD),
                ("BOTTOMPADDING", (0, 0), (-1, -1), 3.5),
                ("TOPPADDING", (0, 0), (-1, -1), 3.5),
            ]
        )
    )
    tp.wrapOn(c, 12.0 * inch, 1.4 * inch)
    tp.drawOn(c, 0.65 * inch, 0.74 * inch)
    c.showPage()

    # ================= SLIDE 6: JANUARY 2026 RESULTS =================
    draw_modern_content_bg(
        c,
        "Resultados da Classificação: Base Janeiro/2026 (44.451 Transações)",
        "Projeção de Risco, Distribuição por Categoria e Impacto Financeiro",
        6,
    )
    draw_card(c, 0.55 * inch, 2.75 * inch, 12.2 * inch, 3.55 * inch)
    fig4 = FIGURES_DIR / "fig4_jan2026_predictions.png"
    if fig4.is_file():
        c.drawImage(str(fig4), 0.70 * inch, 2.83 * inch, width=11.9 * inch, height=3.38 * inch, preserveAspectRatio=True)

    draw_card(c, 0.55 * inch, 0.62 * inch, 12.2 * inch, 1.98 * inch, "Resumo Executivo da Base Classificada (transacoes_jan2026_classificadas.csv)", accent_bar=ELECTRIC)
    p_jan = Paragraph(
        f"• <b>Consistência Sazonal:</b> O volume esperado de fraudes em Janeiro/2026 (soma das probabilidades calibradas) é de <b>{jan['expected_fraud_volume_sum_probs']:.1f} transações ({jan['expected_fraud_rate_mean_prob']*100:.2f}%)</b>, alinhado à taxa histórica de Janeiro/2025 (3,73%).<br/>"
        f"• <b>Bloqueio Automático (flag_fraude = True @ p >= 0,50):</b> <b>{jan['flagged_at_0_50']:,} transações ({jan['flagged_rate_at_0_50']*100:.2f}%)</b> classificadas como fraude de alta certeza, protegendo <b>R$ {jan['amount_flagged_at_0_50_brl']:,.2f}</b> em valor transacionado direto.<br/>"
        f"• <b>Cobertura Expandida Step-Up (flag_fraude_threshold_otimo = True @ p >= 0,314):</b> <b>{jan['flagged_at_optimal_f1']:,} transações ({jan['flagged_rate_at_optimal_f1']*100:.2f}%)</b> sob proteção ativa (R$ {jan['amount_flagged_at_optimal_brl']:,.2f}), com 40.320 transações (90,7%) aprovadas no tier BAIXO sem atrito.<br/>"
        "• <b>Setores Mais Visados em Jan/2026:</b> Postos de Combustível (Fuel: 6,36% de taxa de fraude prevista @0.50) e Alimentação (Food & Beverage: 5,56%), seguidos pelos demais setores concentrados na janela noturna das 22h–23h.",
        ParagraphStyle("BulletCompact", parent=bullet_style, fontSize=9.1, leading=12.8, spaceAfter=3),
    )
    p_jan.wrapOn(c, 11.7 * inch, 1.45 * inch)
    p_jan.drawOn(c, 0.75 * inch, 0.72 * inch)
    c.showPage()

    # ================= SLIDE 7: REAL-TIME KAFKA & DASHBOARD ARCHITECTURE =================
    draw_modern_content_bg(
        c,
        "Inovação: Arquitetura do Sistema (Kafka + Microsserviços + Colab)",
        "Da Modelagem Remota no Google Colab à Operação Real-Time",
        7,
    )
    draw_card(c, 0.55 * inch, 0.68 * inch, 12.2 * inch, 5.62 * inch)
    fig5 = FIGURES_DIR / "fig5_system_architecture.png"
    if fig5.is_file():
        c.drawImage(str(fig5), 0.72 * inch, 0.80 * inch, width=11.86 * inch, height=5.38 * inch, preserveAspectRatio=True)
    c.showPage()

    # ================= SLIDE 8: CODE & PROJECT ARCHITECTURE =================
    draw_modern_content_bg(
        c,
        "Arquitetura do Código e Organização do Repositório",
        "Módulos, Contratos de Dados, Testes Automatizados e Artefatos",
        8,
    )
    draw_card(c, 0.55 * inch, 0.68 * inch, 12.2 * inch, 5.62 * inch)
    fig6 = FIGURES_DIR / "fig6_code_project_structure.png"
    if fig6.is_file():
        c.drawImage(str(fig6), 0.72 * inch, 0.80 * inch, width=11.86 * inch, height=5.38 * inch, preserveAspectRatio=True)
    c.showPage()

    # ================= SLIDE 9: ROADMAP & RECOMMENDATIONS =================
    draw_modern_content_bg(
        c,
        "Recomendações Estratégicas e Próximos Passos",
        "Plano de Implantação e Evolução Contínua de Prevenção a Fraudes",
        9,
    )
    draw_card(c, 0.55 * inch, 0.75 * inch, 3.9 * inch, 5.45 * inch, "Curto Prazo (Semanas 1–4)", accent_bar=ELECTRIC)
    p_r1 = Paragraph(
        "<b>1. Aposentadoria do Score Legado:</b><br/>Substituir imediatamente o <i>score_interno</i> pelo score probabilístico do pipeline XGBoost/LightGBM.<br/><br/>"
        "<b>2. Ativação do Duplo Threshold:</b><br/>Configurar bloqueio automático em <b>p >= 0,50</b> e desafio Step-Up (2FA/Biometria) para a faixa <b>0,314 <= p < 0,50</b>.<br/><br/>"
        "<b>3. Regra de Alerta para Novos Dispositivos:</b><br/>Exigir validação de dispositivo (Device Binding) em compras via <i>mobile</i> com <b>is_new_device=True</b> entre 22h–23h e 12h–14h.",
        body_style,
    )
    p_r1.wrapOn(c, 3.45 * inch, 4.5 * inch)
    p_r1.drawOn(c, 0.75 * inch, 2.15 * inch)

    draw_card(c, 4.70 * inch, 0.75 * inch, 3.9 * inch, 5.45 * inch, "Médio Prazo (Meses 2–3)", accent_bar=ROYAL)
    p_r2 = Paragraph(
        "<b>1. Feature Store em Tempo Real (Redis/Flink):</b><br/>Adicionar contadores de velocidade em janela deslizante (ex.: tentativas por cartão/device nos últimos 5 e 15 minutos).<br/><br/>"
        "<b>2. Transactional Outbox Pattern:</b><br/>Evoluir a publicação PostgreSQL -> Kafka no <i>Transaction Gateway</i> com tabela Outbox para garantia atômica <i>exactly-once</i>.<br/><br/>"
        "<b>3. Feedback Loop de Chargebacks:</b><br/>Integrar confirmações de fraude e contestações do cliente diretamente ao tópico Kafka para retreinamento mensal.",
        body_style,
    )
    p_r2.wrapOn(c, 3.45 * inch, 4.5 * inch)
    p_r2.drawOn(c, 4.90 * inch, 2.15 * inch)

    draw_card(c, 8.85 * inch, 0.75 * inch, 3.9 * inch, 5.45 * inch, "Governança e Entregáveis no .ZIP", accent_bar=MAGENTA)
    p_r3 = Paragraph(
        "<b>Conteúdo Entregue:</b><br/>"
        "• <b>Case_Fraude_Desenvolvimento.ipynb:</b> Notebook único executável com EDA, modelagem e insights.<br/><br/>"
        "• <b>transacoes_jan2026_classificadas.csv:</b> Base de Jan/2026 (44.451 linhas) com flag_fraude, probabilidade_fraude, flag_fraude_threshold_otimo e nivel_risco.<br/><br/>"
        "• <b>Apresentacao_Case_Fraude_Jan2026.pdf:</b> Esta apresentação executiva.<br/><br/>"
        "• <b>Repositório GitHub (Arquitetura Kafka + Dashboard):</b><br/>"
        "<font color='#0046E1' size='8.6'><u>https://github.com/leorossi08/atf-challenge-fraud-detection</u></font>",
        body_style,
    )
    p_r3.wrapOn(c, 3.45 * inch, 4.5 * inch)
    p_r3.drawOn(c, 9.05 * inch, 1.85 * inch)
    c.showPage()

    c.save()
    print(f"Modern Artefact Presentation PDF generated at: {PDF_PATH}")


def build_zip():
    files_to_pack = [
        (DELIVERABLES_DIR / "transacoes_jan2026_classificadas.csv", "transacoes_jan2026_classificadas.csv"),
        (PDF_PATH, "Apresentacao_Case_Fraude_Jan2026.pdf"),
        (BASE_DIR / "Case_Fraude_Desenvolvimento.ipynb", "Case_Fraude_Desenvolvimento.ipynb"),
        (BASE_DIR / "models" / "fraud_models_cv.metrics.json", "documentacao_extra/fraud_models_cv.metrics.json"),
    ]
    if (BASE_DIR / "README.md").is_file():
        files_to_pack.append((BASE_DIR / "README.md", "documentacao_extra/README_Arquitetura_Kafka_Dashboard.md"))
    if (BASE_DIR / "ARCHITECTURE.md").is_file():
        files_to_pack.append((BASE_DIR / "ARCHITECTURE.md", "documentacao_extra/ARCHITECTURE_Diagramas.md"))
    if (BASE_DIR / "run.md").is_file():
        files_to_pack.append((BASE_DIR / "run.md", "documentacao_extra/Guia_Execucao_Demo.md"))

    for fig in sorted(FIGURES_DIR.glob("*.png")):
        files_to_pack.append((fig, f"documentacao_extra/figures/{fig.name}"))

    for target_zip in [ZIP_PATH, ZIP_DELIVERABLE_COPY]:
        with zipfile.ZipFile(target_zip, "w", compression=zipfile.ZIP_DEFLATED) as zf:
            for src, arcname in files_to_pack:
                if src.is_file():
                    zf.write(src, arcname=arcname)
        print(f"Created deliverable ZIP archive: {target_zip} ({target_zip.stat().st_size / 1024:.1f} KB)")


if __name__ == "__main__":
    build_pdf()
    build_zip()
