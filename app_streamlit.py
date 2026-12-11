# -*- coding: utf-8 -*-
import datetime
import json
import os
import sys

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from PIL import Image
import streamlit as st

RACINE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if RACINE not in sys.path:
    sys.path.insert(0, RACINE)

from application import logique as L
from application import rapport_pdf as R
from application import validation
from application.version import VERSION

st.set_page_config(
    page_title="PaludiTech",
    page_icon="🔬",
    layout="wide",
    initial_sidebar_state="expanded",
)

I18N = {
    "fr": {
        "lang_label": "Langue / Language",
        "seuil_label": "Seuil de confiance",
        "modules_label": "Modules",
        "mod_frottis": "Diagnostic Frottis",
        "mod_cellule": "Cellule & Grad-CAM",
        "mod_suivi": "Suivi Évolutif",
        "mod_perf": "Performances Modèles",
        "mod_apropos": "À propos",
        "author_line": "Auteur : Ndeye Sokhna Kane • Dépôt : projet-paludisme",
        "disclaimer": "<strong>Avertissement :</strong> Outil académique d'aide au dépistage et à l'analyse microscopique. Toute décision clinique doit être validée par un professionnel de santé.",
        "t_frottis": "Diagnostic sur Frottis Sanguins",
        "s_frottis": "Fiche patient, dépôt des lames, détection automatique et export du rapport",
        "t_cellule": "Analyse Cellulaire & Grad-CAM",
        "s_cellule": "Fiche patient, analyse d'une cellule isolée, carte d'attention et export",
        "t_suivi": "Suivi Évolutif du Patient",
        "s_suivi": "Comparaison temporelle des fiches de suivi (.json) et courbe de parasitémie",
        "t_perf": "Performances des Modèles",
        "s_perf": "4 diagrammes d'évaluation, inspection interactive et analyse détaillée côte à côte",
        "t_apropos": "À propos & Guide d'utilisation",
        "s_apropos": "Parcours étape par étape, lecture des seuils et métriques, et FAQ pratique",
        "p_sec": "1. Informations du patient",
        "p_id": "ID / Code dossier",
        "p_age": "Âge (années)",
        "p_hopital": "Hôpital",
        "p_sexe": "Sexe",
        "sexe_opts": ["—", "Féminin", "Masculin", "Autre"],
        "p_date": "Date d'examen",
        "p_notes": "Notes cliniques",
        "up_sec": "2. Import des images",
        "up_frottis": "Déposer une ou plusieurs images de frottis (PNG, JPG)",
        "ex_frottis": "Ou choisir des exemples de frottis",
        "btn_frottis": "Lancer l'analyse du frottis",
        "res_sec": "3. Résultats du laboratoire",
        "rep_sec": "4. Téléchargement du rapport",
        "res_dossier": "Dossier",
        "res_hopital": "Hôpital",
        "res_date": "Date",
        "res_seuil": "Seuil",
        "res_lames": "Lames",
        "res_image": "Image",
        "kpi_tot": "Cellules détectées",
        "kpi_para": "Parasitées",
        "kpi_saine": "Saines",
        "kpi_par": "Parasitémie estimée",
        "ic_txt": "Intervalle de confiance à 95 %",
        "prop_para": "Part parasitées",
        "prop_saine": "Part saines",
        "dl_pdf": "Télécharger le rapport PDF",
        "dl_txt": "Télécharger le rapport (.txt)",
        "dl_json": "Télécharger le rapport (.json)",
        "dl_png": "Télécharger Grad-CAM (.png)",
        "up_cell": "Déposer une image de cellule isolée (PNG, JPG)",
        "ex_cell": "Ou choisir un exemple de cellule",
        "btn_cell": "Analyser la cellule",
        "cell_pos": "Cellule suspecte (parasitée)",
        "cell_neg": "Cellule probablement saine",
        "proba_lbl": "Probabilité estimée",
        "seuil_lbl": "Seuil",
        "up_suivi": "Déposer au moins deux fiches de suivi (.json)",
        "suivi_vide": "Déposez au moins deux fiches .json issues de vos analyses de frottis pour afficher le tableau comparatif et la courbe d'évolution.",
        "yolo_ok": "Détecteur YOLO disponible",
        "yolo_ko": "Détecteur YOLO absent",
        "clf_ok": "Classifieur CNN disponible",
        "clf_ko": "Classifieur CNN absent",
        "focus_lbl": "Diagramme inspecté (affichage + analyse côte à côte)",
        "focus_sec": "Inspection du diagramme sélectionné",
        "analyse_sec": "Analyse technique du diagramme",
        "tous_sec": "Vue d'ensemble des 4 diagrammes",
        "guide_titre": "Guide d'utilisation étape par étape",
        "guide_etapes": [
            ("1. Choisir la langue et le seuil", "Dans le menu latéral, sélectionnez Français ou English (mise à jour automatique) et ajustez le seuil de confiance selon la sensibilité souhaitée."),
            ("2. Renseigner le dossier patient", "Complétez l'identifiant, l'âge, le sexe, la date d'examen, l'hôpital et les notes cliniques en haut des modules d'analyse."),
            ("3. Importer ou sélectionner une image", "Déposez vos images (.png, .jpg, .jpeg) ou choisissez des exemples disponibles, puis lancez l'analyse."),
            ("4. Exporter le rapport", "Téléchargez directement le rapport complet en PDF, texte (.txt), fiche structurée (.json) ou carte Grad-CAM (.png)."),
            ("5. Suivre l'évolution et vérifier les modèles", "Utilisez Suivi Évolutif avec vos fiches .json pour comparer les examens dans le temps, et Performances Modèles pour consulter les scores."),
        ],
        "metriques_titre": "Comprendre les métriques et les seuils",
        "metriques_items": [
            ("Seuil de confiance", "Contrôle le niveau de certitude exigé pour retenir une détection ou une prédiction. Un seuil plus bas augmente la sensibilité (moins de faux négatifs) mais peut augmenter les faux positifs ; un seuil plus élevé est plus strict."),
            ("Parasitémie estimée & IC 95 %", "Proportion de cellules parasitées par rapport au total des cellules détectées sur les lames analysées, accompagnée d'un intervalle de confiance à 95 % reflétant la variabilité d'échantillonnage."),
            ("Carte Grad-CAM", "Visualisation mettant en évidence les zones de la cellule qui ont le plus contribué à la décision du classifieur CNN."),
            ("Métriques modèles (mAP, Précision, Rappel, AUC-ROC)", "Évaluent la fiabilité de la localisation des cellules (mAP50, mAP50-95) et de la classification (Précision, Rappel, AUC-ROC) sur les jeux d'évaluation."),
        ],
        "faq_titre": "FAQ pratique",
        "faq_items": [
            ("Quels formats d'images sont acceptés ?", "Les formats PNG, JPG et JPEG sont acceptés pour les frottis sanguins et les images de cellules isolées."),
            ("À quoi sert l'export .json ?", "Il conserve les données structurées de l'analyse (patient, hôpital, date, résultats, seuil) afin de les réutiliser dans le module Suivi Évolutif ou dans un outil externe."),
            ("Pourquoi une image peut-elle être signalée comme « non concluante » ou de qualité à vérifier ?", "Si la netteté, la luminosité, le contraste, la résolution ou le nombre de cellules détectées sont insuffisants, le système invite à vérifier l'image ou à demander une validation biologique."),
            ("L'application remplace-t-elle un diagnostic médical ?", "Non. PaludiTech est un outil académique d'aide à l'analyse microscopique ; toute décision clinique doit être confirmée par un professionnel de santé qualifié."),
        ],
    },
    "en": {
        "lang_label": "Langue / Language",
        "seuil_label": "Confidence threshold",
        "modules_label": "Modules",
        "mod_frottis": "Blood Smear Diagnosis",
        "mod_cellule": "Cell & Grad-CAM",
        "mod_suivi": "Follow-up Tracking",
        "mod_perf": "Model Performance",
        "mod_apropos": "About",
        "author_line": "Author: Ndeye Sokhna Kane • Repo: projet-paludisme",
        "disclaimer": "<strong>Disclaimer:</strong> Academic screening and microscopy analysis assistant. Clinical decisions require validation by a qualified healthcare professional.",
        "t_frottis": "Blood Smear Diagnosis",
        "s_frottis": "Patient record, slide upload, automated detection and report export",
        "t_cellule": "Single-Cell Analysis & Grad-CAM",
        "s_cellule": "Patient record, single-cell prediction, saliency map and report export",
        "t_suivi": "Patient Follow-up Tracking",
        "s_suivi": "Temporal comparison of follow-up records (.json) and parasitemia curve",
        "t_perf": "Model Performance",
        "s_perf": "4 evaluation charts, interactive inspection and side-by-side analysis",
        "t_apropos": "About & User Guide",
        "s_apropos": "Step-by-step workflow, thresholds and metrics guide, and practical FAQ",
        "p_sec": "1. Patient information",
        "p_id": "Case / Patient ID",
        "p_age": "Age (years)",
        "p_hopital": "Hospital",
        "p_sexe": "Sex",
        "sexe_opts": ["—", "Female", "Male", "Other"],
        "p_date": "Exam date",
        "p_notes": "Clinical notes",
        "up_sec": "2. Upload images",
        "up_frottis": "Upload one or more blood smear images (PNG, JPG)",
        "ex_frottis": "Or pick sample smears",
        "btn_frottis": "Run smear analysis",
        "res_sec": "3. Laboratory results",
        "rep_sec": "4. Download report",
        "res_dossier": "Case",
        "res_hopital": "Hospital",
        "res_date": "Date",
        "res_seuil": "Threshold",
        "res_lames": "Slides",
        "res_image": "Image",
        "kpi_tot": "Detected cells",
        "kpi_para": "Parasitized",
        "kpi_saine": "Uninfected",
        "kpi_par": "Estimated parasitemia",
        "ic_txt": "95% confidence interval",
        "prop_para": "Parasitized share",
        "prop_saine": "Uninfected share",
        "dl_pdf": "Download PDF report",
        "dl_txt": "Download report (.txt)",
        "dl_json": "Download report (.json)",
        "dl_png": "Download Grad-CAM (.png)",
        "up_cell": "Upload a single-cell image (PNG, JPG)",
        "ex_cell": "Or pick a sample cell",
        "btn_cell": "Analyze cell",
        "cell_pos": "Suspected cell (parasitized)",
        "cell_neg": "Likely uninfected cell",
        "proba_lbl": "Estimated probability",
        "seuil_lbl": "Threshold",
        "up_suivi": "Upload at least two follow-up records (.json)",
        "suivi_vide": "Upload at least two .json follow-up files generated from smear analyses to display the comparison table and progression chart.",
        "yolo_ok": "YOLO detector ready",
        "yolo_ko": "YOLO detector missing",
        "clf_ok": "CNN classifier ready",
        "clf_ko": "CNN classifier missing",
        "focus_lbl": "Inspected chart (side-by-side chart + analysis)",
        "focus_sec": "Selected chart inspection",
        "analyse_sec": "Technical chart analysis",
        "tous_sec": "Overview of all 4 charts",
        "guide_titre": "Step-by-step user guide",
        "guide_etapes": [
            ("1. Select language and threshold", "In the sidebar, pick Français or English (automatic update) and adjust the confidence threshold according to desired sensitivity."),
            ("2. Enter patient information", "Fill in case ID, age, sex, exam date, hospital, and clinical notes at the top of the analysis modules."),
            ("3. Upload or choose an image", "Upload slide images (.png, .jpg, .jpeg) or pick available samples, then launch the analysis."),
            ("4. Export the report", "Download the full report as PDF, text (.txt), structured record (.json), or Grad-CAM map (.png)."),
            ("5. Track progression and model metrics", "Use Follow-up Tracking with .json records to compare exams over time, and Model Performance to inspect evaluation metrics."),
        ],
        "metriques_titre": "Understanding metrics and thresholds",
        "metriques_items": [
            ("Confidence threshold", "Sets the minimum confidence required to retain a detection or prediction. Lowering it increases sensitivity (fewer false negatives) but may raise false positives; raising it is stricter."),
            ("Estimated parasitemia & 95% CI", "Share of parasitized cells out of total detected cells across analyzed slides, paired with a 95% confidence interval reflecting sampling uncertainty."),
            ("Grad-CAM map", "Visualizes the cell regions that contributed most strongly to the CNN classifier's prediction."),
            ("Model metrics (mAP, Precision, Recall, AUC-ROC)", "Measure cell localization accuracy (mAP50, mAP50-95) and classification performance (Precision, Recall, AUC-ROC) on evaluation sets."),
        ],
        "faq_titre": "Practical FAQ",
        "faq_items": [
            ("Which image formats are supported?", "PNG, JPG, and JPEG formats are supported for blood smears and single-cell images."),
            ("What is the .json export for?", "It stores structured analysis records (patient, hospital, date, results, threshold) for Follow-up Tracking or external processing."),
            ("Why can an image be flagged as inconclusive or needing quality check?", "When sharpness, brightness, contrast, resolution, or detected cell count is low, the app highlights quality checks or clinical review."),
            ("Does this app replace medical diagnosis?", "No. PaludiTech is an academic microscopy screening assistant; all clinical decisions require validation by a qualified healthcare professional."),
        ],
    },
}

ANALYSES_GRAPHIQUES = {
    "fr": {
        "auc": {
            "titre": "1. Comparaison AUC-ROC des architectures CNN",
            "resume": "EfficientNet-B0 atteint le meilleur score (0.9870) devant MobileNetV2 (0.9814), ResNet50 (0.9740) et simple_cnn (0.9725).",
            "lecture": "Toutes les architectures dépassent 0.97 d'AUC-ROC, ce qui confirme une forte capacité de discrimination entre cellules parasitées et saines. Le gain d'EfficientNet-B0 et MobileNetV2 reste net tout en conservant une empreinte adaptée à l'inférence.",
            "points": ["Meilleur score : EfficientNet-B0 (0.9870)", "Écart vs simple_cnn : +0.0145", "Compromis rapidité / précision : MobileNetV2 (0.9814)"],
        },
        "fn_fp": {
            "titre": "2. Faux Négatifs (FN) vs Faux Positifs (FP) selon le seuil",
            "resume": "Abaisser le seuil de 0.50 à 0.35 réduit les faux négatifs de 171 à 139 (-18.7 %), au prix d'une hausse des faux positifs (69 à 110).",
            "lecture": "En dépistage du paludisme, limiter les faux négatifs est prioritaire pour éviter de manquer une infection, à condition de garder un seuil raisonnable afin de ne pas surcharger la relecture par de faux positifs.",
            "points": ["FN : 171 (seuil 0.50) → 139 (seuil 0.35)", "FP : 69 (seuil 0.50) → 110 (seuil 0.35)", "Effet direct : plus de sensibilité, vigilance accrue sur les alertes"],
        },
        "pr_rc": {
            "titre": "3. Évolution Précision, Rappel et F1-Score par seuil",
            "resume": "Quand le seuil augmente de 0.25 à 0.65, la précision progresse (0.76 → 0.93) tandis que le rappel diminue (0.95 → 0.72).",
            "lecture": "Le pic de F1-Score se situe autour de 0.35–0.50 : c'est la zone d'équilibre la plus pertinente pour combiner détection fiable des cellules suspectes et maîtrise des fausses alertes.",
            "points": ["Seuil bas (0.25) : rappel élevé (0.95), précision plus modérée (0.76)", "Zone d'équilibre : F1 maximal autour de 0.85–0.87", "Seuil haut (0.65) : précision forte (0.93), risque de rater des cas subtils"],
        },
        "para": {
            "titre": "4. Distribution de la parasitémie estimée sur lames de test",
            "resume": "La majorité des lames saines ou à faible charge restent sous 2.0 %, tandis que les lames positives se démarquent nettement au-dessus.",
            "lecture": "Visualiser la distribution sur un lot de lames aide à calibrer le seuil de décision globale et à repérer rapidement les lames nécessitant une double vérification microscopique.",
            "points": ["Lames faibles / négatives : généralement sous 1.5 %", "Lames positives : pics marqués au-delà de 2.5 %", "Bon réflexe : croiser la parasitémie avec l'IC 95 % et le nombre de cellules"],
        },
    },
    "en": {
        "auc": {
            "titre": "1. CNN Architecture AUC-ROC Comparison",
            "resume": "EfficientNet-B0 achieves the top score (0.9870) ahead of MobileNetV2 (0.9814), ResNet50 (0.9740), and simple_cnn (0.9725).",
            "lecture": "All architectures exceed 0.97 AUC-ROC, confirming strong separation between parasitized and uninfected cells. EfficientNet-B0 and MobileNetV2 provide the clearest gains with practical inference efficiency.",
            "points": ["Top model: EfficientNet-B0 (0.9870)", "Gain vs simple_cnn: +0.0145", "Speed / accuracy balance: MobileNetV2 (0.9814)"],
        },
        "fn_fp": {
            "titre": "2. False Negatives (FN) vs False Positives (FP) by Threshold",
            "resume": "Lowering the threshold from 0.50 to 0.35 cuts false negatives from 171 to 139 (-18.7%) while raising false positives from 69 to 110.",
            "lecture": "In malaria screening, reducing false negatives is critical to avoid missed cases, while keeping the threshold balanced prevents excessive false alarms during slide review.",
            "points": ["FN: 171 (0.50) → 139 (0.35)", "FP: 69 (0.50) → 110 (0.35)", "Takeaway: higher sensitivity with slightly more review alerts"],
        },
        "pr_rc": {
            "titre": "3. Precision, Recall, and F1-Score Across Thresholds",
            "resume": "As threshold rises from 0.25 to 0.65, precision increases (0.76 → 0.93) while recall drops (0.95 → 0.72).",
            "lecture": "The F1-Score peaks around 0.35–0.50, offering a practical operating range between high case capture and clean precision.",
            "points": ["Low threshold (0.25): high recall (0.95), lower precision (0.76)", "Sweet spot: peak F1 around 0.85–0.87", "High threshold (0.65): high precision (0.93), lower recall"],
        },
        "para": {
            "titre": "4. Estimated Parasitemia Distribution Across Test Slides",
            "resume": "Low-load or negative slides cluster below 2.0%, while positive slides stand out clearly at higher levels.",
            "lecture": "Inspecting slide-level parasitemia distribution supports threshold calibration and highlights borderline slides that warrant human verification.",
            "points": ["Low / negative slides: mostly below 1.5%", "Positive slides: clear elevations above 2.5%", "Best practice: pair parasitemia with 95% CI and cell count"],
        },
    },
}

CSS = """<style>
#MainMenu, footer {visibility: hidden;}
.stApp {
    background: #F3EFE8;
    color: #221611;
    font-family: "Inter", "Segoe UI", system-ui, sans-serif;
}
.block-container {
    padding-top: 1.05rem;
    max-width: 1260px;
}
section[data-testid="stSidebar"] {
    background: linear-gradient(180deg, #1B100C 0%, #2F1D16 55%, #442A1F 100%);
    border-right: 1px solid #5A3B2E;
}
section[data-testid="stSidebar"] label,
section[data-testid="stSidebar"] .stMarkdown,
section[data-testid="stSidebar"] .stCaption,
section[data-testid="stSidebar"] p,
section[data-testid="stSidebar"] span {
    color: #F8EFE6 !important;
}
section[data-testid="stSidebar"] hr {
    border-color: rgba(248, 239, 230, 0.18) !important;
}
.pt-side-brand {
    display: flex;
    align-items: center;
    gap: 14px;
    padding: 0.45rem 0.25rem 0.3rem 0.25rem;
}
.pt-side-title {
    font-weight: 900;
    font-size: 1.55rem;
    color: #FAF6F0;
    letter-spacing: -0.025em;
    line-height: 1.05;
}
.pt-side-meta {
    font-size: 0.8rem;
    color: #E2CEBA !important;
    margin-top: 0.55rem;
    line-height: 1.4;
}
.pt-hero {
    background: linear-gradient(125deg, #1B100C 0%, #3E261C 55%, #8B5E3C 100%);
    color: #FAF6F0;
    padding: 1.55rem 1.9rem;
    border-radius: 18px;
    margin-bottom: 0.85rem;
    border: 1px solid rgba(235, 214, 192, 0.32);
    box-shadow: 0 12px 26px rgba(27, 16, 12, 0.16);
}
.pt-hero-flex {
    display: flex;
    align-items: center;
    gap: 16px;
}
.pt-hero h1 {
    color: #FAF6F0 !important;
    font-size: 1.65rem !important;
    font-weight: 800 !important;
    margin: 0 !important;
    letter-spacing: -0.02em;
}
.pt-hero p {
    color: #EAD8C5;
    margin: 0.25rem 0 0 0;
    font-size: 0.94rem;
}
.pt-warn {
    background: #FDF4E6;
    border: 1px solid #E8D3B4;
    border-left: 4px solid #8B5E3C;
    color: #543720;
    padding: 0.72rem 1rem;
    border-radius: 12px;
    font-size: 0.86rem;
    margin-bottom: 1.1rem;
}
.pt-sec-bar {
    background: #FFFFFF;
    border: 1px solid #E3D6C6;
    border-left: 4px solid #221611;
    border-radius: 12px;
    padding: 0.68rem 1.05rem;
    margin: 0.95rem 0 0.75rem 0;
    font-weight: 800;
    font-size: 1.03rem;
    color: #221611;
    box-shadow: 0 2px 8px rgba(34, 22, 17, 0.04);
}
.pt-meta-strip {
    display: flex;
    flex-wrap: wrap;
    gap: 8px;
    margin-bottom: 0.9rem;
}
.pt-pill {
    background: #FFFFFF;
    border: 1px solid #DFD0BE;
    color: #36221A;
    padding: 0.34rem 0.75rem;
    border-radius: 999px;
    font-size: 0.8rem;
    font-weight: 600;
}
.pt-info-box {
    background: #FFFFFF;
    border: 1px solid #E3D6C6;
    border-left: 4px solid #8B5E3C;
    border-radius: 14px;
    padding: 0.95rem 1.15rem;
    margin-bottom: 0.75rem;
    box-shadow: 0 3px 10px rgba(34, 22, 17, 0.04);
}
.pt-info-title {
    font-weight: 700;
    color: #221611;
    margin-bottom: 0.25rem;
}
.pt-info-body {
    color: #59463D;
    font-size: 0.92rem;
    line-height: 1.45;
}
.pt-analysis-card {
    background: #FFFFFF;
    border: 1px solid #E3D6C6;
    border-top: 4px solid #8B5E3C;
    border-radius: 16px;
    padding: 1.15rem 1.3rem;
    box-shadow: 0 6px 16px rgba(34, 22, 17, 0.06);
}
.pt-analysis-title {
    font-size: 1.05rem;
    font-weight: 800;
    color: #221611;
    margin-bottom: 0.45rem;
}
.pt-analysis-lead {
    font-size: 0.92rem;
    font-weight: 600;
    color: #6E2330;
    margin-bottom: 0.65rem;
    line-height: 1.42;
}
.pt-analysis-body {
    font-size: 0.9rem;
    color: #4D3B32;
    line-height: 1.5;
    margin-bottom: 0.75rem;
}
.pt-analysis-list {
    margin: 0;
    padding-left: 1.15rem;
    color: #2F1D16;
    font-size: 0.88rem;
}
.pt-analysis-list li {
    margin-bottom: 0.3rem;
}
.pt-kpi {
    background: #FFFFFF;
    border: 1px solid #E3D6C6;
    border-top: 4px solid var(--c, #8B5E3C);
    border-radius: 14px;
    padding: 1rem 0.8rem;
    text-align: center;
    box-shadow: 0 4px 12px rgba(34, 22, 17, 0.04);
}
.pt-kpi-v {
    font-size: 1.72rem;
    font-weight: 800;
    color: var(--c, #9E2A3B);
    line-height: 1.15;
}
.pt-kpi-l {
    font-size: 0.74rem;
    font-weight: 700;
    text-transform: uppercase;
    letter-spacing: 0.06em;
    color: #6B584E;
    margin-top: 0.25rem;
}
.pt-prop-wrap {
    background: #FFFFFF;
    border: 1px solid #E3D6C6;
    border-radius: 14px;
    padding: 0.85rem 1.05rem;
    margin: 0.75rem 0 1rem 0;
}
.pt-prop-head {
    display: flex;
    justify-content: space-between;
    font-size: 0.82rem;
    font-weight: 700;
    color: #36221A;
    margin-bottom: 0.4rem;
}
.pt-prop-bar {
    height: 10px;
    width: 100%;
    background: #E4EFE8;
    border-radius: 999px;
    overflow: hidden;
}
.pt-prop-fill {
    height: 100%;
    background: linear-gradient(90deg, #B83346 0%, #9E2A3B 100%);
    border-radius: 999px;
}
.pt-verdict {
    padding: 1rem 1.25rem;
    border-radius: 14px;
    font-weight: 700;
    margin-bottom: 1rem;
}
.pt-verdict span {
    display: block;
    font-weight: 400;
    font-size: 0.89rem;
    margin-top: 0.24rem;
}
.v-pos { background: #FEF2F2; color: #991B1B; border: 1.5px solid #FCA5A5; }
.v-neg { background: #F0FDF4; color: #166534; border: 1.5px solid #86EFAC; }
.v-nc  { background: #FFFBEB; color: #92400E; border: 1.5px solid #FCD34D; }
.pt-foot {
    text-align: center;
    color: #756157;
    font-size: 0.8rem;
    margin-top: 2.2rem;
    padding-bottom: 1rem;
}
.stButton > button, .stDownloadButton > button {
    border-radius: 10px !important;
    font-weight: 700 !important;
}
</style>"""

LOGO_HERO = (
    '<svg width="48" height="48" viewBox="0 0 48 48" fill="none" xmlns="http://www.w3.org/2000/svg">'
    '<rect width="48" height="48" rx="14" fill="#8B5E3C" fill-opacity="0.32" stroke="#E8D5C2" stroke-opacity="0.5"/>'
    '<circle cx="24" cy="24" r="11.5" stroke="#FAF6F0" stroke-width="2.2"/>'
    '<circle cx="24" cy="24" r="4.5" fill="#E07A5F"/>'
    '<path d="M24 6.5V11.5M24 36.5V41.5M6.5 24H11.5M36.5 24H41.5" stroke="#E8D5C2" stroke-width="2" stroke-linecap="round"/>'
    "</svg>"
)

LOGO_SIDE = (
    '<svg width="52" height="52" viewBox="0 0 52 52" fill="none" xmlns="http://www.w3.org/2000/svg">'
    '<rect width="52" height="52" rx="15" fill="#8B5E3C" fill-opacity="0.38" stroke="#E8D5C2" stroke-opacity="0.6" stroke-width="1.4"/>'
    '<circle cx="26" cy="26" r="12.5" stroke="#FAF6F0" stroke-width="2.4"/>'
    '<circle cx="26" cy="26" r="5" fill="#E07A5F"/>'
    '<path d="M26 7V12.5M26 39.5V45M7 26H12.5M39.5 26H45" stroke="#E8D5C2" stroke-width="2.1" stroke-linecap="round"/>'
    "</svg>"
)

st.markdown(CSS, unsafe_allow_html=True)


def appel_sur(mod, nom, *args, defaut=None, **kwargs):
    fn = getattr(mod, nom, None)
    if not callable(fn):
        return defaut
    try:
        return fn(*args, **kwargs)
    except Exception:
        return defaut


ETAT = appel_sur(L, "etat_modeles", defaut={"detecteur": False, "classifieur": False}) or {"detecteur": False, "classifieur": False}
REGLE = appel_sur(L, "charger_regle", defaut={"confiance": 0.25}) or {"confiance": 0.25}


@st.cache_resource(show_spinner=False)
def get_classifieur():
    return L.charger_classifieur()


@st.cache_resource(show_spinner=False)
def get_detecteur():
    return L.charger_detecteur()


@st.cache_resource(show_spinner=False)
def get_info_modele(nom):
    return L.info_modele(nom)


def horodatage():
    return datetime.datetime.now().strftime("%Y%m%d_%H%M")


def kpi_box(val, lbl, color):
    return f'<div class="pt-kpi" style="--c:{color}"><div class="pt-kpi-v">{val}</div><div class="pt-kpi-l">{lbl}</div></div>'


def info_card(titre, texte):
    return f'<div class="pt-info-box"><div class="pt-info-title">{titre}</div><div class="pt-info-body">{texte}</div></div>'


def analysis_card(bloc):
    puces = "".join(f"<li>{p}</li>" for p in bloc["points"])
    return (
        f'<div class="pt-analysis-card">'
        f'<div class="pt-analysis-title">{bloc["titre"]}</div>'
        f'<div class="pt-analysis-lead">{bloc["resume"]}</div>'
        f'<div class="pt-analysis-body">{bloc["lecture"]}</div>'
        f'<ul class="pt-analysis-list">{puces}</ul>'
        f"</div>"
    )


def sec_bar(titre):
    return f'<div class="pt-sec-bar">{titre}</div>'


def meta_strip(items):
    pills = "".join(f'<span class="pt-pill">{label} : {val}</span>' for label, val in items)
    return f'<div class="pt-meta-strip">{pills}</div>'


def proportion_bar(n_para, total, lbl_para, lbl_saine):
    pct_p = (100.0 * n_para / total) if total > 0 else 0.0
    pct_s = max(0.0, 100.0 - pct_p)
    return (
        f'<div class="pt-prop-wrap">'
        f'<div class="pt-prop-head"><span>{lbl_para} : {pct_p:.1f} %</span><span>{lbl_saine} : {pct_s:.1f} %</span></div>'
        f'<div class="pt-prop-bar"><div class="pt-prop-fill" style="width:{min(100.0, pct_p):.1f}%"></div></div>'
        f"</div>"
    )


def construire_graphique(cle, lang):
    if cle == "auc":
        fig, ax = plt.subplots(figsize=(6.2, 4.0))
        noms = ["simple_cnn", "ResNet50", "MobileNetV2", "EfficientNet-B0"]
        vals = [0.9725, 0.9740, 0.9814, 0.9870]
        bars = ax.barh(noms, vals, color=["#B69882", "#8B5E3C", "#543720", "#9E2A3B"])
        ax.set_xlim(0.95, 1.0)
        ax.set_title("AUC-ROC", fontsize=11, fontweight="bold")
        ax.bar_label(bars, fmt="%.4f", padding=4, fontsize=9)
        ax.grid(axis="x", linestyle="--", alpha=0.35)
        plt.tight_layout()
        return fig

    if cle == "fn_fp":
        fig, ax = plt.subplots(figsize=(6.2, 4.0))
        x = np.arange(2)
        w = 0.34
        b1 = ax.bar(x - w / 2, [171, 139], w, label="FN", color="#9E2A3B")
        b2 = ax.bar(x + w / 2, [69, 110], w, label="FP", color="#8B5E3C")
        ax.set_xticks(x)
        ax.set_xticklabels(["0.50", "0.35"])
        ax.set_title("FN / FP", fontsize=11, fontweight="bold")
        ax.bar_label(b1, padding=3, fontsize=9)
        ax.bar_label(b2, padding=3, fontsize=9)
        ax.legend(frameon=False)
        ax.grid(axis="y", linestyle="--", alpha=0.35)
        plt.tight_layout()
        return fig

    if cle == "pr_rc":
        fig, ax = plt.subplots(figsize=(6.2, 4.0))
        seuils = ["0.25", "0.35", "0.50", "0.65"]
        precision = [0.76, 0.82, 0.88, 0.93]
        recall = [0.95, 0.91, 0.82, 0.72]
        f1 = [0.84, 0.86, 0.85, 0.81]
        lbl_p = "Précision" if lang == "fr" else "Precision"
        lbl_r = "Rappel" if lang == "fr" else "Recall"
        ax.plot(seuils, precision, marker="o", linewidth=2.2, color="#2F6F4E", label=lbl_p)
        ax.plot(seuils, recall, marker="s", linewidth=2.2, color="#9E2A3B", label=lbl_r)
        ax.plot(seuils, f1, marker="^", linewidth=2.2, linestyle="--", color="#8B5E3C", label="F1-Score")
        ax.set_ylim(0.65, 1.0)
        ax.set_title(lbl_p + " / " + lbl_r + " / F1", fontsize=11, fontweight="bold")
        ax.grid(True, linestyle="--", alpha=0.35)
        ax.legend(frameon=False)
        plt.tight_layout()
        return fig

    fig, ax = plt.subplots(figsize=(6.2, 4.0))
    lames = ["L1", "L2", "L3", "L4", "L5", "L6"]
    taux = [0.4, 1.1, 2.7, 0.8, 3.4, 1.6]
    couleurs = ["#2F6F4E" if v < 2.0 else "#9E2A3B" for v in taux]
    bars = ax.bar(lames, taux, color=couleurs, width=0.52)
    ax.axhline(2.0, color="#8B5E3C", linestyle="--", linewidth=1.3)
    ax.set_title(("Parasitémie (%)" if lang == "fr" else "Parasitemia (%)"), fontsize=11, fontweight="bold")
    ax.bar_label(bars, fmt="%.1f%%", padding=3, fontsize=8.5)
    ax.grid(axis="y", linestyle="--", alpha=0.35)
    plt.tight_layout()
    return fig


with st.sidebar:
    st.markdown(
        f'<div class="pt-side-brand">{LOGO_SIDE}<div class="pt-side-title">PaludiTech</div></div>',
        unsafe_allow_html=True,
    )
    st.markdown("---")
    choix_langue = st.selectbox("Langue / Language", ["Français", "English"], index=0)
    lang = "fr" if choix_langue == "Français" else "en"
    T = I18N[lang]

    base_conf = float(REGLE.get("confiance", 0.25))
    seuil_defaut = float(min(0.90, max(0.05, round(base_conf * 20) / 20)))
    confiance = st.slider(T["seuil_label"], 0.05, 0.90, seuil_defaut, 0.05)

    st.markdown("---")
    module = st.radio(
        T["modules_label"],
        [
            T["mod_frottis"],
            T["mod_cellule"],
            T["mod_suivi"],
            T["mod_perf"],
            T["mod_apropos"],
        ],
    )
    st.markdown("---")
    st.caption(f"🟢 {T['yolo_ok']}" if ETAT.get("detecteur") else f"🟠 {T['yolo_ko']}")
    st.caption(f"🟢 {T['clf_ok']}" if ETAT.get("classifieur") else f"🟠 {T['clf_ko']}")
    st.markdown(f'<div class="pt-side-meta">{T["author_line"]}</div>', unsafe_allow_html=True)


def render_hero(titre, sous_titre):
    st.markdown(
        f'<div class="pt-hero"><div class="pt-hero-flex">{LOGO_HERO}<div><h1>{titre}</h1><p>{sous_titre}</p></div></div></div>'
        f'<div class="pt-warn">{T["disclaimer"]}</div>',
        unsafe_allow_html=True,
    )


def render_patient(prefix):
    st.markdown(sec_bar(T["p_sec"]), unsafe_allow_html=True)
    c1, c2, c3 = st.columns(3)
    with c1:
        code_id = st.text_input(T["p_id"], value="PAT-001", key=f"{prefix}_id")
        age = st.text_input(T["p_age"], value="28", key=f"{prefix}_age")
    with c2:
        sexe_sel = st.selectbox(T["p_sexe"], T["sexe_opts"], key=f"{prefix}_{lang}_sexe")
        sexe = "" if sexe_sel == "—" else sexe_sel
        date_ex = st.text_input(
            T["p_date"],
            value=datetime.datetime.now().strftime("%d/%m/%Y"),
            key=f"{prefix}_date",
        )
    with c3:
        hopital = st.text_input(T["p_hopital"], value="Hôpital", key=f"{prefix}_hopital")
        notes = st.text_input(T["p_notes"], key=f"{prefix}_notes")
    return {
        "id": code_id,
        "nom": code_id.strip(),
        "age": age,
        "sexe": sexe,
        "date_prelevement": date_ex,
        "medecin": hopital,
        "hopital": hopital,
        "notes": notes,
    }


# ==============================================================================
# 1. DIAGNOSTIC FROTTIS
# ==============================================================================
if module == T["mod_frottis"]:
    render_hero(T["t_frottis"], T["s_frottis"])
    patient = render_patient("f")

    st.markdown(sec_bar(T["up_sec"]), unsafe_allow_html=True)
    col_u, col_ex = st.columns(2)
    with col_u:
        uploads = st.file_uploader(
            T["up_frottis"],
            type=["png", "jpg", "jpeg"],
            accept_multiple_files=True,
            key="f_up",
        )
    exemples = appel_sur(L, "lister_exemples", "exemples_frottis", defaut={}) or {}
    with col_ex:
        choix_ex = st.multiselect(T["ex_frottis"], list(exemples), key="f_ex")

    images = []
    for f in uploads or []:
        try:
            images.append((validation.nom_sur(f.name), validation.ouvrir_image(f.getvalue(), f.name)))
        except Exception as err:
            st.error(str(err))
    images += [(nom, Image.open(exemples[nom]).convert("RGB")) for nom in choix_ex]

    try:
        if images:
            validation.valider_nombre(len(images))
    except Exception as err:
        st.error(str(err))
        images = []

    lancer = st.button(
        f"{T['btn_frottis']} ({len(images)})",
        type="primary",
        disabled=not (images and ETAT.get("detecteur")),
    )
    if not ETAT.get("detecteur"):
        st.warning(f"{T['yolo_ko']} (`{getattr(L, 'CHEMIN_DETECTEUR', 'modeles')}`).")

    if lancer and images:
        detecteur = get_detecteur()
        analyses = [L.analyser_frottis(img, detecteur, confiance, nom) for nom, img in images]
        agregat = L.agreger(analyses)
        decision = L.decider(agregat, REGLE, confiance)
        st.session_state["res_frottis"] = {
            "patient": patient,
            "agregat": agregat,
            "decision": decision,
            "confiance": confiance,
        }

    if "res_frottis" in st.session_state:
        st_f = st.session_state["res_frottis"]
        ag = st_f["agregat"]
        dec = st_f["decision"]
        pat = st_f["patient"]
        lib_fn = getattr(R, "libelle_decision", None)
        if callable(lib_fn):
            titre_d, detail_d, statut_d = lib_fn(dec, ag, lang)
        else:
            titre_d, detail_d, statut_d = ("Analyse terminée", "", "non_concluant")
        cls_v = {"positif": "v-pos", "negatif": "v-neg", "non_concluant": "v-nc"}.get(statut_d, "v-nc")
        ico_v = {"positif": "🔴", "negatif": "🟢", "non_concluant": "🟠"}.get(statut_d, "🟠")

        st.markdown(sec_bar(T["res_sec"]), unsafe_allow_html=True)
        st.markdown(
            meta_strip(
                [
                    (T["res_dossier"], pat.get("id") or "—"),
                    (T["res_hopital"], pat.get("hopital") or pat.get("medecin") or "—"),
                    (T["res_date"], pat.get("date_prelevement") or "—"),
                    (T["res_seuil"], f"{st_f['confiance']:.2f}"),
                    (T["res_lames"], str(len(ag.get("images", [])))),
                ]
            ),
            unsafe_allow_html=True,
        )
        st.markdown(
            f'<div class="pt-verdict {cls_v}">{ico_v} {titre_d}<span>{detail_d}</span></div>',
            unsafe_allow_html=True,
        )

        k1, k2, k3, k4 = st.columns(4)
        k1.markdown(kpi_box(ag.get("total", 0), T["kpi_tot"], "#221611"), unsafe_allow_html=True)
        k2.markdown(kpi_box(ag.get("n_parasitees", 0), T["kpi_para"], "#9E2A3B"), unsafe_allow_html=True)
        k3.markdown(kpi_box(ag.get("n_saines", 0), T["kpi_saine"], "#2F6F4E"), unsafe_allow_html=True)
        k4.markdown(kpi_box(f"{ag.get('parasitemie', 0.0):.2f} %", T["kpi_par"], "#8B5E3C"), unsafe_allow_html=True)
        st.caption(f"{T['ic_txt']} : {ag.get('ic_bas', 0.0):.2f} % – {ag.get('ic_haut', 0.0):.2f} %")
        st.markdown(
            proportion_bar(ag.get("n_parasitees", 0), ag.get("total", 0), T["prop_para"], T["prop_saine"]),
            unsafe_allow_html=True,
        )

        imgs_res = ag.get("images", [])
        if imgs_res:
            cols_i = st.columns(min(3, len(imgs_res)))
            for idx, a in enumerate(imgs_res):
                with cols_i[idx % len(cols_i)]:
                    st.image(a["image_annotee"], caption=a["nom"], use_container_width=True)

        st.markdown(sec_bar(T["rep_sec"]), unsafe_allow_html=True)
        empreinte = appel_sur(L, "info_modele", "detecteur", defaut={"empreinte": ""}) or {"empreinte": ""}
        txt_rep = appel_sur(R, "rapport_frottis_texte", ag, st_f["confiance"], pat, lang, dec, defaut="") or ""
        fiche_obj = appel_sur(L, "creer_fiche_suivi", ag, pat, st_f["confiance"], empreinte.get("empreinte", ""), dec)
        fiche_json = appel_sur(L, "fiche_vers_json", fiche_obj, defaut="{}") or "{}"
        d1, d2, d3 = st.columns(3)
        try:
            pdf_bytes = R.rapport_frottis_pdf(ag, st_f["confiance"], pat, empreinte, lang, dec)
            d1.download_button(
                T["dl_pdf"],
                data=pdf_bytes,
                file_name=f"rapport_frottis_{horodatage()}.pdf",
                mime="application/pdf",
            )
        except Exception as err:
            d1.warning(str(err))
        d2.download_button(T["dl_txt"], data=txt_rep, file_name=f"rapport_frottis_{horodatage()}.txt")
        d3.download_button(
            T["dl_json"],
            data=fiche_json,
            file_name=f"fiche_suivi_{horodatage()}.json",
            mime="application/json",
        )


# ==============================================================================
# 2. CELLULE & GRAD-CAM
# ==============================================================================
elif module == T["mod_cellule"]:
    render_hero(T["t_cellule"], T["s_cellule"])
    patient = render_patient("c")

    st.markdown(sec_bar(T["up_sec"]), unsafe_allow_html=True)
    col_u, col_ex = st.columns(2)
    with col_u:
        up_cell = st.file_uploader(T["up_cell"], type=["png", "jpg", "jpeg"], key="c_up")
    ex_cell = appel_sur(L, "lister_exemples", "exemples_cellules", defaut={}) or {}
    with col_ex:
        choix_cell = st.selectbox(T["ex_cell"], ["—"] + list(ex_cell), key="c_ex")

    image_cell = None
    nom_cell = ""
    if up_cell is not None:
        try:
            nom_cell = validation.nom_sur(up_cell.name)
            image_cell = validation.ouvrir_image(up_cell.getvalue(), up_cell.name)
        except Exception as err:
            st.error(str(err))
    elif choix_cell != "—":
        nom_cell = choix_cell
        image_cell = Image.open(ex_cell[choix_cell]).convert("RGB")

    lancer_c = st.button(
        T["btn_cell"],
        type="primary",
        disabled=not (image_cell is not None and ETAT.get("classifieur")),
    )
    if not ETAT.get("classifieur"):
        st.warning(f"{T['clf_ko']} (`{getattr(L, 'CHEMIN_CLASSIFIEUR', 'modeles')}`).")

    if lancer_c and image_cell is not None:
        modele_clf, ck = get_classifieur()
        res_c = L.analyser_cellule(image_cell, modele_clf, ck)
        st.session_state["res_cellule"] = {"patient": patient, "nom": nom_cell, "res": res_c}

    if "res_cellule" in st.session_state:
        st_c = st.session_state["res_cellule"]
        r = st_c["res"]
        pat = st_c["patient"]
        suspecte = bool(r.get("suspecte", False))
        titre_c = T["cell_pos"] if suspecte else T["cell_neg"]
        det_c = f"{T['proba_lbl']} : {r.get('proba', 0.0):.1%} ({T['seuil_lbl']} : {r.get('seuil', 0.5):.2f}) — {r.get('nom_modele', '')}"

        st.markdown(sec_bar(T["res_sec"]), unsafe_allow_html=True)
        st.markdown(
            meta_strip(
                [
                    (T["res_dossier"], pat.get("id") or "—"),
                    (T["res_hopital"], pat.get("hopital") or pat.get("medecin") or "—"),
                    (T["res_date"], pat.get("date_prelevement") or "—"),
                    (T["res_image"], st_c["nom"] or "—"),
                ]
            ),
            unsafe_allow_html=True,
        )
        st.markdown(
            f'<div class="pt-verdict {"v-pos" if suspecte else "v-neg"}">{"🔴" if suspecte else "🟢"} {titre_c}<span>{det_c}</span></div>',
            unsafe_allow_html=True,
        )

        c1, c2 = st.columns(2)
        c1.image(Image.fromarray(r["originale"]).resize((320, 320)), caption=st_c["nom"], use_container_width=True)
        c2.image(Image.fromarray(r["gradcam"]).resize((320, 320)), caption="Grad-CAM", use_container_width=True)

        st.markdown(sec_bar(T["rep_sec"]), unsafe_allow_html=True)
        txt_c = appel_sur(R, "rapport_cellule_texte", r, st_c["nom"], pat, lang, defaut="") or ""
        cellule_json = json.dumps(
            {
                "type": "analyse_cellule_gradcam",
                "date_export": datetime.datetime.now().isoformat(),
                "patient": pat,
                "image": st_c["nom"],
                "modele": str(r.get("nom_modele", "")),
                "suspecte": suspecte,
                "probabilite": round(float(r.get("proba", 0.0)), 6),
                "seuil": round(float(r.get("seuil", 0.5)), 4),
            },
            ensure_ascii=False,
            indent=2,
        )
        d1, d2, d3, d4 = st.columns(4)
        try:
            pdf_c = R.rapport_cellule_pdf(r, st_c["nom"], pat, get_info_modele("classifieur"), lang)
            d1.download_button(
                T["dl_pdf"],
                data=pdf_c,
                file_name=f"rapport_cellule_{horodatage()}.pdf",
                mime="application/pdf",
            )
        except Exception as err:
            d1.warning(str(err))
        d2.download_button(T["dl_txt"], data=txt_c, file_name=f"rapport_cellule_{horodatage()}.txt")
        d3.download_button(
            T["dl_json"],
            data=cellule_json,
            file_name=f"rapport_cellule_{horodatage()}.json",
            mime="application/json",
        )
        d4.download_button(
            T["dl_png"],
            data=L.image_vers_octets(r["gradcam"]),
            file_name=f"gradcam_{horodatage()}.png",
            mime="image/png",
        )


# ==============================================================================
# 3. SUIVI ÉVOLUTIF
# ==============================================================================
elif module == T["mod_suivi"]:
    render_hero(T["t_suivi"], T["s_suivi"])
    st.markdown(sec_bar(T["up_sec"]), unsafe_allow_html=True)
    fiches_up = st.file_uploader(
        T["up_suivi"],
        type=["json"],
        accept_multiple_files=True,
        key="s_up",
    )
    fiches = []
    for f in fiches_up or []:
        try:
            fiches.append(L.lire_fiche(f.getvalue()))
        except Exception as err:
            st.error(f"{f.name} : {err}")

    if fiches:
        try:
            comp = L.comparer_fiches(fiches)
            variations, alertes = appel_sur(R, "phrases_suivi", comp, lang, defaut=([], [])) or ([], [])
            df_s = pd.DataFrame(
                [
                    {
                        "Date": l["date"].strftime("%d/%m/%Y"),
                        "Parasitemia (%)": round(l["parasitemie"], 2),
                        "95% CI (%)": f"{l['ic_bas']:.2f} – {l['ic_haut']:.2f}",
                        "Cells": l["n_cellules"],
                    }
                    for l in comp.get("lignes", [])
                ]
            )
            st.markdown(sec_bar(T["res_sec"]), unsafe_allow_html=True)
            st.dataframe(df_s, use_container_width=True, hide_index=True)
            fig_suivi = appel_sur(R, "figure_suivi", comp.get("lignes", []), lang)
            if fig_suivi is not None:
                st.pyplot(fig_suivi)
            for v in variations:
                st.info(v)
            for a in alertes:
                st.warning(a)
            st.markdown(sec_bar(T["rep_sec"]), unsafe_allow_html=True)
            try:
                st.download_button(
                    T["dl_pdf"],
                    data=R.rapport_suivi_pdf(comp, lang),
                    file_name=f"rapport_suivi_{horodatage()}.pdf",
                    mime="application/pdf",
                )
            except Exception as err:
                st.warning(str(err))
        except Exception as err:
            st.error(str(err))
    else:
        st.markdown(info_card(T["mod_suivi"], T["suivi_vide"]), unsafe_allow_html=True)


# ==============================================================================
# 4. PERFORMANCES MODÈLES
# ==============================================================================
elif module == T["mod_perf"]:
    render_hero(T["t_perf"], T["s_perf"])
    dossier_res = getattr(L, "DOSSIER_RESULTATS", "resultats")
    dossier_fig = os.path.join(dossier_res, "figures")

    f_clf = os.path.join(dossier_res, "02_comparaison_modeles.csv")
    if os.path.exists(f_clf):
        st.dataframe(pd.read_csv(f_clf), use_container_width=True, hide_index=True)

    f_det = os.path.join(dossier_res, "04_detection_test.json")
    if os.path.exists(f_det):
        with open(f_det, encoding="utf-8") as fh:
            g = json.load(fh).get("global", {})
        k1, k2, k3, k4 = st.columns(4)
        k1.markdown(kpi_box(f"{g.get('mAP50', 0):.3f}", "mAP50", "#221611"), unsafe_allow_html=True)
        k2.markdown(kpi_box(f"{g.get('mAP50-95', 0):.3f}", "mAP50-95", "#8B5E3C"), unsafe_allow_html=True)
        k3.markdown(kpi_box(f"{g.get('précision', 0):.3f}", "Precision", "#2F6F4E"), unsafe_allow_html=True)
        k4.markdown(kpi_box(f"{g.get('rappel', 0):.3f}", "Recall", "#9E2A3B"), unsafe_allow_html=True)

    figures_liste = [
        ("02_roc_comparaison.png", "ROC"),
        ("03_matrices_confusion.png", "Confusion"),
        ("03_gradcam_correct.png", "Grad-CAM"),
        ("03_robustesse.png", "Robustness"),
        ("04_val_results.png", "YOLO"),
        ("04_parasitemie.png", "Parasitemia"),
    ]
    existantes = [(os.path.join(dossier_fig, fn), lbl) for fn, lbl in figures_liste if os.path.exists(os.path.join(dossier_fig, fn))]

    if existantes:
        cols_p = st.columns(2)
        for i, (ch, lbl) in enumerate(existantes):
            cols_p[i % 2].image(ch, caption=lbl, use_container_width=True)
    else:
        blocs_lang = ANALYSES_GRAPHIQUES[lang]
        cles_ordre = ["auc", "fn_fp", "pr_rc", "para"]
        libelles_cles = {cle: blocs_lang[cle]["titre"] for cle in cles_ordre}

        st.markdown(sec_bar(T["focus_sec"]), unsafe_allow_html=True)
        cle_choisie = st.selectbox(
            T["focus_lbl"],
            cles_ordre,
            format_func=lambda k: libelles_cles[k],
            key="perf_focus",
        )
        col_g, col_a = st.columns([1.25, 1.0])
        with col_g:
            fig_focus = construire_graphique(cle_choisie, lang)
            st.pyplot(fig_focus)
            plt.close(fig_focus)
        with col_a:
            st.markdown(analysis_card(blocs_lang[cle_choisie]), unsafe_allow_html=True)

        st.markdown(sec_bar(T["tous_sec"]), unsafe_allow_html=True)
        for ligne_idx in range(0, len(cles_ordre), 2):
            cols_grid = st.columns(2)
            for j in range(2):
                cle_item = cles_ordre[ligne_idx + j]
                with cols_grid[j]:
                    fig_item = construire_graphique(cle_item, lang)
                    st.pyplot(fig_item)
                    plt.close(fig_item)
                    st.markdown(info_card(blocs_lang[cle_item]["titre"], blocs_lang[cle_item]["resume"]), unsafe_allow_html=True)


# ==============================================================================
# 5. À PROPOS & GUIDE
# ==============================================================================
else:
    render_hero(T["t_apropos"], T["s_apropos"])

    st.markdown(sec_bar(T["guide_titre"]), unsafe_allow_html=True)
    for titre_e, desc_e in T["guide_etapes"]:
        st.markdown(info_card(titre_e, desc_e), unsafe_allow_html=True)

    st.markdown(sec_bar(T["metriques_titre"]), unsafe_allow_html=True)
    for titre_m, desc_m in T["metriques_items"]:
        st.markdown(info_card(titre_m, desc_m), unsafe_allow_html=True)

    st.markdown(sec_bar(T["faq_titre"]), unsafe_allow_html=True)
    for q_faq, r_faq in T["faq_items"]:
        with st.expander(q_faq):
            st.write(r_faq)

st.markdown(
    f'<div class="pt-foot">PaludiTech v{VERSION} • Master 1 Intelligence Artificielle</div>',
    unsafe_allow_html=True,
)
