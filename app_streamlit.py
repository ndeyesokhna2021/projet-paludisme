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
        "s_perf": "Métriques d'évaluation, courbes comparatives et diagrammes de performance",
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
        "suivi_vide": "Déposez au moins deux fiches .json issues de vos analyses pour comparer l'évolution.",
        "yolo_ok": "Détecteur YOLO disponible",
        "yolo_ko": "Détecteur YOLO absent",
        "clf_ok": "Classifieur CNN disponible",
        "clf_ko": "Classifieur CNN absent",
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
        "s_perf": "Evaluation metrics, comparative curves and performance charts",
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
        "suivi_vide": "Upload at least two .json follow-up files generated from smear analyses to track progression.",
        "yolo_ok": "YOLO detector ready",
        "yolo_ko": "YOLO detector missing",
        "clf_ok": "CNN classifier ready",
        "clf_ko": "CNN classifier missing",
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

CSS = """<style>
#MainMenu, footer {visibility: hidden;}
.stApp {
    background: #F6F3EE;
    color: #261914;
    font-family: "Inter", "Segoe UI", system-ui, sans-serif;
}
.block-container {
    padding-top: 1.1rem;
    max-width: 1240px;
}
section[data-testid="stSidebar"] {
    background: linear-gradient(180deg, #221611 0%, #36221A 100%);
    border-right: 1px solid #4A3127;
}
section[data-testid="stSidebar"] label,
section[data-testid="stSidebar"] .stMarkdown,
section[data-testid="stSidebar"] .stCaption,
section[data-testid="stSidebar"] p,
section[data-testid="stSidebar"] span {
    color: #F6ECE2 !important;
}
section[data-testid="stSidebar"] hr {
    border-color: rgba(246, 236, 226, 0.16) !important;
}
.pt-hero {
    background: linear-gradient(120deg, #221611 0%, #462F24 55%, #8B5E3C 100%);
    color: #FAF6F0;
    padding: 1.5rem 1.85rem;
    border-radius: 18px;
    margin-bottom: 0.85rem;
    border: 1px solid rgba(235, 214, 192, 0.28);
    box-shadow: 0 12px 26px rgba(34, 22, 17, 0.16);
}
.pt-hero-flex {
    display: flex;
    align-items: center;
    gap: 15px;
}
.pt-hero h1 {
    color: #FAF6F0 !important;
    font-size: 1.62rem !important;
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
    border-left: 4px solid #9A5B34;
    border: 1px solid #EBD6B7;
    border-left-width: 4px;
    color: #543720;
    padding: 0.72rem 1rem;
    border-radius: 12px;
    font-size: 0.86rem;
    margin-bottom: 1.1rem;
}
.pt-panel {
    background: #FFFFFF;
    border: 1px solid #E5D9CA;
    border-radius: 16px;
    padding: 1.15rem 1.35rem;
    margin-bottom: 1.1rem;
    box-shadow: 0 4px 14px rgba(34, 22, 17, 0.05);
}
.pt-meta-strip {
    display: flex;
    flex-wrap: wrap;
    gap: 8px;
    margin-bottom: 0.9rem;
}
.pt-pill {
    background: #FAF6F0;
    border: 1px solid #DFD0BE;
    color: #36221A;
    padding: 0.34rem 0.75rem;
    border-radius: 999px;
    font-size: 0.8rem;
    font-weight: 600;
}
.pt-info-box {
    background: #FFFFFF;
    border: 1px solid #E5D9CA;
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
.pt-kpi {
    background: #FFFFFF;
    border: 1px solid #E5D9CA;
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
    border: 1px solid #E5D9CA;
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
.pt-side-brand {
    display: flex;
    align-items: center;
    gap: 11px;
    margin-bottom: 0.35rem;
}
.pt-side-title {
    font-weight: 800;
    font-size: 1.22rem;
    color: #FAF6F0;
    letter-spacing: -0.01em;
}
.pt-side-meta {
    font-size: 0.78rem;
    color: #D8C3B0 !important;
    margin-top: 0.5rem;
    line-height: 1.35;
}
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
    '<svg width="44" height="44" viewBox="0 0 44 44" fill="none" xmlns="http://www.w3.org/2000/svg">'
    '<rect width="44" height="44" rx="12" fill="#8B5E3C" fill-opacity="0.28" stroke="#E8D5C2" stroke-opacity="0.45"/>'
    '<circle cx="22" cy="22" r="10.5" stroke="#FAF6F0" stroke-width="2"/>'
    '<circle cx="22" cy="22" r="4" fill="#E07A5F"/>'
    '<path d="M22 6V10.5M22 33.5V38M6 22H10.5M33.5 22H38" stroke="#E8D5C2" stroke-width="1.8" stroke-linecap="round"/>'
    "</svg>"
)

LOGO_SIDE = (
    '<svg width="36" height="36" viewBox="0 0 44 44" fill="none" xmlns="http://www.w3.org/2000/svg">'
    '<rect width="44" height="44" rx="11" fill="#8B5E3C" fill-opacity="0.35" stroke="#E8D5C2" stroke-opacity="0.5"/>'
    '<circle cx="22" cy="22" r="10.5" stroke="#FAF6F0" stroke-width="2"/>'
    '<circle cx="22" cy="22" r="4" fill="#E07A5F"/>'
    "</svg>"
)

st.markdown(CSS, unsafe_allow_html=True)

ETAT = L.etat_modeles()
REGLE = L.charger_regle()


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


with st.sidebar:
    st.markdown(
        f'<div class="pt-side-brand">{LOGO_SIDE}<div class="pt-side-title">PaludiTech</div></div>',
        unsafe_allow_html=True,
    )
    st.markdown("---")
    choix_langue = st.selectbox("Langue / Language", ["Français", "English"], index=0)
    lang = "fr" if choix_langue == "Français" else "en"
    T = I18N[lang]

    seuil_defaut = float(min(0.90, max(0.05, round(REGLE["confiance"] * 20) / 20)))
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
    st.caption(f"🟢 {T['yolo_ok']}" if ETAT["detecteur"] else f"🟠 {T['yolo_ko']}")
    st.caption(f"🟢 {T['clf_ok']}" if ETAT["classifieur"] else f"🟠 {T['clf_ko']}")
    st.markdown(f'<div class="pt-side-meta">{T["author_line"]}</div>', unsafe_allow_html=True)


def render_hero(titre, sous_titre):
    st.markdown(
        f'<div class="pt-hero"><div class="pt-hero-flex">{LOGO_HERO}<div><h1>{titre}</h1><p>{sous_titre}</p></div></div></div>'
        f'<div class="pt-warn">{T["disclaimer"]}</div>',
        unsafe_allow_html=True,
    )


def render_patient(prefix):
    st.markdown(f"#### {T['p_sec']}")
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
    st.markdown("---")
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

    st.markdown(f"#### {T['up_sec']}")
    col_u, col_ex = st.columns(2)
    with col_u:
        uploads = st.file_uploader(
            T["up_frottis"],
            type=["png", "jpg", "jpeg"],
            accept_multiple_files=True,
            key="f_up",
        )
    exemples = L.lister_exemples("exemples_frottis")
    with col_ex:
        choix_ex = st.multiselect(T["ex_frottis"], list(exemples), key="f_ex")

    images = []
    for f in uploads or []:
        try:
            images.append((validation.nom_sur(f.name), validation.ouvrir_image(f.getvalue(), f.name)))
        except validation.ErreurValidation as err:
            st.error(str(err))
    images += [(nom, Image.open(exemples[nom]).convert("RGB")) for nom in choix_ex]

    try:
        if images:
            validation.valider_nombre(len(images))
    except validation.ErreurValidation as err:
        st.error(str(err))
        images = []

    lancer = st.button(
        f"{T['btn_frottis']} ({len(images)})",
        type="primary",
        disabled=not (images and ETAT["detecteur"]),
    )
    if not ETAT["detecteur"]:
        st.warning(f"{T['yolo_ko']} (`{L.CHEMIN_DETECTEUR}`).")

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
        titre_d, detail_d, statut_d = R.libelle_decision(dec, ag, lang)
        cls_v = {"positif": "v-pos", "negatif": "v-neg", "non_concluant": "v-nc"}[statut_d]
        ico_v = {"positif": "🔴", "negatif": "🟢", "non_concluant": "🟠"}[statut_d]

        st.markdown(f"### {T['res_sec']}")
        st.markdown(
            meta_strip(
                [
                    (T["res_dossier"], pat.get("id") or "—"),
                    (T["res_hopital"], pat.get("hopital") or pat.get("medecin") or "—"),
                    (T["res_date"], pat.get("date_prelevement") or "—"),
                    (T["res_seuil"], f"{st_f['confiance']:.2f}"),
                    (T["res_lames"], str(len(ag["images"]))),
                ]
            ),
            unsafe_allow_html=True,
        )
        st.markdown(
            f'<div class="pt-verdict {cls_v}">{ico_v} {titre_d}<span>{detail_d}</span></div>',
            unsafe_allow_html=True,
        )

        k1, k2, k3, k4 = st.columns(4)
        k1.markdown(kpi_box(ag["total"], T["kpi_tot"], "#221611"), unsafe_allow_html=True)
        k2.markdown(kpi_box(ag["n_parasitees"], T["kpi_para"], "#9E2A3B"), unsafe_allow_html=True)
        k3.markdown(kpi_box(ag["n_saines"], T["kpi_saine"], "#2F6F4E"), unsafe_allow_html=True)
        k4.markdown(kpi_box(f"{ag['parasitemie']:.2f} %", T["kpi_par"], "#8B5E3C"), unsafe_allow_html=True)
        st.caption(f"{T['ic_txt']} : {ag['ic_bas']:.2f} % – {ag['ic_haut']:.2f} %")
        st.markdown(
            proportion_bar(ag["n_parasitees"], ag["total"], T["prop_para"], T["prop_saine"]),
            unsafe_allow_html=True,
        )

        cols_i = st.columns(min(3, max(1, len(ag["images"]))))
        for idx, a in enumerate(ag["images"]):
            with cols_i[idx % len(cols_i)]:
                st.image(a["image_annotee"], caption=a["nom"], use_container_width=True)

        st.markdown(f"### {T['rep_sec']}")
        empreinte = get_info_modele("detecteur")
        txt_rep = R.rapport_frottis_texte(ag, st_f["confiance"], pat, lang, dec)
        fiche_json = L.fiche_vers_json(L.creer_fiche_suivi(ag, pat, st_f["confiance"], empreinte["empreinte"], dec))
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

    st.markdown(f"#### {T['up_sec']}")
    col_u, col_ex = st.columns(2)
    with col_u:
        up_cell = st.file_uploader(T["up_cell"], type=["png", "jpg", "jpeg"], key="c_up")
    ex_cell = L.lister_exemples("exemples_cellules")
    with col_ex:
        choix_cell = st.selectbox(T["ex_cell"], ["—"] + list(ex_cell), key="c_ex")

    image_cell = None
    nom
