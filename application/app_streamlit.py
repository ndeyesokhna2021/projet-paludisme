"""
app_streamlit.py  —  Interface web soignée du système d'aide au dépistage du paludisme (Streamlit).

Lancement en local (depuis le dossier du projet) :
    streamlit run application/app_streamlit.py
Lancement sur Colab : voir notebooks/05_application_demo.ipynb

4 onglets :
  1. Frottis complet   : détection YOLO, comptage, parasitémie, téléchargement du résultat
  2. Cellule isolée    : classification + carte de chaleur Grad-CAM
  3. Performances      : tableaux et figures issus de VOS exécutions (lus dans resultats/)
  4. À propos          : méthode, données, limites
"""
import os
import sys
import json
import datetime

RACINE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if RACINE not in sys.path:
    sys.path.insert(0, RACINE)

import pandas as pd
import streamlit as st
from PIL import Image

from application import logique as L
from application import rapport_pdf as R
from application import validation
from application.version import VERSION
from application.textes import LANGUES

# --------------------------------------------------------------------------------------
# Configuration de la page (doit être la PREMIÈRE commande Streamlit)
# --------------------------------------------------------------------------------------
st.set_page_config(page_title="Dépistage du paludisme — IA", page_icon="🔬", layout="wide")

CSS = """
<style>
#MainMenu {visibility: hidden;}
footer {visibility: hidden;}
.stApp { background: linear-gradient(180deg, #ecfeff 0%, #ffffff 35%); }
.block-container { padding-top: 1.6rem; max-width: 1250px; }

/* Bandeau d'en-tête */
.hero { background: linear-gradient(120deg, #0f172a 0%, #0e7490 58%, #14b8a6 100%);
        border-radius: 22px; padding: 34px 40px; margin-bottom: 18px;
        box-shadow: 0 14px 34px rgba(14,116,144,.35); }
.hero h1 { color: #ffffff !important; font-size: 2.35rem; font-weight: 800; margin: 0 0 8px 0; letter-spacing: -.5px; }
.hero p { color: #e0f2fe; font-size: 1.08rem; margin: 0 0 16px 0; }
.pill { display: inline-block; background: rgba(255,255,255,.16); border: 1px solid rgba(255,255,255,.38);
        color: #ffffff; padding: 5px 14px; border-radius: 999px; font-size: .84rem; font-weight: 700; margin: 0 8px 8px 0; }

/* Avertissement */
.alerte { background: #fffbeb; border-left: 6px solid #f59e0b; padding: 12px 18px; border-radius: 12px;
          color: #78350f; font-size: .94rem; margin-bottom: 16px; }

/* Cartes */
.carte { background: #ffffff; border-radius: 18px; padding: 20px 22px; border: 1px solid #e2e8f0;
         box-shadow: 0 6px 20px rgba(15,23,42,.07); height: 100%; }
.carte h4 { margin: 0 0 8px 0; color: #0f172a; font-weight: 800; }
.carte p, .carte li { color: #334155; font-size: .95rem; }
.titre-section { font-size: 1.35rem; font-weight: 800; color: #0f172a; margin: 8px 0 12px 0; }

/* Indicateurs chiffrés */
.kpi { background: #ffffff; border-radius: 18px; padding: 20px 12px; text-align: center;
       border: 1px solid #e2e8f0; border-top: 6px solid var(--c); box-shadow: 0 6px 20px rgba(15,23,42,.08); }
.kpi .val { font-size: 2.5rem; font-weight: 800; color: var(--c); line-height: 1.1; }
.kpi .lab { font-size: .78rem; text-transform: uppercase; letter-spacing: .09em; color: #64748b; font-weight: 700; margin-top: 6px; }

/* Barres */
.barre { display: flex; height: 24px; border-radius: 999px; overflow: hidden; background: #e2e8f0; }
.barre .rouge { background: linear-gradient(90deg, #ef4444, #dc2626); }
.barre .vert { background: linear-gradient(90deg, #22c55e, #16a34a); }
.legende { display: flex; justify-content: space-between; font-size: .85rem; color: #475569; margin-top: 6px; font-weight: 600; }
.jauge { position: relative; height: 26px; border-radius: 999px; background: #e2e8f0; }
.jauge .rempli { height: 100%; border-radius: 999px; }
.jauge .repere { position: absolute; top: -5px; width: 3px; height: 36px; background: #0f172a; border-radius: 2px; }

/* Verdicts */
.verdict { border-radius: 18px; padding: 20px 24px; font-size: 1.35rem; font-weight: 800; margin-bottom: 12px; }
.verdict small { display: block; font-size: .95rem; font-weight: 500; margin-top: 4px; }
.verdict.rouge { background: #fef2f2; color: #991b1b; border: 2px solid #fca5a5; }
.verdict.vert { background: #f0fdf4; color: #166534; border: 2px solid #86efac; }
.verdict.ambre { background: #fffbeb; color: #92400e; border: 2px solid #fcd34d; }
.degrade { height: 14px; border-radius: 999px; background: linear-gradient(90deg, #1e3a8a, #06b6d4, #facc15, #dc2626); margin-top: 6px; }

/* Badges de qualité */
.badge { display: inline-block; padding: 4px 12px; border-radius: 999px; font-weight: 700; font-size: .82rem; }
.badge.ok { background: #dcfce7; color: #166534; }
.badge.warn { background: #fef3c7; color: #92400e; }
.msg-q { font-size: .8rem; color: #92400e; margin-top: 4px; line-height: 1.25; }

/* Boutons */
.stButton > button, .stDownloadButton > button {
    width: 100%; border: none; border-radius: 14px; font-weight: 800; font-size: 1.05rem; padding: .75rem 1rem;
    background: linear-gradient(90deg, #0e7490, #14b8a6); box-shadow: 0 8px 18px rgba(14,116,144,.32); transition: all .15s ease; }
.stButton > button *, .stDownloadButton > button * { color: #ffffff !important; }
.stButton > button:hover, .stDownloadButton > button:hover { transform: translateY(-2px); box-shadow: 0 12px 24px rgba(14,116,144,.42); border: none; }
.stDownloadButton > button { background: linear-gradient(90deg, #334155, #475569); box-shadow: 0 8px 18px rgba(51,65,85,.28); }

/* Onglets */
.stTabs [data-baseweb="tab-list"] { gap: 8px; }
.stTabs [data-baseweb="tab"] { font-weight: 800; font-size: 1.04rem; padding: 10px 18px; border-radius: 12px 12px 0 0; }

/* Barre latérale */
section[data-testid="stSidebar"] { background: linear-gradient(180deg, #cffafe 0%, #f0fdfa 100%); }
.pied { text-align: center; color: #64748b; font-size: .85rem; margin: 30px 0 8px 0; }
</style>
"""
st.markdown(CSS, unsafe_allow_html=True)


def html(contenu):
    """Affiche du HTML. On retire l'indentation : en Markdown, 4 espaces de début de ligne = bloc de code."""
    st.markdown(nettoyer(contenu), unsafe_allow_html=True)


def nettoyer(contenu):
    """Version nettoyée d'un bloc HTML (sans indentation)."""
    return "".join(ligne.strip() for ligne in contenu.strip().splitlines())


def kpi(valeur, libelle, couleur):
    return f'<div class="kpi" style="--c:{couleur}"><div class="val">{valeur}</div><div class="lab">{libelle}</div></div>'


# --------------------------------------------------------------------------------------
# Chargement des modèles (mis en cache : chargés une seule fois)
# --------------------------------------------------------------------------------------
@st.cache_resource(show_spinner=False)
def get_classifieur():
    return L.charger_classifieur()


@st.cache_resource(show_spinner=False)
def get_detecteur():
    return L.charger_detecteur()


ETAT = L.etat_modeles()
REGLE = L.charger_regle()      # règle de décision patient (calibrée par le notebook 4, sinon valeurs indicatives)


@st.cache_resource(show_spinner=False)
def get_info_modele(nom):
    return L.info_modele(nom)         # empreinte du modèle, calculée une seule fois


def horodatage():
    return datetime.datetime.now().strftime("%Y%m%d_%H%M")

# --------------------------------------------------------------------------------------
# Barre latérale
# --------------------------------------------------------------------------------------
with st.sidebar:
    st.markdown("## 🔬 Paludisme IA")
    st.markdown("**Paramètres de détection**")
    confiance = st.slider("Seuil de confiance", 0.05, 0.90, float(min(0.90, max(0.05, round(REGLE["confiance"] * 20) / 20))), 0.05,
                          help="Bas : on détecte plus de parasites mais avec plus de fausses alertes. "
                               "Haut : moins de fausses alertes mais plus de cas manqués. "
                               "En dépistage, on préfère un seuil bas.")
    st.caption(("✅ Règle de décision calibrée sur vos données. " if REGLE["calibree"] else
                "⚠️ Règle de décision INDICATIVE (non calibrée) : exécutez la cellule de calibration du notebook 4. ")
               + f"Dépistage positif si au moins {REGLE['min_parasitees']} cellule(s) parasitée(s) sont détectée(s) "
                 f"(confiance ≥ {REGLE['confiance']:.2f}). Pour appliquer cette règle telle qu'elle a été validée, gardez ce seuil.")
    st.markdown("---")
    langue_choisie = st.selectbox("🌍 Langue du rapport", list(LANGUES.values()), key="langue_rapport",
                                  help="Langue du rapport PDF et du rapport texte (l'interface reste en français).")
    LANGUE = [code for code, nom in LANGUES.items() if nom == langue_choisie][0]
    with st.expander("🧾 Informations du rapport (facultatif)"):
        st.caption("Ces informations sont intégrées au rapport PDF. Elles ne sont enregistrées dans aucune base de données.")
        st.text_input("Nom / identifiant du patient", key="pat_nom")
        st.text_input("Âge", key="pat_age")
        st.selectbox("Sexe", ["", "Féminin", "Masculin", "Autre / non précisé"], key="pat_sexe")
        st.text_input("Date du prélèvement (jj/mm/aaaa)", key="pat_date")
        st.text_input("Médecin / structure", key="pat_medecin")
        st.text_area("Contexte clinique / notes", key="pat_notes", height=110)
    st.markdown("---")
    st.markdown("**État du système**")
    st.markdown(("✅" if ETAT["detecteur"] else "❌") + " Détecteur YOLO (frottis)")
    st.markdown(("✅" if ETAT["classifieur"] else "❌") + " Classifieur CNN (cellule)")
    st.markdown("⚡ Calcul : " + ("GPU" if str(L.APPAREIL) == "cuda" else "processeur (CPU)"))
    st.markdown("📴 Fonctionne **sans connexion internet**")
    st.markdown("---")
    st.markdown("**Mode d'emploi**")
    st.markdown("1. Choisissez un onglet  \n2. Déposez une image ou prenez un exemple  \n"
                "3. Cliquez sur le bouton d'analyse  \n4. Lisez et téléchargez le résultat")

PATIENT = {"nom": st.session_state.get("pat_nom", ""), "age": st.session_state.get("pat_age", ""),
           "sexe": st.session_state.get("pat_sexe", ""), "date_prelevement": st.session_state.get("pat_date", ""),
           "medecin": st.session_state.get("pat_medecin", ""), "notes": st.session_state.get("pat_notes", "")}

# --------------------------------------------------------------------------------------
# En-tête
# --------------------------------------------------------------------------------------
html("""
<div class="hero">
  <h1>🔬 Système intelligent d'aide au dépistage du paludisme</h1>
  <p>Analyse automatique d'images de frottis sanguins par deep learning et vision par ordinateur.</p>
  <span class="pill">🧠 Deep Learning</span><span class="pill">👁️ Vision par ordinateur</span>
  <span class="pill">🎯 Détection YOLOv8</span><span class="pill">🔥 Explicabilité Grad-CAM</span>
  <span class="pill">🩸 Frottis sanguins</span>
</div>
""")
html("""
<div class="alerte"><b>⚠️ Outil d'aide à la décision, pas un diagnostic.</b> Les résultats doivent toujours être
validés par un microscopiste ou un professionnel de santé. Projet académique, sans validation clinique.</div>
""")



def carte_modele_manquant(nom_modele, notebook):
    html(f"""
    <div class="carte"><h4>🚧 Modèle {nom_modele} introuvable</h4>
    <p>Ce modèle est créé par le <b>{notebook}</b>. Exécutez ce notebook, puis rechargez cette page.</p>
    <p>Dossier attendu : <code>{L.DOSSIER_MODELES}</code></p></div>
    """)


def choisir_images(prefixe, sous_dossier, libelle_depot, multiple=True):
    """Zone de dépôt + exemples. Renvoie une liste de tuples (nom, image PIL)."""
    col_a, col_b = st.columns(2)
    with col_a:
        fichiers = st.file_uploader(libelle_depot, type=["png", "jpg", "jpeg"], accept_multiple_files=multiple, key=f"up_{prefixe}")
    exemples = L.lister_exemples(sous_dossier)
    with col_b:
        if multiple:
            choix = st.multiselect("…ou choisissez des images d'exemple", list(exemples), key=f"ex_{prefixe}")
        else:
            choix = st.selectbox("…ou choisissez une image d'exemple", ["— aucun —"] + list(exemples), key=f"ex_{prefixe}")
            choix = [] if choix == "— aucun —" else [choix]
        if not exemples:
            st.caption("Aucun exemple trouvé (ils sont créés par les notebooks 3 et 4).")
    if not multiple:
        fichiers = [fichiers] if fichiers is not None else []
    images = []
    for f in (fichiers or []):
        try:
            images.append((validation.nom_sur(f.name), validation.ouvrir_image(f.getvalue(), f.name)))
        except validation.ErreurValidation as erreur:
            st.error(str(erreur))
    images += [(nom, Image.open(exemples[nom]).convert("RGB")) for nom in choix]
    try:
        if images:
            validation.valider_nombre(len(images))
    except validation.ErreurValidation as erreur:
        st.error(str(erreur))
        return []
    return images


def carte_qualite(images, type_image):
    """Affiche une vignette et un badge de qualité par image. Renvoie la liste des évaluations."""
    evaluations = [L.evaluer_qualite(img, type_image, "fr") for _, img in images]
    html('<div class="titre-section">🔎 Contrôle automatique de la qualité</div>')
    colonnes = st.columns(min(4, len(images)))
    for i, ((nom, img), ev) in enumerate(zip(images, evaluations)):
        with colonnes[i % len(colonnes)]:
            miniature = img.copy()
            miniature.thumbnail((300, 300))
            st.image(miniature, caption=nom)
            if ev["codes"]:
                html('<span class="badge warn">⚠️ À vérifier</span><div class="msg-q">' + "<br>".join(ev["messages"]) + '</div>')
            else:
                html('<span class="badge ok">✅ Qualité correcte</span>')
    return evaluations


def phrase_ic(ag):
    return (f"Parasitémie cumulée : <b>{ag['parasitemie']:.2f} %</b> — intervalle de confiance à 95 % : "
            f"<b>{ag['ic_bas']:.2f} à {ag['ic_haut']:.2f} %</b> (sur {ag['total']} cellules, {ag['n_images']} image(s)). "
            "Moins il y a de cellules comptées, plus l'estimation est incertaine.")


# --------------------------------------------------------------------------------------
# Onglets
# --------------------------------------------------------------------------------------
onglet1, onglet2, onglet_suivi, onglet3, onglet4 = st.tabs(
    ["🩸  Frottis complet", "🧫  Cellule isolée", "📈  Suivi du patient", "📊  Performances", "ℹ️  À propos"])

# ======================================  ONGLET 1 : FROTTIS COMPLET  =====================================
with onglet1:
    html('<div class="titre-section">🩸 Analyse de frottis sanguins (une ou plusieurs images du même patient)</div>')
    if not ETAT["detecteur"]:
        carte_modele_manquant("de détection", "notebook 4")
    else:
        images = choisir_images("frottis", "exemples_frottis", "Déposez une ou plusieurs images de frottis (PNG ou JPG)")
        if not images:
            html('<div class="carte"><h4>👆 Commencez ici</h4><p>Déposez une ou plusieurs images de frottis (plusieurs champs '
                 'du même patient) ou choisissez des exemples. Le système vérifie la qualité des images, localise chaque cellule, '
                 'repère celles qui sont parasitées et calcule la parasitémie cumulée (pourcentage de globules rouges infectés).</p></div>')
        else:
            carte_qualite(images, "frottis")
            cle = tuple((nom, img.size) for nom, img in images)
            st.write("")
            lancer = st.button(f"🚀 Lancer l'analyse ({len(images)} image{'s' if len(images) > 1 else ''})", key="btn_frottis")
            st.caption(f"Seuil de confiance : {confiance:.2f} (réglable dans la barre latérale)")
            if lancer:
                detecteur = get_detecteur()
                barre = st.progress(0.0, text="Analyse en cours…")
                analyses = []
                for i, (nom, img) in enumerate(images):
                    analyses.append(L.analyser_frottis(img, detecteur, confiance, nom))
                    barre.progress((i + 1) / len(images), text=f"Image {i + 1} / {len(images)} analysée")
                barre.empty()
                st.session_state["frottis"] = {"cle": cle, "agregat": L.agreger(analyses), "conf": confiance}

            memo = st.session_state.get("frottis")
            if memo and memo["cle"] == cle:
                ag, analyses = memo["agregat"], memo["agregat"]["images"]
                n_p, n_s, total = ag["n_parasitees"], ag["n_saines"], ag["total"]
                decision = L.decider(ag, REGLE, memo["conf"])
                titre_d, detail_d, statut_d = R.libelle_decision(decision, ag, "fr")
                classe_d = {"positif": "rouge", "negatif": "vert", "non_concluant": "ambre"}[statut_d]
                icone_d = {"positif": "🔴", "negatif": "🟢", "non_concluant": "🟠"}[statut_d]
                st.markdown("---")
                html('<div class="titre-section">🩺 Résultat du dépistage</div>')
                html(f'<div class="verdict {classe_d}">{icone_d} {titre_d}<small>{detail_d}</small></div>')
                st.caption("Outil d'aide au dépistage : ce résultat ne constitue pas un diagnostic et doit être confirmé par un professionnel de santé.")
                html('<div class="titre-section">📋 Détails</div>')
                c1, c2, c3, c4 = st.columns(4)
                c1.markdown(kpi(total, "Cellules détectées", "#0e7490"), unsafe_allow_html=True)
                c2.markdown(kpi(n_p, "Parasitées", "#dc2626"), unsafe_allow_html=True)
                c3.markdown(kpi(n_s, "Saines", "#16a34a"), unsafe_allow_html=True)
                c4.markdown(kpi(f"{ag['parasitemie']:.2f} %", "Parasitémie estimée", "#7c3aed"), unsafe_allow_html=True)
                st.write("")
                if total > 0:
                    part_p = 100 * n_p / total
                    html(f"""
                    <div class="carte"><b>Répartition des cellules détectées</b>
                    <div class="barre" style="margin-top:10px">
                      <div class="rouge" style="width:{part_p:.3f}%"></div><div class="vert" style="width:{100 - part_p:.3f}%"></div>
                    </div>
                    <div class="legende"><span>🔴 Parasitées : {n_p} ({part_p:.2f} %)</span><span>🟢 Saines : {n_s}</span></div>
                    <p style="margin-top:10px">{phrase_ic(ag)}</p></div>
                    """)
                    st.write("")
                if ag["n_images_attention"]:
                    html(f'<div class="alerte"><b>⚠️ Qualité d\'image :</b> {ag["n_images_attention"]} image(s) sur {ag["n_images"]} '
                         'signalée(s) comme à vérifier : les résultats correspondants sont à interpréter avec prudence.</div>')
                if ag["n_images"] > 1:
                    tableau = pd.DataFrame([{"Image": a["nom"], "Cellules": a["n_parasitees"] + a["n_saines"], "Parasitées": a["n_parasitees"],
                                             "Parasitémie (%)": round(a["parasitemie"], 2),
                                             "Qualité": "À vérifier" if a["qualite"]["codes"] else "Correcte"} for a in analyses])
                    st.dataframe(tableau, hide_index=True)
                    with st.expander(f"🖼️ Voir les {ag['n_images']} images annotées"):
                        colonnes = st.columns(2)
                        for i, a in enumerate(analyses):
                            colonnes[i % 2].image(a["image_annotee"], caption=a["nom"])
                else:
                    st.image(analyses[0]["image_annotee"], caption="Détections : rouge = parasitée (avec son score), vert = saine")

                st.markdown("---")
                html('<div class="titre-section">📄 Rapports à télécharger</div>')
                st.caption("Les informations saisies dans la barre latérale (patient, médecin, notes) et la langue choisie sont intégrées au rapport PDF.")
                empreinte = get_info_modele("detecteur")
                rapport_txt = R.rapport_frottis_texte(ag, memo["conf"], PATIENT, LANGUE, decision)
                fiche = L.fiche_vers_json(L.creer_fiche_suivi(ag, PATIENT, memo["conf"], empreinte["empreinte"], decision))
                d1, d2, d3, d4 = st.columns(4)
                try:
                    pdf = R.rapport_frottis_pdf(ag, memo["conf"], PATIENT, empreinte, LANGUE, decision)
                    d1.download_button("📄 Rapport PDF", pdf, file_name=f"rapport_frottis_{horodatage()}.pdf", mime="application/pdf")
                except Exception as erreur:
                    d1.warning(f"Le PDF n'a pas pu être généré : {erreur}")
                d2.download_button("📝 Texte (.txt)", rapport_txt, file_name=f"rapport_frottis_{horodatage()}.txt")
                d3.download_button("💾 Fiche de suivi", fiche, file_name=f"fiche_suivi_{horodatage()}.json", mime="application/json")
                if ag["n_images"] == 1:
                    d4.download_button("🖼️ Image annotée", L.image_vers_octets(analyses[0]["image_annotee"]),
                                       file_name="frottis_annote.png", mime="image/png")
                else:
                    d4.download_button("🖼️ Images (zip)", L.zip_images_annotees(analyses), file_name="frottis_annotes.zip", mime="application/zip")
                st.caption("💾 La **fiche de suivi** est un petit fichier chiffré (sans image ni notes) à conserver : déposez-la plus tard "
                           "dans l'onglet « Suivi du patient » pour comparer avec une nouvelle analyse.")
                with st.expander("👁️ Voir le rapport texte"):
                    st.code(rapport_txt, language=None)

# ======================================  ONGLET 2 : CELLULE ISOLÉE  ======================================
with onglet2:
    html('<div class="titre-section">🧫 Analyse d\'une cellule isolée</div>')
    if not ETAT["classifieur"]:
        carte_modele_manquant("de classification", "notebook 2")
    else:
        images = choisir_images("cellule", "exemples_cellules", "Déposez l'image d'une cellule (PNG ou JPG)", multiple=False)
        if not images:
            html('<div class="carte"><h4>👆 Commencez ici</h4><p>Déposez l\'image d\'une cellule. Le réseau de neurones '
                 'donne la probabilité qu\'elle soit parasitée, et la carte <b>Grad-CAM</b> montre les zones qui ont '
                 'influencé sa décision.</p></div>')
        else:
            nom, image = images[0]
            col_img, col_btn = st.columns([3, 1])
            with col_img:
                st.image(image.resize((256, 256)), caption=f"Image chargée : {nom}")
                ev = L.evaluer_qualite(image, "cellule", "fr")
                if ev["codes"]:
                    html('<span class="badge warn">⚠️ Qualité à vérifier</span><div class="msg-q">' + "<br>".join(ev["messages"]) + '</div>')
                else:
                    html('<span class="badge ok">✅ Qualité correcte</span>')
            with col_btn:
                st.write("")
                lancer_c = st.button("🚀 Analyser la cellule", key="btn_cellule")
            if lancer_c:
                with st.spinner("Analyse en cours…"):
                    modele, ck = get_classifieur()
                    st.session_state["cellule"] = {"res": L.analyser_cellule(image, modele, ck), "nom": nom}

            memo = st.session_state.get("cellule")
            if memo and memo["nom"] == nom:
                r = memo["res"]
                p, seuil = r["proba"], r["seuil"]
                st.markdown("---")
                if r["suspecte"]:
                    html(f'<div class="verdict rouge">⚠️ Cellule suspecte (parasitée)<small>Probabilité estimée : {p:.1%} '
                         f'— supérieure au seuil de décision ({seuil:.2f})</small></div>')
                    couleur = "linear-gradient(90deg,#f87171,#dc2626)"
                else:
                    html(f'<div class="verdict vert">✅ Cellule probablement saine<small>Probabilité de parasitisme : {p:.1%} '
                         f'— inférieure au seuil de décision ({seuil:.2f})</small></div>')
                    couleur = "linear-gradient(90deg,#4ade80,#16a34a)"
                html(f"""
                <div class="carte"><b>Probabilité d'être parasitée</b>
                <div class="jauge" style="margin-top:12px"><div class="rempli" style="width:{max(p * 100, 1):.2f}%;background:{couleur}"></div>
                <div class="repere" style="left:{seuil * 100:.2f}%"></div></div>
                <div class="legende"><span>0 %</span><span>trait noir = seuil de décision ({seuil:.2f})</span><span>100 %</span></div></div>
                """)
                st.write("")
                g1, g2 = st.columns(2)
                g1.image(Image.fromarray(r["originale"]).resize((320, 320)), caption="Cellule analysée")
                g2.image(Image.fromarray(r["gradcam"]).resize((320, 320)), caption="Grad-CAM : zones qui influencent la décision")
                html("""
                <div class="carte"><h4>🔥 Comment lire la carte Grad-CAM ?</h4>
                <p>Les zones <b>rouges</b> sont celles qui ont le plus poussé le modèle vers sa décision ; les zones <b>bleues</b>
                ont peu compté. Si le rouge est sur une tache violette à l'intérieur de la cellule, le modèle regarde au bon endroit.</p>
                <div class="degrade"></div>
                <div class="legende"><span>influence faible</span><span>influence forte</span></div></div>
                """)
                rapport_txt = R.rapport_cellule_texte(r, nom, PATIENT, LANGUE)
                st.markdown("---")
                html('<div class="titre-section">📄 Rapports à télécharger</div>')
                st.caption("Les informations saisies dans la barre latérale (patient, médecin, notes) et la langue choisie sont intégrées au rapport PDF.")
                e1, e2, e3 = st.columns(3)
                try:
                    pdf = R.rapport_cellule_pdf(r, nom, PATIENT, get_info_modele("classifieur"), LANGUE)
                    e1.download_button("📄 Rapport PDF", pdf, file_name=f"rapport_cellule_{horodatage()}.pdf", mime="application/pdf")
                except Exception as erreur:
                    e1.warning(f"Le PDF n'a pas pu être généré : {erreur}")
                e2.download_button("📝 Texte (.txt)", rapport_txt, file_name=f"rapport_cellule_{horodatage()}.txt")
                e3.download_button("🖼️ Carte Grad-CAM", L.image_vers_octets(r["gradcam"]), file_name="gradcam.png", mime="image/png")
                with st.expander("👁️ Voir le rapport texte"):
                    st.code(rapport_txt, language=None)

# ======================================  ONGLET SUIVI  ===================================================
with onglet_suivi:
    html('<div class="titre-section">📈 Suivi d\'un patient dans le temps</div>')
    html('<div class="carte"><h4>Comment ça marche ?</h4><p>Après chaque analyse de frottis, téléchargez la <b>fiche de suivi</b> '
         '(petit fichier .json, sans image ni notes cliniques). Plus tard, déposez ici <b>deux fiches ou plus</b> du même patient : '
         'le système trace l\'évolution de la parasitémie et indique si la différence est nette ou si elle peut simplement venir du '
         'hasard de l\'échantillonnage (intervalles de confiance). Rien n\'est conservé par l\'application : c\'est vous qui gardez les fiches.</p></div>')
    st.write("")
    fichiers_suivi = st.file_uploader("Déposez les fiches de suivi (.json)", type=["json"], accept_multiple_files=True, key="up_suivi")
    fiches = []
    for f in fichiers_suivi or []:
        try:
            fiches.append(L.lire_fiche(f.getvalue()))
        except ValueError as erreur:
            st.error(f"« {f.name} » : {erreur}")
    if fiches:
        comp = L.comparer_fiches(fiches)
        variations, alertes = R.phrases_suivi(comp, "fr")
        tableau = pd.DataFrame([{"Date": l["date"].strftime("%d/%m/%Y"), "Source de la date": "prélèvement" if l["date_source"] == "prelevement" else "analyse",
                                 "Parasitémie (%)": round(l["parasitemie"], 2), "IC à 95 % (%)": f"{l['ic_bas']:.2f} – {l['ic_haut']:.2f}",
                                 "Cellules": l["n_cellules"], "Images": l["n_images"],
                                 "Dépistage": {"positif": "Positif", "negatif": "Négatif", "non_concluant": "Non concluant"}.get(l.get("statut"), "")}
                                for l in comp["lignes"]])
        st.dataframe(tableau, hide_index=True)
        st.pyplot(R.figure_suivi(comp["lignes"], "fr"))
        classe = "verdict ambre" if len(comp["lignes"]) < 2 else "carte"
        html(f'<div class="{classe}"><h4>Évolution entre analyses successives</h4><p>' + "</p><p>".join(variations) + "</p></div>")
        if alertes:
            html('<div class="alerte"><b>Points d\'attention</b><br>' + "<br>".join("• " + a for a in alertes) + "</div>")
        st.caption("Ces comparaisons portent sur des estimations automatiques : leur interprétation clinique revient au médecin.")
        try:
            st.download_button("📄 Rapport de suivi PDF", R.rapport_suivi_pdf(comp, LANGUE), file_name=f"rapport_suivi_{horodatage()}.pdf", mime="application/pdf")
        except Exception as erreur:
            st.warning(f"Le PDF n'a pas pu être généré : {erreur}")

# ======================================  ONGLET 3 : PERFORMANCES  ========================================
with onglet3:
    html('<div class="titre-section">📊 Performances mesurées</div>')
    dossier_res, dossier_fig = L.DOSSIER_RESULTATS, os.path.join(L.DOSSIER_RESULTATS, "figures")
    trouve = False

    f_clf = os.path.join(dossier_res, "02_comparaison_modeles.csv")
    if os.path.exists(f_clf):
        trouve = True
        html('<div class="titre-section">Classification de cellules (jeu NIH, ensemble de test)</div>')
        st.dataframe(pd.read_csv(f_clf), hide_index=True)
    f_det = os.path.join(dossier_res, "04_detection_test.json")
    if os.path.exists(f_det):
        trouve = True
        with open(f_det) as f:
            d = json.load(f)
        g = d["global"]
        html('<div class="titre-section">Détection sur frottis (BBBC041, ensemble de test)</div>')
        k1, k2, k3, k4 = st.columns(4)
        k1.markdown(kpi(f"{g['mAP50']:.3f}", "mAP50", "#0e7490"), unsafe_allow_html=True)
        k2.markdown(kpi(f"{g['mAP50-95']:.3f}", "mAP50-95", "#7c3aed"), unsafe_allow_html=True)
        k3.markdown(kpi(f"{g['précision']:.3f}", "Précision", "#16a34a"), unsafe_allow_html=True)
        k4.markdown(kpi(f"{g['rappel']:.3f}", "Rappel", "#dc2626"), unsafe_allow_html=True)
    figures = [("02_roc_comparaison.png", "Courbes ROC des modèles"), ("03_matrices_confusion.png", "Matrices de confusion"),
               ("03_gradcam_correct.png", "Grad-CAM (décisions correctes)"), ("03_robustesse.png", "Robustesse aux perturbations"),
               ("04_val_results.png", "Entraînement YOLO"), ("04_parasitemie.png", "Parasitémie prédite vs réelle")]
    existantes = [(os.path.join(dossier_fig, f), t) for f, t in figures if os.path.exists(os.path.join(dossier_fig, f))]
    if existantes:
        trouve = True
        st.write("")
        colonnes = st.columns(2)
        for i, (chemin, titre) in enumerate(existantes):
            colonnes[i % 2].image(chemin, caption=titre)
    if not trouve:
        html('<div class="carte"><h4>📭 Pas encore de résultats</h4><p>Cet onglet affiche <b>automatiquement</b> les tableaux et '
             'figures produits par vos notebooks (dossier <code>resultats/</code>). Exécutez les notebooks 2, 3 et 4.</p></div>')

# ======================================  ONGLET 4 : À PROPOS  ============================================
with onglet4:
    html('<div class="titre-section">ℹ️ Comment fonctionne le système ?</div>')
    a, b, c, d = st.columns(4)
    for col, num, titre, texte in [
        (a, "1", "📷 Image", "Un frottis sanguin coloré, vu au microscope, est fourni au système."),
        (b, "2", "🎯 Détection", "YOLOv8 localise chaque cellule et la classe : parasitée ou saine."),
        (c, "3", "🧠 Classification", "Un CNN (transfer learning) évalue chaque cellule isolée."),
        (d, "4", "🔥 Explication", "Grad-CAM montre où le modèle regarde, pour vérifier son raisonnement.")]:
        col.markdown(f'<div class="carte"><h4>{num}. {titre}</h4><p>{texte}</p></div>', unsafe_allow_html=True)
    st.write("")
    f1, f2, f3, f4 = st.columns(4)
    for col, titre, texte in [
        (f1, "🗂️ Plusieurs images", "Les champs d'un même patient sont cumulés, avec un intervalle de confiance à 95 %."),
        (f2, "🔎 Contrôle qualité", "Alerte si l'image est floue, trop sombre ou claire, ou peu contrastée."),
        (f3, "📈 Suivi dans le temps", "Comparer des analyses successives et savoir si la différence est nette."),
        (f4, "🌍 Rapports FR / EN", "PDF à remettre au confrère, avec cadre de validation. Fonctionne hors ligne.")]:
        col.markdown(f'<div class="carte"><h4>{titre}</h4><p>{texte}</p></div>', unsafe_allow_html=True)
    st.write("")
    l1, l2 = st.columns(2)
    l1.markdown(nettoyer("""<div class="carte"><h4>📚 Données utilisées</h4><ul>
    <li><b>NIH Malaria Cell Images</b> : 27 558 cellules isolées, saines ou parasitées.</li>
    <li><b>BBBC041</b> (Broad Institute) : frottis complets annotés par boîtes englobantes.</li></ul></div>"""), unsafe_allow_html=True)
    l2.markdown(nettoyer("""<div class="carte"><h4>🚧 Limites à connaître</h4><ul>
    <li>Aucune validation clinique : outil d'aide uniquement.</li>
    <li>Entraîné sur des jeux publics : un autre microscope ou une autre coloration peut dégrader les résultats.</li>
    <li>Cellules parasitées rares : certains cas peuvent être manqués.</li></ul></div>"""), unsafe_allow_html=True)

html(f'<div class="pied">v{VERSION} · Projet de soutenance — Master 1 Intelligence Artificielle · Deep learning &amp; vision par ordinateur</div>')
