"""
app.py  —  Version GRADIO de l'interface (plus sobre que Streamlit, avec lien public automatique sur Colab).

Trois onglets :
  1. "Frottis"  : une ou plusieurs images d'un même patient, contrôle qualité, détection YOLO, parasitémie cumulée,
                  RÉSULTAT DE DÉPISTAGE du patient (positif / négatif / non concluant),
                  rapport texte, rapport PDF et fiche de suivi (.json)
  2. "Cellule"  : classification (CNN) + Grad-CAM, rapport texte + rapport PDF
  3. "Suivi"    : comparaison de plusieurs fiches de suivi (évolution de la parasitémie), rapport PDF de suivi
Rapports en français ou en anglais. Les informations du patient (facultatives) ne sont enregistrées nulle part.

Lancement en local :   python application/app.py
Lancement sur Colab :  voir notebooks/05_application_demo.ipynb
"""
import os
import sys
import datetime
import tempfile

RACINE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if RACINE not in sys.path:
    sys.path.insert(0, RACINE)

from application import logique as L          # (définit aussi les variables d'environnement "hors ligne")
from application import rapport_pdf as R
from application import validation
from application.textes import LANGUES

import gradio as gr

AVERTISSEMENT = (
    "⚠️ **Outil d'aide à la décision, pas un diagnostic.** Les résultats doivent toujours être "
    "validés par un microscopiste / un professionnel de santé. Système développé dans un cadre "
    "académique, sans validation clinique."
)

_cache = {}   # évite de recharger les modèles à chaque clic


def _classifieur():
    if "clf" not in _cache:
        if not L.etat_modeles()["classifieur"]:
            raise gr.Error(f"Modèle de classification introuvable : {L.CHEMIN_CLASSIFIEUR} (lancez le notebook 02).")
        _cache["clf"] = L.charger_classifieur()
    return _cache["clf"]


def _detecteur():
    if "det" not in _cache:
        if not L.etat_modeles()["detecteur"]:
            raise gr.Error(f"Modèle de détection introuvable : {L.CHEMIN_DETECTEUR} (lancez le notebook 04).")
        _cache["det"] = L.charger_detecteur()
    return _cache["det"]


def _patient(nom, age, sexe, date_prelevement, medecin, notes):
    return {"nom": nom, "age": age, "sexe": sexe, "date_prelevement": date_prelevement, "medecin": medecin, "notes": notes}


def _code_langue(nom_langue):
    return {v: k for k, v in LANGUES.items()}.get(nom_langue, "fr")


def _ecrire_fichier(octets, prefixe, extension):
    """Écrit un fichier dans un dossier temporaire et renvoie son chemin (Gradio le propose au téléchargement)."""
    dossier = tempfile.mkdtemp(prefix="rapport_")
    chemin = os.path.join(dossier, f"{prefixe}_{datetime.datetime.now().strftime('%Y%m%d_%H%M')}.{extension}")
    with open(chemin, "wb") as f:
        f.write(octets)
    return chemin


def _chemin(fichier):
    """Gradio renvoie selon la version un chemin (str) ou un objet avec .name."""
    return fichier if isinstance(fichier, str) else fichier.name


def _markdown_qualite(analyses):
    lignes = []
    for a in analyses:
        if a["qualite"]["codes"]:
            lignes.append(f"- ⚠️ **{a['nom']}** : " + " ".join(a["qualite"]["messages"]))
    return ("**Contrôle qualité**  \n" + "\n".join(lignes)) if lignes else "✅ **Contrôle qualité** : aucune alerte sur les images."


def analyser_frottis(fichiers, confiance, nom_langue, nom, age, sexe, date_prelevement, medecin, notes):
    """Onglet 1 : une ou plusieurs images -> galerie annotée, résumé, rapport texte, PDF, fiche de suivi."""
    if not fichiers:
        raise gr.Error("Veuillez charger au moins une image de frottis.")
    langue, patient = _code_langue(nom_langue), _patient(nom, age, sexe, date_prelevement, medecin, notes)
    try:
        validation.valider_nombre(len(fichiers))
        images = []
        for f in fichiers:
            chemin = _chemin(f)
            with open(chemin, "rb") as fichier:
                images.append((validation.nom_sur(chemin), validation.ouvrir_image(fichier.read(), chemin)))
    except validation.ErreurValidation as erreur:
        raise gr.Error(str(erreur))
    detecteur = _detecteur()
    analyses = [L.analyser_frottis(image, detecteur, confiance, nom_image) for nom_image, image in images]
    ag = L.agreger(analyses)
    decision = L.decider(ag, L.charger_regle(), confiance)
    titre_d, detail_d, statut_d = R.libelle_decision(decision, ag, "fr")
    icone = {"positif": "🔴", "negatif": "🟢", "non_concluant": "🟠"}[statut_d]
    resume = (
        f"## {icone} {titre_d}\n{detail_d}\n\n*Outil d'aide au dépistage : ce résultat ne constitue pas un diagnostic.*\n\n"
        f"**Images analysées : {ag['n_images']}** — **Cellules détectées : {ag['total']}**  \n"
        f"🔴 Parasitées : **{ag['n_parasitees']}**  \n🟢 Saines : **{ag['n_saines']}**  \n"
        f"**Parasitémie cumulée : {ag['parasitemie']:.2f} %** (IC à 95 % : {ag['ic_bas']:.2f} à {ag['ic_haut']:.2f} %)"
    )
    resume += "\n\n" + _markdown_qualite(analyses)
    empreinte = L.info_modele("detecteur")
    texte = R.rapport_frottis_texte(ag, confiance, patient, langue, decision)
    pdf = _ecrire_fichier(R.rapport_frottis_pdf(ag, confiance, patient, empreinte, langue, decision), "rapport_frottis", "pdf")
    fiche = _ecrire_fichier(L.fiche_vers_json(L.creer_fiche_suivi(ag, patient, confiance, empreinte["empreinte"], decision)), "fiche_suivi", "json")
    galerie = [(a["image_annotee"], a["nom"]) for a in analyses]
    return galerie, resume, texte, pdf, fiche


def analyser_cellule(image, nom_langue, nom, age, sexe, date_prelevement, medecin, notes):
    """Onglet 2 : cellule isolée -> probabilités + Grad-CAM + verdict + rapport texte + rapport PDF."""
    if image is None:
        raise gr.Error("Veuillez charger une image de cellule.")
    langue, patient = _code_langue(nom_langue), _patient(nom, age, sexe, date_prelevement, medecin, notes)
    modele, ck = _classifieur()
    r = L.analyser_cellule(image, modele, ck)
    verdict = "⚠️ **Cellule suspecte (parasitée)**" if r["suspecte"] else "✅ **Cellule probablement saine**"
    resume = (f"{verdict}  \nProbabilité parasitée : **{r['proba']:.1%}** (seuil de décision : {r['seuil']:.2f})  \n"
              f"Modèle : `{r['nom_modele']}`\n\n" + _markdown_qualite([{"nom": "image", "qualite": r["qualite"]}]))
    texte = R.rapport_cellule_texte(r, None, patient, langue)
    pdf = _ecrire_fichier(R.rapport_cellule_pdf(r, None, patient, L.info_modele("classifieur"), langue), "rapport_cellule", "pdf")
    return {"Parasitée": r["proba"], "Saine": 1 - r["proba"]}, r["gradcam"], resume, texte, pdf


def analyser_suivi(fichiers, nom_langue):
    """Onglet 3 : plusieurs fiches de suivi -> tableau, graphique, variations, alertes, PDF."""
    if not fichiers:
        raise gr.Error("Veuillez charger au moins une fiche de suivi (.json).")
    langue = _code_langue(nom_langue)
    fiches, erreurs = [], []
    for f in fichiers:
        chemin = _chemin(f)
        try:
            with open(chemin, "rb") as fh:
                fiches.append(L.lire_fiche(fh.read()))
        except ValueError as erreur:
            erreurs.append(f"- ⚠️ « {os.path.basename(chemin)} » : {erreur}")
    if not fiches:
        raise gr.Error("Aucune fiche valide.\n" + "\n".join(erreurs))
    comp = L.comparer_fiches(fiches)
    variations, alertes = R.phrases_suivi(comp, langue)
    tableau = "| Date | Source | Parasitémie (%) | IC 95 % (%) | Cellules | Images | Dépistage |\n|---|---|---|---|---|---|---|\n" + "\n".join(
        f"| {l['date'].strftime('%d/%m/%Y')} | {l['date_source']} | {l['parasitemie']:.2f} | {l['ic_bas']:.2f} – {l['ic_haut']:.2f} | "
        f"{l['n_cellules']} | {l['n_images']} | {({'positif': 'Positif', 'negatif': 'Négatif', 'non_concluant': 'Non concluant'}).get(l.get('statut'), '')} |" for l in comp["lignes"])
    texte = tableau + "\n\n**Évolution**\n\n" + "\n\n".join(variations)
    if alertes:
        texte += "\n\n**Points d'attention**\n\n" + "\n".join("- " + a for a in alertes)
    if erreurs:
        texte += "\n\n" + "\n".join(erreurs)
    pdf = _ecrire_fichier(R.rapport_suivi_pdf(comp, langue), "rapport_suivi", "pdf")
    return texte, R.figure_suivi(comp["lignes"], langue), pdf


def construire_interface():
    with gr.Blocks(title="Aide au dépistage du paludisme") as demo:
        gr.Markdown("# 🔬 Système intelligent d'aide au dépistage du paludisme\n"
                    "Deep learning et vision par ordinateur sur images de frottis sanguins.")
        gr.Markdown(AVERTISSEMENT)

        langue = gr.Dropdown(list(LANGUES.values()), value="Français", label="🌍 Langue des rapports")
        # Informations facultatives, communes aux onglets, intégrées au rapport PDF
        with gr.Accordion("🧾 Informations du rapport (facultatif)", open=False):
            gr.Markdown("Ces informations apparaissent dans le rapport PDF. Elles ne sont enregistrées dans aucune base de données.")
            with gr.Row():
                nom = gr.Textbox(label="Nom / identifiant du patient")
                age = gr.Textbox(label="Âge")
                sexe = gr.Dropdown(["", "Féminin", "Masculin", "Autre / non précisé"], value="", label="Sexe")
            with gr.Row():
                date_prelevement = gr.Textbox(label="Date du prélèvement (jj/mm/aaaa)")
                medecin = gr.Textbox(label="Médecin / structure")
            notes = gr.Textbox(label="Contexte clinique / notes", lines=3)
        champs_patient = [nom, age, sexe, date_prelevement, medecin, notes]

        with gr.Tabs():
            with gr.Tab("Frottis (une ou plusieurs images)"):
                with gr.Row():
                    with gr.Column():
                        entree_f = gr.File(label="Images de frottis (plusieurs champs du même patient possibles)",
                                           file_count="multiple", file_types=["image"], type="filepath")
                        curseur = gr.Slider(0.05, 0.9, value=float(min(0.9, max(0.05, round(L.charger_regle()["confiance"] * 20) / 20))), step=0.05,
                                            label="Seuil de confiance (la règle de décision calibrée s'applique à la valeur par défaut)")
                        bouton_f = gr.Button("Analyser", variant="primary")
                    with gr.Column():
                        sortie_galerie = gr.Gallery(label="Détections (rouge = parasitée, vert = saine)")
                        sortie_txt = gr.Markdown()
                with gr.Row():
                    sortie_rapport_f = gr.Textbox(label="Rapport texte", lines=12)
                    with gr.Column():
                        sortie_pdf_f = gr.File(label="📄 Rapport PDF à télécharger")
                        sortie_fiche_f = gr.File(label="💾 Fiche de suivi (.json) à conserver")
                bouton_f.click(analyser_frottis, [entree_f, curseur, langue] + champs_patient,
                               [sortie_galerie, sortie_txt, sortie_rapport_f, sortie_pdf_f, sortie_fiche_f])
            with gr.Tab("Cellule isolée (classification + Grad-CAM)"):
                with gr.Row():
                    with gr.Column():
                        entree_c = gr.Image(type="pil", label="Image d'une cellule")
                        bouton_c = gr.Button("Analyser la cellule", variant="primary")
                    with gr.Column():
                        sortie_label = gr.Label(label="Probabilités")
                        sortie_cam = gr.Image(label="Grad-CAM : zones qui influencent la décision")
                        sortie_c_txt = gr.Markdown()
                with gr.Row():
                    sortie_rapport_c = gr.Textbox(label="Rapport texte", lines=10)
                    sortie_pdf_c = gr.File(label="📄 Rapport PDF à télécharger")
                bouton_c.click(analyser_cellule, [entree_c, langue] + champs_patient,
                               [sortie_label, sortie_cam, sortie_c_txt, sortie_rapport_c, sortie_pdf_c])
            with gr.Tab("Suivi du patient"):
                gr.Markdown("Déposez **deux fiches de suivi ou plus** (.json, téléchargées après chaque analyse de frottis) du même patient : "
                            "le système trace l'évolution de la parasitémie et indique si la différence est nette (intervalles de confiance).")
                entree_s = gr.File(label="Fiches de suivi (.json)", file_count="multiple", file_types=[".json"], type="filepath")
                bouton_s = gr.Button("Comparer", variant="primary")
                sortie_s_txt = gr.Markdown()
                sortie_s_graph = gr.Plot(label="Évolution de la parasitémie")
                sortie_s_pdf = gr.File(label="📄 Rapport de suivi PDF")
                bouton_s.click(analyser_suivi, [entree_s, langue], [sortie_s_txt, sortie_s_graph, sortie_s_pdf])
    return demo


if __name__ == "__main__":
    construire_interface().launch()
