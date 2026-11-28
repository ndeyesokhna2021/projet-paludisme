"""
rapport_pdf.py  —  Génération des RAPPORTS (PDF et texte), en FRANÇAIS ou en ANGLAIS.

Trois rapports PDF :
  - rapport_frottis_pdf  : une ou PLUSIEURS images d'un même patient (résultats cumulés, qualité des images)
  - rapport_cellule_pdf  : une cellule isolée (probabilité + Grad-CAM)
  - rapport_suivi_pdf    : comparaison d'analyses successives (évolution de la parasitémie dans le temps)
Chaque PDF contient : informations du patient (facultatives), résultats, traçabilité (n° de rapport, date, modèle, seuil),
limites et avertissement, et un cadre à compléter/signer par le professionnel de santé (conclusion, orientation, cachet).

Aucune dépendance à Streamlit ou Gradio. Les informations du patient ne sont enregistrées nulle part.
Tous les textes sont dans textes.py (français et anglais).
"""
import io
import os
import uuid
import datetime
from xml.sax.saxutils import escape

import numpy as np
from PIL import Image
from reportlab.lib import colors
from reportlab.lib.enums import TA_CENTER
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle
from reportlab.lib.units import cm
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont
from reportlab.platypus import (SimpleDocTemplate, Paragraph, Spacer, Table, TableStyle,
                                Image as RLImage, KeepTogether)

from src import qualite as Q
from application.textes import t

# ----------------------------------------------------------------------------------------
# Police : DejaVu (fournie avec matplotlib) pour gérer les accents et caractères étendus.
# Si elle est introuvable, on retombe sur Helvetica (caractères Latin-1 seulement).
# ----------------------------------------------------------------------------------------
POLICE, POLICE_GRAS, POLICE_ITAL = "Helvetica", "Helvetica-Bold", "Helvetica-Oblique"
try:
    import matplotlib
    _dossier_polices = os.path.join(matplotlib.get_data_path(), "fonts", "ttf")
    pdfmetrics.registerFont(TTFont("DejaVu", os.path.join(_dossier_polices, "DejaVuSans.ttf")))
    pdfmetrics.registerFont(TTFont("DejaVu-Bold", os.path.join(_dossier_polices, "DejaVuSans-Bold.ttf")))
    pdfmetrics.registerFont(TTFont("DejaVu-Oblique", os.path.join(_dossier_polices, "DejaVuSans-Oblique.ttf")))
    pdfmetrics.registerFont(TTFont("DejaVu-BoldOblique", os.path.join(_dossier_polices, "DejaVuSans-BoldOblique.ttf")))
    # Déclare la famille : c'est ce qui permet aux balises <b> et <i> des paragraphes de fonctionner
    pdfmetrics.registerFontFamily("DejaVu", normal="DejaVu", bold="DejaVu-Bold",
                                  italic="DejaVu-Oblique", boldItalic="DejaVu-BoldOblique")
    POLICE, POLICE_GRAS, POLICE_ITAL = "DejaVu", "DejaVu-Bold", "DejaVu-Oblique"
except Exception:
    pass

TURQUOISE = colors.HexColor("#0e7490")
SOMBRE = colors.HexColor("#0f172a")
GRIS = colors.HexColor("#64748b")
GRIS_CLAIR = colors.HexColor("#e2e8f0")
ROUGE = colors.HexColor("#dc2626")
VERT = colors.HexColor("#16a34a")
VIOLET = colors.HexColor("#7c3aed")
LARGEUR_UTILE = A4[0] - 3.6 * cm
NB_MAX_VIGNETTES = 6


# ----------------------------------------------------------------------------------------
# Outils
# ----------------------------------------------------------------------------------------
def _propre(texte):
    """Prépare un texte saisi par l'utilisateur : échappe le XML et retire les caractères non affichables (emojis)."""
    texte = "" if texte is None else str(texte)
    texte = "".join(c for c in texte if ord(c) < 0x10000 and (c >= " " or c in "\n\t"))
    return escape(texte.strip())


def _styles():
    base = dict(fontName=POLICE, textColor=SOMBRE, leading=14, fontSize=9.5)
    return {
        "texte": ParagraphStyle("texte", **base),
        "petit": ParagraphStyle("petit", **{**base, "fontSize": 8, "leading": 11, "textColor": GRIS}),
        "titre": ParagraphStyle("titre", **{**base, "fontName": POLICE_GRAS, "fontSize": 17, "leading": 21}),
        "section": ParagraphStyle("section", **{**base, "fontName": POLICE_GRAS, "fontSize": 11.5, "textColor": TURQUOISE,
                                                "spaceBefore": 12, "spaceAfter": 5, "keepWithNext": 1}),
        "etiquette": ParagraphStyle("etiquette", **{**base, "fontName": POLICE_GRAS, "fontSize": 8.5, "textColor": GRIS}),
        "cellule": ParagraphStyle("cellule", **{**base, "fontSize": 8.5, "leading": 11}),
        "legende": ParagraphStyle("legende", **{**base, "fontSize": 8, "leading": 11, "textColor": GRIS, "alignment": TA_CENTER}),
    }


def _identifiant_rapport():
    return datetime.datetime.now().strftime("%Y%m%d") + "-" + uuid.uuid4().hex[:6].upper()


def _image_pdf(tableau_rgb, largeur_max, hauteur_max):
    """Convertit un tableau numpy RGB en image reportlab, redimensionnée sans déformation."""
    image = Image.fromarray(np.asarray(tableau_rgb).astype(np.uint8))
    image.thumbnail((1600, 1600))                              # limite le poids du PDF
    tampon = io.BytesIO()
    image.save(tampon, format="JPEG", quality=88)
    tampon.seek(0)
    l, h = image.size
    echelle = min(largeur_max / l, hauteur_max / h)
    return RLImage(tampon, width=l * echelle, height=h * echelle)


def _cadre(contenu, fond, bordure, styles, epaisseur=1.2):
    """Encadré coloré (verdict, avertissement). 'contenu' peut contenir des balises <b>, <i>, <br/>."""
    cellule = Paragraph(contenu, styles["texte"])
    tableau = Table([[cellule]], colWidths=[LARGEUR_UTILE])
    tableau.setStyle(TableStyle([("BACKGROUND", (0, 0), (-1, -1), fond), ("BOX", (0, 0), (-1, -1), epaisseur, bordure),
                                 ("LEFTPADDING", (0, 0), (-1, -1), 10), ("RIGHTPADDING", (0, 0), (-1, -1), 10),
                                 ("TOPPADDING", (0, 0), (-1, -1), 8), ("BOTTOMPADDING", (0, 0), (-1, -1), 8)]))
    return tableau


def _tableau_cle_valeur(lignes, styles, langue, largeur_etiquette=5.6 * cm):
    """Tableau à 2 colonnes (étiquette, valeur). Les valeurs vides sont affichées en gris 'Non renseigné'."""
    donnees = []
    for etiquette, valeur in lignes:
        v = _propre(valeur)
        cellule = Paragraph(v, styles["texte"]) if v else Paragraph(
            f'<font color="#94a3b8"><i>{t(langue, "non_renseigne")}</i></font>', styles["texte"])
        donnees.append([Paragraph(_propre(etiquette), styles["etiquette"]), cellule])
    tableau = Table(donnees, colWidths=[largeur_etiquette, LARGEUR_UTILE - largeur_etiquette])
    tableau.setStyle(TableStyle([("GRID", (0, 0), (-1, -1), 0.5, GRIS_CLAIR), ("BACKGROUND", (0, 0), (0, -1), colors.HexColor("#f8fafc")),
                                 ("VALIGN", (0, 0), (-1, -1), "MIDDLE"), ("TOPPADDING", (0, 0), (-1, -1), 5),
                                 ("BOTTOMPADDING", (0, 0), (-1, -1), 5)]))
    return tableau


def _tableau_kpi(valeurs, styles):
    """Grande rangée de chiffres : valeurs = [(chiffre, libellé, couleur), ...]."""
    n = len(valeurs)
    ligne_valeurs, ligne_libelles = [], []
    for chiffre, libelle, couleur in valeurs:
        style_val = ParagraphStyle("kpi", fontName=POLICE_GRAS, fontSize=20 if len(str(chiffre)) < 12 else 14, leading=24,
                                   alignment=TA_CENTER, textColor=couleur)
        ligne_valeurs.append(Paragraph(_propre(chiffre), style_val))
        ligne_libelles.append(Paragraph(_propre(libelle).upper(), styles["legende"]))
    tableau = Table([ligne_valeurs, ligne_libelles], colWidths=[LARGEUR_UTILE / n] * n)
    tableau.setStyle(TableStyle([("BOX", (0, 0), (-1, -1), 0.8, GRIS_CLAIR), ("INNERGRID", (0, 0), (-1, -1), 0.5, GRIS_CLAIR),
                                 ("TOPPADDING", (0, 0), (-1, 0), 10), ("BOTTOMPADDING", (0, 1), (-1, 1), 8),
                                 ("VALIGN", (0, 0), (-1, -1), "MIDDLE")]))
    return tableau


def _tableau_donnees(entetes, lignes, largeurs, styles):
    """Tableau avec ligne d'en-tête colorée (liste de listes de textes)."""
    contenu = [[Paragraph(f"<b>{_propre(e)}</b>", styles["cellule"]) for e in entetes]]
    for ligne in lignes:
        contenu.append([Paragraph(_propre(c), styles["cellule"]) for c in ligne])
    tableau = Table(contenu, colWidths=largeurs, repeatRows=1)
    tableau.setStyle(TableStyle([("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#e0f2fe")),
                                 ("GRID", (0, 0), (-1, -1), 0.5, GRIS_CLAIR), ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
                                 ("TOPPADDING", (0, 0), (-1, -1), 4), ("BOTTOMPADDING", (0, 0), (-1, -1), 4)]))
    return tableau


def _blocs_patient(patient, styles, langue):
    """Section 'Patient' : champs facultatifs + notes cliniques."""
    p = patient or {}
    return [Paragraph(t(langue, "sec_patient"), styles["section"]),
            _tableau_cle_valeur([(t(langue, "f_nom"), p.get("nom")), (t(langue, "f_age"), p.get("age")),
                                 (t(langue, "f_sexe"), p.get("sexe")), (t(langue, "f_date"), p.get("date_prelevement")),
                                 (t(langue, "f_medecin"), p.get("medecin"))], styles, langue),
            Spacer(1, 4),
            _tableau_cle_valeur([(t(langue, "f_notes"), p.get("notes"))], styles, langue)]


def _bloc_validation(styles, langue):
    """Cadre vide à compléter à la main : conclusion, orientation, signature."""
    lignes = [(t(langue, "v_concl"), 2.2 * cm), (t(langue, "v_exam"), 1.6 * cm), (t(langue, "v_orient"), 1.6 * cm),
              (t(langue, "v_obs"), 1.8 * cm), (t(langue, "v_sign"), 2.6 * cm)]
    donnees = [[Paragraph(titre, styles["etiquette"]), ""] for titre, _ in lignes]
    tableau = Table(donnees, colWidths=[5.6 * cm, LARGEUR_UTILE - 5.6 * cm], rowHeights=[h for _, h in lignes])
    tableau.setStyle(TableStyle([("GRID", (0, 0), (-1, -1), 0.6, GRIS), ("BACKGROUND", (0, 0), (0, -1), colors.HexColor("#f8fafc")),
                                 ("VALIGN", (0, 0), (0, -1), "TOP"), ("TOPPADDING", (0, 0), (-1, -1), 6)]))
    return [KeepTogether([Paragraph(t(langue, "sec_validation"), styles["section"]), tableau])]


def _bloc_limites(styles, langue):
    return [Paragraph(t(langue, "sec_limites"), styles["section"]),
            _cadre(t(langue, "avertissement"), colors.HexColor("#fffbeb"), colors.HexColor("#f59e0b"), styles)]


def _en_tete_pied(langue, id_rapport):
    """Fonction de dessin de l'en-tête (bandeau) et du pied de page, appelée pour chaque page."""
    def dessiner(canvas, doc):
        canvas.saveState()
        largeur, hauteur = A4
        canvas.setFillColor(TURQUOISE)
        canvas.rect(0, hauteur - 1.7 * cm, largeur, 1.7 * cm, stroke=0, fill=1)
        canvas.setFillColor(colors.white)
        canvas.setFont(POLICE_GRAS, 12)
        canvas.drawString(1.8 * cm, hauteur - 1.05 * cm, t(langue, "titre_court"))
        canvas.setFont(POLICE, 8.5)
        if id_rapport:
            canvas.drawRightString(largeur - 1.8 * cm, hauteur - 1.05 * cm, f"{t(langue, 'rapport_no')} {id_rapport}")
        canvas.setStrokeColor(GRIS_CLAIR)
        canvas.line(1.8 * cm, 1.5 * cm, largeur - 1.8 * cm, 1.5 * cm)
        canvas.setFillColor(GRIS)
        canvas.setFont(POLICE, 7.5)
        canvas.drawString(1.8 * cm, 1.05 * cm, t(langue, "pied"))
        canvas.drawRightString(largeur - 1.8 * cm, 1.05 * cm, f"{t(langue, 'page')} {doc.page}")
        canvas.restoreState()
    return dessiner


def _construire(story, langue, id_rapport, titre_document):
    tampon = io.BytesIO()
    doc = SimpleDocTemplate(tampon, pagesize=A4, leftMargin=1.8 * cm, rightMargin=1.8 * cm,
                            topMargin=2.5 * cm, bottomMargin=2.1 * cm, title=titre_document,
                            author="Malaria screening aid", subject=t(langue, "titre_court"))
    dessin = _en_tete_pied(langue, id_rapport)
    doc.build(story, onFirstPage=dessin, onLaterPages=dessin)
    return tampon.getvalue()


def _bloc_qualite(analyses, styles, langue):
    """Section 'Qualité des images' : liste des alertes par image (ou mention 'aucun problème')."""
    elements = [Paragraph(t(langue, "sec_qualite"), styles["section"])]
    avec_alerte = [a for a in analyses if a["qualite"]["codes"]]
    if not avec_alerte:
        elements.append(_cadre(t(langue, "q_aucun"), colors.HexColor("#f0fdf4"), colors.HexColor("#86efac"), styles, 0.8))
    else:
        lignes = [t(langue, "q_intro")]
        for a in avec_alerte:
            messages = " ".join(Q.MESSAGES[langue][c] for c in a["qualite"]["codes"])
            lignes.append(f"• <b>{_propre(a['nom'])}</b> : {escape(messages)}")
        elements.append(_cadre("<br/>".join(lignes), colors.HexColor("#fffbeb"), colors.HexColor("#fcd34d"), styles, 0.8))
    calibre = analyses[0]["qualite"].get("calibre", False) if analyses else False
    elements.append(Paragraph(t(langue, "q_calibres" if calibre else "q_indicatifs"), styles["petit"]))
    return elements


def _bloc_tracabilite(styles, langue, id_rapport, lignes_specifiques):
    maintenant = datetime.datetime.now().strftime(t(langue, "format_date"))
    lignes = [(t(langue, "r_numero"), id_rapport), (t(langue, "r_genere"), maintenant)] + lignes_specifiques
    return [Paragraph(t(langue, "sec_trace"), styles["section"]), _tableau_cle_valeur(lignes, styles, langue)]


# ----------------------------------------------------------------------------------------
# Résultat de dépistage du patient : textes et bandeau
# ----------------------------------------------------------------------------------------
COULEURS_STATUT = {"positif": ("#fef2f2", "#dc2626"), "negatif": ("#f0fdf4", "#16a34a"), "non_concluant": ("#fffbeb", "#d97706")}


def libelle_decision(decision, agregat, langue="fr"):
    """Renvoie (titre, détail, statut) du résultat de dépistage, dans la langue demandée."""
    statut, p, n, k = decision["statut"], agregat["n_parasitees"], agregat["total"], agregat["n_images"]
    titre = t(langue, "statut_" + statut)
    if statut == "positif":
        detail = t(langue, "detail_positif", p=p, n=n, k=k, kmin=decision["min_parasitees"])
        if decision.get("qualite_a_verifier"):
            detail += " " + t(langue, "note_qualite_positif")
    elif statut == "negatif":
        detail = t(langue, "detail_negatif", n=n, k=k, borne=decision["borne_haute"] or 0.0)
        if decision.get("qualite_a_verifier"):
            detail += " " + t(langue, "note_qualite_positif")
    else:
        cle = {"aucune": "detail_nc_aucune", "peu": "detail_nc_peu", "det": "detail_nc_det", "qualite": "detail_nc_qualite"}[decision["raison"]]
        detail = t(langue, cle, p=p, n=n, minc=decision["min_cellules"], kmin=decision["min_parasitees"])
    if decision.get("hors_calibration"):
        detail += " " + t(langue, "note_hors_calibration", c=decision["confiance_utilisee"], r=decision["regle"]["confiance"])
    return titre, detail, statut


def description_regle(decision, langue="fr"):
    """Phrase décrivant la règle de décision utilisée (avec ses performances si elle a été calibrée)."""
    r = decision["regle"]
    texte = t(langue, "regle_valeur", kmin=r["min_parasitees"], conf=r["confiance"], minc=r["min_cellules"])
    if r.get("calibree") and r.get("rappel_val") is not None and r.get("specificite_val") is not None:
        texte += t(langue, "regle_calibree", rappel=r["rappel_val"], spec=r["specificite_val"])
    elif not r.get("calibree"):
        texte += t(langue, "regle_indicative")
    return texte


def _bandeau_statut(titre, detail, statut):
    """Grand encadré coloré (rouge / vert / orange) avec le résultat de dépistage du patient."""
    fond, bord = COULEURS_STATUT[statut]
    style_titre = ParagraphStyle("bandeau_titre", fontName=POLICE_GRAS, fontSize=14, leading=18, textColor=colors.HexColor(bord))
    style_detail = ParagraphStyle("bandeau_detail", fontName=POLICE, fontSize=9.5, leading=13.5, textColor=SOMBRE)
    tableau = Table([[Paragraph(_propre(titre), style_titre)], [Paragraph(_propre(detail), style_detail)]], colWidths=[LARGEUR_UTILE])
    tableau.setStyle(TableStyle([("BACKGROUND", (0, 0), (-1, -1), colors.HexColor(fond)), ("BOX", (0, 0), (-1, -1), 2, colors.HexColor(bord)),
                                 ("LEFTPADDING", (0, 0), (-1, -1), 12), ("RIGHTPADDING", (0, 0), (-1, -1), 12),
                                 ("TOPPADDING", (0, 0), (0, 0), 10), ("BOTTOMPADDING", (0, 1), (0, 1), 10)]))
    return tableau


# ----------------------------------------------------------------------------------------
# RAPPORT PDF : frottis (une ou plusieurs images)
# ----------------------------------------------------------------------------------------
def rapport_frottis_pdf(agregat, confiance=0.25, patient=None, modele_info=None, langue="fr", decision=None):
    """
    agregat : dictionnaire renvoyé par logique.agreger (images, total, parasitemie, intervalle de confiance...).
    decision : dictionnaire renvoyé par logique.decider (positif / négatif / non concluant) ; s'il est absent,
               seul le verdict sur les cellules est affiché.
    Renvoie le PDF sous forme d'octets (prêt pour un bouton de téléchargement).
    """
    s = _styles()
    id_rapport = _identifiant_rapport()
    analyses = agregat["images"]
    k, n_p, n_s, total = agregat["n_images"], agregat["n_parasitees"], agregat["n_saines"], agregat["total"]
    modele_info = modele_info or {}

    story = [Paragraph(t(langue, "titre_frottis"), s["titre"]), Paragraph(t(langue, "sous_frottis"), s["petit"])]
    story += _blocs_patient(patient, s, langue)

    if decision:
        titre_d, detail_d, statut_d = libelle_decision(decision, agregat, langue)
        story.append(Paragraph(t(langue, "sec_depistage"), s["section"]))
        story.append(_bandeau_statut(titre_d, detail_d, statut_d))
    story.append(Paragraph(t(langue, "sec_resultat"), s["section"]))
    story.append(_tableau_kpi([(str(total), t(langue, "k_cellules"), TURQUOISE), (str(n_p), t(langue, "k_para"), ROUGE),
                               (str(n_s), t(langue, "k_saines"), VERT),
                               (f"{agregat['parasitemie']:.2f} %", t(langue, "k_parasitemie"), VIOLET)], s))
    story.append(Spacer(1, 8))
    if not decision:       # sans décision patient : verdict sur les cellules uniquement
        if total == 0:
            story.append(_cadre(t(langue, "verdict_aucune"), colors.HexColor("#fffbeb"), colors.HexColor("#fcd34d"), s))
        elif n_p == 0:
            story.append(_cadre(t(langue, "verdict_zero"), colors.HexColor("#f0fdf4"), colors.HexColor("#86efac"), s))
        else:
            story.append(_cadre(t(langue, "verdict_susp", n=n_p, total=total), colors.HexColor("#fef2f2"), colors.HexColor("#fca5a5"), s))
        story.append(Spacer(1, 4))
    story.append(Paragraph(t(langue, "note_formule"), s["petit"]))
    if total > 0:
        story.append(Paragraph(t(langue, "note_cumul", k=k, n=total, lo=agregat["ic_bas"], hi=agregat["ic_haut"]), s["petit"]))

    if k > 1:   # tableau récapitulatif par image
        lignes = [[a["nom"], str(a["n_parasitees"] + a["n_saines"]), str(a["n_parasitees"]), f"{a['parasitemie']:.2f} %",
                   t(langue, "q_verif" if a["qualite"]["codes"] else "q_ok")] for a in analyses]
        story.append(Spacer(1, 6))
        story.append(_tableau_donnees([t(langue, "th_image"), t(langue, "th_cellules"), t(langue, "th_para"),
                                       t(langue, "th_parasitemie"), t(langue, "th_qualite")], lignes,
                                      [LARGEUR_UTILE - 4 * 2.6 * cm] + [2.6 * cm] * 4, s))

    story.append(Spacer(1, 8))
    if k == 1:
        story.append(KeepTogether([_image_pdf(analyses[0]["image_annotee"], LARGEUR_UTILE, 8.4 * cm),
                                   Paragraph(t(langue, "leg_annot"), s["legende"])]))
    else:
        vignettes = analyses[:NB_MAX_VIGNETTES]
        cellules = []
        for a in vignettes:
            cellules.append([_image_pdf(a["image_annotee"], LARGEUR_UTILE / 2 - 0.4 * cm, 5.6 * cm),
                             Paragraph(_propre(a["nom"]), s["legende"])])
        lignes_grille = []
        for i in range(0, len(cellules), 2):
            paire = cellules[i:i + 2]
            if len(paire) == 1:
                paire.append(["", ""])
            lignes_grille.append([paire[0][0], paire[1][0]])
            lignes_grille.append([paire[0][1], paire[1][1]])
        grille = Table(lignes_grille, colWidths=[LARGEUR_UTILE / 2] * 2)
        grille.setStyle(TableStyle([("ALIGN", (0, 0), (-1, -1), "CENTER"), ("VALIGN", (0, 0), (-1, -1), "MIDDLE")]))
        story.append(grille)
        story.append(Paragraph(t(langue, "leg_annot"), s["legende"]))

    story += _bloc_qualite(analyses, s, langue)

    if k == 1:
        specifiques = [(t(langue, "r_image"), analyses[0]["nom"] or t(langue, "r_image_defaut")),
                       (t(langue, "r_taille"), f"{analyses[0]['taille'][0]} x {analyses[0]['taille'][1]} {t(langue, 'r_pixels')}")]
    else:
        specifiques = [(t(langue, "r_images"), f"{k} : " + ", ".join(a["nom"] for a in analyses))]
    specifiques += [(t(langue, "r_modele_det"), t(langue, "r_modele_det_val")), (t(langue, "r_empreinte"), modele_info.get("empreinte", "")),
                    (t(langue, "r_seuil_conf"), f"{confiance:.2f}"), (t(langue, "r_donnees"), t(langue, "r_donnees_bbbc"))]
    if decision:
        specifiques.append((t(langue, "r_regle"), description_regle(decision, langue)))
    story += _bloc_tracabilite(s, langue, id_rapport, specifiques)
    story += _bloc_limites(s, langue)
    story += _bloc_validation(s, langue)
    return _construire(story, langue, id_rapport, t(langue, "titre_frottis"))


# ----------------------------------------------------------------------------------------
# RAPPORT PDF : cellule isolée
# ----------------------------------------------------------------------------------------
def rapport_cellule_pdf(res, nom_image=None, patient=None, modele_info=None, langue="fr"):
    """res : dictionnaire renvoyé par logique.analyser_cellule (proba, seuil, suspecte, originale, gradcam, qualite...)."""
    s = _styles()
    id_rapport = _identifiant_rapport()
    p, seuil = res["proba"], res["seuil"]
    modele_info = modele_info or {}
    couleur = ROUGE if res["suspecte"] else VERT

    story = [Paragraph(t(langue, "titre_cellule"), s["titre"]), Paragraph(t(langue, "sous_cellule"), s["petit"])]
    story += _blocs_patient(patient, s, langue)
    story.append(Paragraph(t(langue, "sec_resultat"), s["section"]))
    story.append(_tableau_kpi([(f"{p:.1%}", t(langue, "k_proba"), couleur), (f"{seuil:.2f}", t(langue, "k_seuil"), TURQUOISE),
                               (t(langue, "v_suspecte" if res["suspecte"] else "v_saine"), t(langue, "k_verdict"), couleur)], s))
    story.append(Spacer(1, 8))
    if res["suspecte"]:
        story.append(_cadre(t(langue, "verdict_cell_susp"), colors.HexColor("#fef2f2"), colors.HexColor("#fca5a5"), s))
    else:
        story.append(_cadre(t(langue, "verdict_cell_saine"), colors.HexColor("#f0fdf4"), colors.HexColor("#86efac"), s))
    story.append(Spacer(1, 8))
    largeur_img = (LARGEUR_UTILE - 1 * cm) / 2
    images = Table([[_image_pdf(res["originale"], largeur_img, 6.5 * cm), _image_pdf(res["gradcam"], largeur_img, 6.5 * cm)],
                    [Paragraph(t(langue, "leg_cellule"), s["legende"]), Paragraph(t(langue, "leg_gradcam"), s["legende"])]],
                   colWidths=[LARGEUR_UTILE / 2] * 2)
    images.setStyle(TableStyle([("ALIGN", (0, 0), (-1, -1), "CENTER"), ("VALIGN", (0, 0), (-1, -1), "MIDDLE")]))
    story.append(KeepTogether([images]))

    if "qualite" in res:
        story += _bloc_qualite([{"nom": nom_image or t(langue, "r_image_defaut"), "qualite": res["qualite"]}], s, langue)

    specifiques = [(t(langue, "r_image"), nom_image or t(langue, "r_image_defaut")),
                   (t(langue, "r_modele_clf"), t(langue, "r_clf_val", nom=res.get("nom_modele", ""))),
                   (t(langue, "r_empreinte"), modele_info.get("empreinte", "")),
                   (t(langue, "r_seuil_dec"), t(langue, "r_seuil_dec_val", seuil=seuil)),
                   (t(langue, "r_donnees"), t(langue, "r_donnees_nih"))]
    story += _bloc_tracabilite(s, langue, id_rapport, specifiques)
    story += _bloc_limites(s, langue)
    story += _bloc_validation(s, langue)
    return _construire(story, langue, id_rapport, t(langue, "titre_cellule"))


# ----------------------------------------------------------------------------------------
# SUIVI : phrases, graphique et rapport PDF
# ----------------------------------------------------------------------------------------
def phrases_suivi(comparaison, langue="fr"):
    """Transforme le résultat de logique.comparer_fiches en phrases lisibles : (variations, alertes)."""
    fmt = t(langue, "format_jour")
    if len(comparaison["lignes"]) < 2:
        variations = [t(langue, "s_une_seule")]
    else:
        cles = {"stable": "s_stable", "baisse": "s_baisse", "hausse": "s_hausse"}
        variations = [t(langue, cles[tr["tendance"]], d1=tr["de"].strftime(fmt), d2=tr["vers"].strftime(fmt),
                        p1=tr["p_avant"], p2=tr["p_apres"]) for tr in comparaison["transitions"]]
    alertes = [t(langue, "a_" + code) for code in comparaison["alertes"]]
    return variations, alertes


def figure_suivi(lignes, langue="fr"):
    """Graphique de l'évolution de la parasitémie avec barres d'intervalle de confiance. Renvoie une Figure matplotlib."""
    from matplotlib.figure import Figure
    fig = Figure(figsize=(7.5, 3.4), dpi=150)
    ax = fig.subplots()
    x = [l["date"] for l in lignes]
    y = [l["parasitemie"] for l in lignes]
    erreur = [[max(0.0, l["parasitemie"] - l["ic_bas"]) for l in lignes], [max(0.0, l["ic_haut"] - l["parasitemie"]) for l in lignes]]
    ax.errorbar(x, y, yerr=erreur, fmt="o-", color="#0e7490", ecolor="#94a3b8", capsize=5, linewidth=2, markersize=7)
    ax.set_title(t(langue, "s_graph_titre"), fontsize=11, fontweight="bold")
    ax.set_ylabel(t(langue, "s_graph_y"))
    ax.set_xlabel(t(langue, "s_graph_legende"), fontsize=8, color="#64748b")
    ax.set_ylim(bottom=0)
    ax.grid(alpha=0.3)
    fig.autofmt_xdate()
    fig.tight_layout()
    return fig


def rapport_suivi_pdf(comparaison, langue="fr"):
    """Rapport PDF de suivi : tableau des analyses, graphique, variations, points d'attention, cadre de validation."""
    s = _styles()
    id_rapport = _identifiant_rapport()
    lignes = comparaison["lignes"]
    fmt = t(langue, "format_jour")
    ids = sorted({str(l["patient_id"]).strip() for l in lignes if str(l["patient_id"]).strip()})

    story = [Paragraph(t(langue, "titre_suivi"), s["titre"]), Paragraph(t(langue, "sous_suivi"), s["petit"]),
             Paragraph(t(langue, "s_patient"), s["section"]),
             _tableau_cle_valeur([(t(langue, "s_patient"), " / ".join(ids))], s, langue),
             Paragraph(t(langue, "sec_resultat"), s["section"])]
    donnees = [[l["date"].strftime(fmt), t(langue, "s_src_prelevement" if l["date_source"] == "prelevement" else "s_src_analyse"),
                f"{l['parasitemie']:.2f}", f"{l['ic_bas']:.2f} – {l['ic_haut']:.2f}", str(l["n_cellules"]), str(l["n_images"]),
                t(langue, "court_" + l["statut"]) if l.get("statut") in ("positif", "negatif", "non_concluant") else ""]
               for l in lignes]
    story.append(_tableau_donnees([t(langue, "s_th_date"), t(langue, "s_th_source"), t(langue, "s_th_parasitemie"),
                                   t(langue, "s_th_ic"), t(langue, "s_th_cellules"), t(langue, "s_th_images"), t(langue, "s_th_statut")], donnees,
                                  [2.4 * cm, 3.0 * cm, 2.6 * cm, 3.2 * cm, 1.9 * cm, 1.6 * cm, LARGEUR_UTILE - 14.7 * cm], s))
    story.append(Spacer(1, 8))
    figure = figure_suivi(lignes, langue)
    tampon = io.BytesIO()
    figure.savefig(tampon, format="png", dpi=150)
    tampon.seek(0)
    story.append(RLImage(tampon, width=LARGEUR_UTILE, height=LARGEUR_UTILE * 3.4 / 7.5))

    variations, alertes = phrases_suivi(comparaison, langue)
    story.append(Paragraph(t(langue, "s_trans_titre"), s["section"]))
    story.append(_cadre("<br/>".join(escape(v) for v in variations), colors.HexColor("#f0f9ff"), colors.HexColor("#7dd3fc"), s, 0.8))
    if alertes:
        story.append(Paragraph(t(langue, "s_alertes"), s["section"]))
        story.append(_cadre("<br/>".join("• " + escape(a) for a in alertes), colors.HexColor("#fffbeb"), colors.HexColor("#fcd34d"), s, 0.8))
    story.append(Spacer(1, 6))
    story.append(Paragraph(t(langue, "s_prudence"), s["petit"]))
    story += _bloc_limites(s, langue)
    story += _bloc_validation(s, langue)
    return _construire(story, langue, id_rapport, t(langue, "titre_suivi"))


# ----------------------------------------------------------------------------------------
# RAPPORTS TEXTE (courts, toujours disponibles)
# ----------------------------------------------------------------------------------------
def _entete_texte(cle_titre, noms_images, patient, langue):
    lignes = [t(langue, cle_titre), t(langue, "txt_non_diag"), "",
              f"{t(langue, 'txt_date')} : " + datetime.datetime.now().strftime(t(langue, "format_date")),
              f"{t(langue, 'txt_images' if len(noms_images) > 1 else 'txt_image')} : "
              + (", ".join(noms_images) if noms_images else t(langue, "r_image_defaut"))]
    p = patient or {}
    infos = [("f_nom", p.get("nom")), ("f_age", p.get("age")), ("f_sexe", p.get("sexe")), ("f_date", p.get("date_prelevement")),
             ("f_medecin", p.get("medecin")), ("txt_notes", p.get("notes"))]
    infos = [(cle, v) for cle, v in infos if v and str(v).strip()]
    if infos:
        lignes.append("")
        lignes += [f"{t(langue, cle)} : {str(v).strip()}" for cle, v in infos]
    return lignes


def rapport_frottis_texte(agregat, confiance=0.25, patient=None, langue="fr", decision=None):
    analyses = agregat["images"]
    lignes = _entete_texte("txt_titre_frottis", [a["nom"] for a in analyses], patient, langue)
    if decision:
        titre_d, detail_d, _ = libelle_decision(decision, agregat, langue)
        lignes += ["", f"{t(langue, 'sec_depistage').upper()} : {titre_d}", detail_d, f"{t(langue, 'r_regle')} : {description_regle(decision, langue)}"]
    lignes += ["", f"{t(langue, 'txt_seuil_conf')} : {confiance:.2f}", f"{t(langue, 'txt_cellules')} : {agregat['total']}",
               f"{t(langue, 'txt_para')} : {agregat['n_parasitees']}", f"{t(langue, 'txt_saines')} : {agregat['n_saines']}",
               f"{t(langue, 'txt_parasitemie')} : {agregat['parasitemie']:.2f} %",
               f"{t(langue, 'txt_ic')} : {agregat['ic_bas']:.2f} – {agregat['ic_haut']:.2f} %"]
    if agregat["n_images"] > 1:
        lignes += ["", f"{t(langue, 'txt_par_image')} :"]
        for a in analyses:
            drapeau = f"  [{t(langue, 'txt_qualite')}]" if a["qualite"]["codes"] else ""
            lignes.append(f"- {a['nom']} : {a['n_parasitees'] + a['n_saines']} / {a['n_parasitees']} / {a['parasitemie']:.2f} %{drapeau}")
        lignes.append(f"  ({t(langue, 'txt_cellules')} / {t(langue, 'txt_para')} / {t(langue, 'txt_parasitemie')})")
    elif analyses and analyses[0]["qualite"]["codes"]:
        lignes += ["", f"{t(langue, 'txt_qualite')} : " + " ".join(Q.MESSAGES[langue][c] for c in analyses[0]["qualite"]["codes"])]
    lignes += ["", t(langue, "txt_a_confirmer")]
    return "\n".join(lignes)


def rapport_cellule_texte(res, nom_image=None, patient=None, langue="fr"):
    lignes = _entete_texte("txt_titre_cellule", [nom_image] if nom_image else [], patient, langue)
    lignes += ["", f"{t(langue, 'txt_modele')} : {res.get('nom_modele', '')}",
               f"{t(langue, 'txt_proba')} : {res['proba']:.1%}", f"{t(langue, 'txt_seuil_dec')} : {res['seuil']:.2f}",
               f"{t(langue, 'txt_verdict')} : " + t(langue, "txt_susp" if res["suspecte"] else "txt_saine")]
    if res.get("qualite", {}).get("codes"):
        lignes += ["", f"{t(langue, 'txt_qualite')} : " + " ".join(Q.MESSAGES[langue][c] for c in res["qualite"]["codes"])]
    lignes += ["", t(langue, "txt_a_confirmer")]
    return "\n".join(lignes)
