"""Rapports PDF et texte (frottis multi-images, cellule, suivi), en français et en anglais."""
import io

import numpy as np
import pytest
from pypdf import PdfReader

from application import logique as L
from application import rapport_pdf as R
from test_logique import REGLE, fiche, img


def texte_pdf(octets):
    assert octets[:5] == b"%PDF-"
    return "\n".join(p.extract_text() for p in PdfReader(io.BytesIO(octets)).pages)


PATIENT = {"nom": "Aïssatou Ndiaye-Çelik <b>test</b> & Cie 😀", "age": "34 ans", "sexe": "Féminin", "date_prelevement": "22/11/2026",
           "medecin": "Dr Koné", "notes": "Fièvre depuis 3 jours ≥ 2"}


def cellule(suspecte=True):
    c = np.full((64, 64, 3), 180, np.uint8)
    return {"proba": 0.91 if suspecte else 0.05, "seuil": 0.31, "suspecte": suspecte, "nom_modele": "resnet50", "originale": c,
            "gradcam": c[:, ::-1], "qualite": {"codes": ["sombre"], "calibre": False, "messages": [], "niveau": "attention", "mesures": {}}}


@pytest.mark.parametrize("langue,titre", [("fr", "DÉPISTAGE POSITIF"), ("en", "POSITIVE SCREENING")])
def test_pdf_frottis_positif(langue, titre):
    ag = L.agreger([img("champ_1.png", 4, 56), img("champ_2.png", 3, 57, ["flou"])])
    texte = texte_pdf(R.rapport_frottis_pdf(ag, 0.25, PATIENT, {"empreinte": "abc123"}, langue, L.decider(ag, REGLE, 0.25)))
    for attendu in (titre, "champ_1.png", "abc123", "Aïssatou", "Koné", "5.83 %"):
        assert attendu in texte, attendu
    assert "<b>test</b>" in texte, "le balisage saisi par l'utilisateur est affiché tel quel, pas interprété"
    assert "😀" not in texte, "les emojis non affichables sont retirés"
    assert "P. vivax" in texte and ("calibrée" in texte or "calibrated" in texte)


def test_pdf_les_trois_issues_et_sans_decision():
    cas = {"positif": [img("a", 5, 295)], "negatif": [img("a", 0, 400)], "non_concluant": [img("a", 0, 40)]}
    for statut, analyses in cas.items():
        ag = L.agreger(analyses)
        d = L.decider(ag, REGLE, 0.25)
        assert d["statut"] == statut
        assert R.libelle_decision(d, ag, "fr")[0] in texte_pdf(R.rapport_frottis_pdf(ag, 0.25, None, {}, "fr", d))
    sans = texte_pdf(R.rapport_frottis_pdf(L.agreger([img("a", 0, 0)]), 0.25, None, {}, "fr"))
    assert "Aucune cellule détectée" in sans and "Non renseigné" in sans


def test_pdf_cellule_fr_en():
    assert "Cellule suspecte" in texte_pdf(R.rapport_cellule_pdf(cellule(True), "c.png", PATIENT, {"empreinte": "xx"}, "fr"))
    assert "Probably healthy cell" in texte_pdf(R.rapport_cellule_pdf(cellule(False), "c.png", None, {}, "en"))


def test_pdf_suivi_fr_en():
    comp = L.comparer_fiches([fiche("10/11/2026", 8.0, 600), fiche("24/11/2026", 1.0, 600)])
    assert comp["transitions"][0]["tendance"] == "baisse"
    fr = texte_pdf(R.rapport_suivi_pdf(comp, "fr"))
    assert "Rapport de suivi" in fr and "Diminution apparente" in fr
    en = texte_pdf(R.rapport_suivi_pdf(comp, "en")).replace("\n", " ")
    assert "follow-up report" in en and "Apparent decrease" in en
    stable = L.comparer_fiches([fiche("10/11/2026", 6.0, 500), fiche("17/11/2026", 3.2, 480)])
    assert stable["transitions"][0]["tendance"] == "stable", "intervalles qui se chevauchent : pas de différence nette"


def test_pdf_page_de_validation_a_signer():
    ag = L.agreger([img("a", 5, 295)])
    texte = texte_pdf(R.rapport_frottis_pdf(ag, 0.25, None, {}, "fr", L.decider(ag, REGLE, 0.25)))
    assert "Validation et orientation" in texte and "signature" in texte and "pas un diagnostic" in texte.replace("ni un diagnostic, ni une prescription", "pas un diagnostic")


def test_rapports_texte():
    ag = L.agreger([img("a.png", 4, 56), img("b.png", 0, 60, ["flou"])])
    d = L.decider(ag, REGLE, 0.25)
    fr = R.rapport_frottis_texte(ag, 0.25, PATIENT, "fr", d)
    en = R.rapport_frottis_texte(ag, 0.25, PATIENT, "en", d)
    assert "RÉSULTAT DU DÉPISTAGE" in fr and "Détail par image" in fr and "Qualité d'image à vérifier" in fr
    assert "SCREENING RESULT" in en and "Per-image detail" in en
    assert "Verdict : cellule suspecte" in R.rapport_cellule_texte(cellule(True), "c.png", None, "fr")


def test_figure_de_suivi():
    comp = L.comparer_fiches([fiche("10/11/2026", 6.0, 500), fiche("17/11/2026", 3.2, 480)])
    fig = R.figure_suivi(comp["lignes"], "fr")
    assert fig.axes[0].get_title() == "Parasitémie estimée au cours du temps"
