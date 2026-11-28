"""Interfaces Streamlit (parcours complets, test automatisé de l'application) et Gradio (fonctions appelées directement)."""
import json
import os

import numpy as np
import pytest
import streamlit as st
from PIL import Image
from streamlit.testing.v1 import AppTest

from application import logique as L
from conftest import FauxDetecteur, fabriquer_png

CHEMIN_APP = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "application", "app_streamlit.py")


@pytest.fixture
def systeme(tmp_path, monkeypatch):
    """Faux modèles + dossier de résultats temporaire : l'interface réelle tourne sans GPU ni fichiers .pt."""
    from src import modeles
    resultats = tmp_path / "resultats"
    for d in ("exemples_frottis", "exemples_cellules", "figures"):
        os.makedirs(resultats / d)
    for nom in ("f1.png", "f2.png", "f3.png", "f4.png"):
        (resultats / "exemples_frottis" / nom).write_bytes(fabriquer_png(640, 480))
    (resultats / "exemples_cellules" / "c1.png").write_bytes(fabriquer_png(130, 130))
    monkeypatch.setattr(L, "DOSSIER_RESULTATS", str(resultats))
    monkeypatch.setattr(L, "CHEMIN_REGLE", str(tmp_path / "regle.json"))
    monkeypatch.setattr(L, "CHEMIN_REFERENTIEL", str(tmp_path / "ref.json"))
    monkeypatch.setattr(L, "etat_modeles", lambda: {"detecteur": True, "classifieur": True})
    monkeypatch.setattr(L, "charger_detecteur", lambda: FauxDetecteur())
    monkeypatch.setattr(L, "charger_classifieur", lambda: (modeles.SimpleCNN().eval(), {"nom": "simple_cnn", "taille": 128, "seuil": 0.3}))
    monkeypatch.setattr(L, "info_modele", lambda nom: {"empreinte": "test1234abcd"})
    st.cache_resource.clear()
    return resultats


def _qualite_ok():
    return {"codes": [], "niveau": "bon", "messages": [], "calibre": True, "mesures": {}}


def _analyse_factice(par_nom):
    """Remplace l'analyse réelle : (parasitées, saines, qualité correcte ?) selon le nom de l'image."""
    def analyser(img, detecteur, conf, nom=None):
        p, s, ok = par_nom.get(nom, (1, 49, False))
        return {"image_annotee": np.zeros((120, 160, 3), np.uint8), "n_parasitees": p, "n_saines": s, "parasitemie": 100 * p / (p + s),
                "nom": nom, "taille": img.size, "qualite": _qualite_ok() if ok else L.evaluer_qualite(img, "frottis")}
    return analyser


def test_rendu_initial(systeme):
    at = AppTest.from_file(CHEMIN_APP, default_timeout=180).run()
    assert not at.exception
    assert [t.label.strip() for t in at.tabs] == ["🩸  Frottis complet", "🧫  Cellule isolée", "📈  Suivi du patient", "📊  Performances", "ℹ️  À propos"]
    assert at.selectbox(key="langue_rapport").options == ["Français", "English"]
    texte = " ".join(m.value for m in at.markdown)
    for attendu in ("sans connexion internet", "Outil d'aide à la décision", "Commencez ici", "Comment fonctionne"):
        assert attendu in texte


def test_trois_issues_du_depistage_patient(systeme, monkeypatch):
    monkeypatch.setattr(L, "analyser_frottis", _analyse_factice({"f1.png": (2, 48, False), "f2.png": (0, 50, True), "f4.png": (0, 400, True)}))
    at = AppTest.from_file(CHEMIN_APP, default_timeout=180).run()
    at.multiselect(key="ex_frottis").select("f1.png").run()
    at.button(key="btn_frottis").click().run()
    assert not at.exception and "DÉPISTAGE POSITIF — paludisme probable" in " ".join(m.value for m in at.markdown)
    at.multiselect(key="ex_frottis").unselect("f1.png").select("f2.png").run()
    at.button(key="btn_frottis").click().run()
    assert "DÉPISTAGE NON CONCLUANT" in " ".join(m.value for m in at.markdown) and "seulement 50 cellules" in " ".join(m.value for m in at.markdown)
    at.multiselect(key="ex_frottis").unselect("f2.png").select("f4.png").run()
    at.button(key="btn_frottis").click().run()
    assert "DÉPISTAGE NÉGATIF" in " ".join(m.value for m in at.markdown)
    assert "ne constitue pas un diagnostic" in " ".join(c.value for c in at.caption)


def test_plusieurs_images_cumul_tableau_et_telechargements(systeme, monkeypatch):
    monkeypatch.setattr(L, "analyser_frottis", _analyse_factice({"f1.png": (2, 48, False), "f2.png": (0, 50, True), "f3.png": (5, 45, False)}))
    at = AppTest.from_file(CHEMIN_APP, default_timeout=180).run()
    at.multiselect(key="ex_frottis").select("f1.png").select("f2.png").select("f3.png").run()
    assert "Contrôle automatique de la qualité" in " ".join(m.value for m in at.markdown)
    at.button(key="btn_frottis").click().run()
    texte = " ".join(m.value for m in at.markdown)
    assert "Parasitémie cumulée" in texte and "intervalle de confiance à 95 %" in texte and "150" in texte
    assert len(at.dataframe) == 1 and len(at.dataframe[0].value) == 3
    assert len(at.get("download_button")) == 4, "PDF, texte, fiche de suivi, archive des images"
    assert any("Per-image detail" not in c.value and "Détail par image" in c.value for c in at.get("code"))
    at.selectbox(key="langue_rapport").select("English").run()
    assert any("SCREENING RESULT : POSITIVE SCREENING" in c.value and "Per-image detail" in c.value for c in at.get("code"))
    at.multiselect(key="ex_frottis").unselect("f2.png").unselect("f3.png").run()
    at.button(key="btn_frottis").click().run()
    assert not at.dataframe and len(at.get("download_button")) == 4, "une seule image : pas de tableau, image PNG au lieu de l'archive"


def test_cellule_isolee_avec_gradcam(systeme):
    at = AppTest.from_file(CHEMIN_APP, default_timeout=180).run()
    at.selectbox(key="ex_cellule").select("c1.png").run()
    at.button(key="btn_cellule").click().run()
    assert not at.exception
    texte = " ".join(m.value for m in at.markdown)
    assert ("Cellule suspecte" in texte or "probablement saine" in texte) and "Grad-CAM" in texte and "Qualité" in texte
    assert len(at.get("download_button")) == 3


def test_suivi_des_fiches(systeme, monkeypatch):
    def fiche(date, p, n):
        k = round(p * n / 100)
        lo, hi = L.intervalle_wilson(k, n)
        return {"type": L.TYPE_FICHE, "version": 1, "date_analyse": "2026-11-22T10:00:00", "patient": {"id": "P-1", "date_prelevement": date},
                "n_images": 3, "n_cellules": n, "n_parasitees": k, "n_saines": n - k, "parasitemie": p, "ic95": [100 * lo, 100 * hi],
                "seuil_confiance": .25, "empreinte_modele": "abc", "images_a_verifier": 0, "statut": "positif"}

    class Faux:
        def __init__(self, nom, octets):
            self.name, self._b = nom, octets

        def getvalue(self):
            return self._b
    deposes = [Faux("a.json", json.dumps(fiche("01/11/2026", 8.0, 600)).encode()), Faux("b.json", json.dumps(fiche("15/11/2026", 1.0, 600)).encode()),
               Faux("mauvais.json", b"pas du json")]
    original = st.file_uploader
    monkeypatch.setattr(st, "file_uploader", lambda label, *a, **k: deposes if k.get("key") == "up_suivi" else original(label, *a, **k))
    at = AppTest.from_file(CHEMIN_APP, default_timeout=180).run()
    assert not at.exception and "Diminution apparente" in " ".join(m.value for m in at.markdown)
    assert any("mauvais.json" in e.value and "illisible" in e.value for e in at.error)
    assert len(at.dataframe[0].value) == 2


def test_fichier_invalide_refuse_a_l_envoi(systeme, monkeypatch):
    class Faux:
        name, _b = "virus.png", b"MZ\x90 pas une image"

        def getvalue(self):
            return self._b
    original = st.file_uploader
    monkeypatch.setattr(st, "file_uploader", lambda label, *a, **k: [Faux()] if k.get("key") == "up_frottis" else original(label, *a, **k))
    at = AppTest.from_file(CHEMIN_APP, default_timeout=180).run()
    assert any("pas une image valide" in e.value for e in at.error)
    assert not any(b.key == "btn_frottis" for b in at.button), "aucune analyse n'est proposée pour un fichier refusé"


def test_modeles_absents_message_d_aide(systeme, monkeypatch):
    monkeypatch.setattr(L, "etat_modeles", lambda: {"detecteur": False, "classifieur": False})
    at = AppTest.from_file(CHEMIN_APP, default_timeout=180).run()
    assert not at.exception and "introuvable" in " ".join(m.value for m in at.markdown)


def test_onglet_performances_lit_les_vrais_fichiers(systeme):
    (systeme / "02_comparaison_modeles.csv").write_text("modèle,accuracy,rappel\nresnet50,0.97,0.96\n")
    (systeme / "04_detection_test.json").write_text(json.dumps({"global": {"mAP50": .5, "mAP50-95": .3, "précision": .6, "rappel": .7}}))
    at = AppTest.from_file(CHEMIN_APP, default_timeout=180).run()
    assert not at.exception and len(at.dataframe) == 1
    assert "mAP50" in " ".join(m.value for m in at.markdown)


# ---------------------------------- Gradio (appel direct des fonctions) ----------------------------------
def test_gradio_parcours(systeme, monkeypatch, tmp_path):
    import application.app as A
    monkeypatch.setattr(A, "_detecteur", lambda: FauxDetecteur(3, 17))
    from src import modeles
    monkeypatch.setattr(A, "_classifieur", lambda: (modeles.SimpleCNN().eval(), {"nom": "simple_cnn", "taille": 128, "seuil": 0.3}))
    chemins = [str(systeme / "exemples_frottis" / n) for n in ("f1.png", "f2.png")]
    galerie, resume, texte, pdf, fiche = A.analyser_frottis(chemins, 0.25, "English", "P-1", "34", "Féminin", "22/11/2026", "Dr X", "")
    assert len(galerie) == 2 and "DÉPISTAGE" in resume and "SCREENING RESULT" in texte
    assert open(pdf, "rb").read(5) == b"%PDF-" and json.load(open(fiche))["type"] == L.TYPE_FICHE
    c = A.analyser_cellule(Image.open(systeme / "exemples_cellules" / "c1.png"), "Français", "", "", "", "", "", "")
    assert set(c[0]) == {"Parasitée", "Saine"} and open(c[4], "rb").read(5) == b"%PDF-"
    t, graphique, pdf_suivi = A.analyser_suivi([fiche, fiche], "Français")
    assert "Évolution" in t and graphique is not None and open(pdf_suivi, "rb").read(5) == b"%PDF-"
    assert A.construire_interface() is not None


def test_gradio_refuse_les_fichiers_invalides(systeme, monkeypatch, tmp_path):
    import gradio as gr
    import application.app as A
    monkeypatch.setattr(A, "_detecteur", lambda: FauxDetecteur())
    faux = tmp_path / "virus.png"
    faux.write_bytes(b"MZ\x90 pas une image")
    with pytest.raises(gr.Error, match="pas une image valide"):
        A.analyser_frottis([str(faux)], 0.25, "Français", "", "", "", "", "", "")
    with pytest.raises(gr.Error, match="Veuillez charger"):
        A.analyser_frottis([], 0.25, "Français", "", "", "", "", "", "")
