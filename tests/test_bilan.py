"""Bilans de diagnostic à coller : ils doivent repérer les anomalies réelles des jeux de données."""
import json
import os
import random

import pytest

from src import bilan as B
from src import detection as D


def noms_nih(n_patients=150, par_patient=30, motif_ok=True):
    elements = []
    rng = random.Random(0)
    for p in range(1, n_patients + 1):
        for k in range(par_patient):
            label = rng.randint(0, 1)
            nom = (f"C{p}P{p}ThinF_IMG_{k}.png" if label else f"C{p}_thinF_IMG_{k}.png") if motif_ok else f"cellule_{p}_{k}.png"
            elements.append((f"/x/{'Parasitized' if label else 'Uninfected'}/{nom}", label))
    return elements


def _bilan_nih(elements):
    from src.donnees import decouper, identifiant_patient, resume_decoupage
    return B.bilan_nih(elements, decouper(elements), identifiant_patient, resume_decoupage)


def test_bilan_nih_conforme():
    elements = noms_nih(n_patients=920, par_patient=30)             # ~27 600 images
    b = _bilan_nih(elements)
    assert b["groupes_patients"] == 920 and b["noms_au_motif_patient_pct"] == 100.0 and b["alertes"] == ["aucune"]
    assert len(b["exemples_de_noms"]["Parasitized"]) == 8 and {l["ensemble"] for l in b["decoupage"]} == {"train", "val", "test"}


def test_bilan_nih_detecte_les_motifs_de_nom_non_reconnus():
    b = _bilan_nih(noms_nih(n_patients=920, par_patient=30, motif_ok=False))
    assert b["noms_au_motif_patient_pct"] == 0.0
    assert any("identifiant_patient" in a for a in b["alertes"]) and any("PAS fait par patient" in a for a in b["alertes"])


def test_bilan_nih_detecte_un_total_inattendu_et_un_desequilibre():
    b = _bilan_nih([(c, 1) for c, _ in noms_nih(n_patients=100, par_patient=30)])
    textes = " ".join(b["alertes"])
    assert "Nombre d'images inattendu" in textes and "non équilibrées" in textes


def test_bilan_bbbc041_structure_correcte(bbbc_factice):
    b = B.bilan_bbbc041(bbbc_factice, D.lire_annotations, D.CORRESPONDANCE_CLASSES)
    assert b["alertes"] == ["aucune"] and b["training.json"]["images"] == 20 and b["test.json"]["images"] == 6
    assert b["training.json"]["apres_regroupement"]["parasitee"] > 0 and "anomalies" in b["training.json"]
    assert 0 < b["training.json"]["pct_parasitees_parmi_cellules_retenues"] < 50


def test_bilan_bbbc041_detecte_les_anomalies(bbbc_factice):
    chemin = os.path.join(bbbc_factice, "training.json")
    items = json.load(open(chemin))
    items[0]["objects"][0]["bounding_box"]["minimum"]["r"], items[0]["objects"][0]["bounding_box"]["maximum"]["r"] = 200, 100   # inversée
    items[1]["objects"][0]["category"] = "stade_inconnu"
    del items[2]["image"]["shape"]
    del items[3]["objects"][0]["bounding_box"]
    items[4]["image"]["shape"]["r"] = 999                                                                               # ne correspond pas à l'image
    os.remove(os.path.join(bbbc_factice, "images", os.path.basename(items[5]["image"]["pathname"])))
    json.dump(items, open(chemin, "w"))
    b = B.bilan_bbbc041(bbbc_factice, D.lire_annotations, D.CORRESPONDANCE_CLASSES)
    anomalies = b["training.json"]["anomalies"]
    for cle in ("boite_inversee", "item_sans_structure", "objet_sans_boite", "image_absente", "taille_json_differente"):
        assert anomalies.get(cle, 0) >= 1, cle
    assert any("stade_inconnu" in a for a in b["alertes"])


def test_bilan_bbbc041_fichier_manquant(tmp_path):
    os.makedirs(tmp_path / "images")
    b = B.bilan_bbbc041(str(tmp_path), D.lire_annotations, D.CORRESPONDANCE_CLASSES)
    assert any("illisible" in a or "Aucun" in a for a in b["alertes"])


def test_bilan_fichiers_et_affichage(tmp_path, capsys):
    (tmp_path / "a.csv").write_text("x,y\n1,2\n")
    B.bilan_fichiers(str(tmp_path), ["a.csv", "absent.csv"])
    sortie = capsys.readouterr().out
    assert "x,y" in sortie and "absent.csv : ABSENT" in sortie
    B.afficher_bilan("TEST", {"é": 1})
    assert "BILAN À COLLER : TEST" in capsys.readouterr().out
