"""Conversion BBBC041 -> YOLO, dessin des détections, parasitémie, règle de décision (choix sur la validation)."""
import os

import numpy as np
import pytest
from PIL import Image

from src import detection as D
from conftest import FauxDetecteur


def test_boite_en_yolo_colonne_est_x_et_ligne_est_y():
    obj = {"bounding_box": {"minimum": {"r": 100, "c": 200}, "maximum": {"r": 200, "c": 400}}}
    assert D.boite_en_yolo(obj, 1000, 500) == pytest.approx((0.3, 0.3, 0.2, 0.2))
    debordante = {"bounding_box": {"minimum": {"r": 450, "c": 950}, "maximum": {"r": 530, "c": 1030}}}
    assert all(0 <= v <= 1 for v in D.boite_en_yolo(debordante, 1000, 500)), "les boîtes qui débordent sont recadrées"


def test_conversion_complete(tmp_path, bbbc_factice):
    yaml, stats = D.convertir_en_yolo(str(tmp_path), str(tmp_path / "yolo"), part_val=0.25)
    assert stats["val"]["images"] == 5 and stats["train"]["images"] == 15 and stats["test"]["images"] == 6
    assert all(s["images_manquantes"] == 0 for s in stats.values())
    assert stats["train"]["ignores"] + stats["val"]["ignores"] > 0, "leucocytes et « difficult » sont ignorés"
    contenu = open(yaml).read()
    assert "0: parasitee" in contenu and "1: saine" in contenu and "test: images/test" in contenu
    assert D.verifier_conversion(str(tmp_path / "yolo"), n=3)
    for split in ("train", "val", "test"):
        assert len(os.listdir(tmp_path / "yolo" / "images" / split)) == len(os.listdir(tmp_path / "yolo" / "labels" / split))


def test_regroupement_des_stades_et_exclusions():
    assert {D.CORRESPONDANCE_CLASSES[c] for c in ("ring", "trophozoite", "schizont", "gametocyte")} == {0}
    assert D.CORRESPONDANCE_CLASSES["red blood cell"] == 1
    assert "leukocyte" not in D.CORRESPONDANCE_CLASSES and "difficult" not in D.CORRESPONDANCE_CLASSES


def test_conversion_est_reproductible(tmp_path, bbbc_factice):
    _, s1 = D.convertir_en_yolo(str(tmp_path), str(tmp_path / "a"), 0.25, graine=1)
    _, s2 = D.convertir_en_yolo(str(tmp_path), str(tmp_path / "b"), 0.25, graine=1)
    assert s1 == s2 and sorted(os.listdir(tmp_path / "a" / "images" / "val")) == sorted(os.listdir(tmp_path / "b" / "images" / "val"))


def test_parasitemie_et_verite_terrain(tmp_path):
    assert D.calculer_parasitemie(1, 9) == 10.0 and D.calculer_parasitemie(0, 0) == 0.0
    (tmp_path / "x.txt").write_text("0 0.5 0.5 0.1 0.1\n1 0.2 0.2 0.1 0.1\n1 0.3 0.3 0.1 0.1\n\n")
    assert D.compter_verite(str(tmp_path / "x.txt")) == (1, 2) and D.compter_verite(str(tmp_path / "absent.txt")) == (0, 0)


def test_dessin_des_detections():
    img = Image.new("RGB", (800, 600), (255, 255, 255))
    arr = D.dessiner_detections(img, np.array([[100, 100, 200, 200], [300, 300, 420, 420]], float), np.array([0, 1]), np.array([0.87, 0.95]))
    rouge = (arr[..., 0] > 200) & (arr[..., 1] < 80) & (arr[..., 2] < 80)
    vert = (arr[..., 1] > 140) & (arr[..., 0] < 60) & (arr[..., 2] < 100)
    assert rouge[95:205, 95:205].sum() > 100 and vert[295:425, 295:425].sum() > 100 and rouge[295:425, 295:425].sum() == 0
    assert (D.dessiner_detections(img, np.zeros((0, 4)), np.array([], int), np.array([])) == 255).all()


def test_predire_frottis_avec_faux_detecteur():
    img = Image.new("RGB", (300, 200), (220, 190, 200))
    r = D.predire_frottis(FauxDetecteur(2, 8), img, conf=0.25)
    assert (r["n_parasitees"], r["n_saines"]) == (2, 8) and r["parasitemie"] == pytest.approx(20.0)
    assert r["confiances_parasitees"] == [0.9, 0.9] and r["image_annotee"].shape == (200, 300, 3)
    assert D.predire_frottis(FauxDetecteur(2, 8), img, conf=0.85)["n_saines"] == 0, "le seuil de confiance filtre les détections"


class DetecteurParImage:
    """Images positives : 2 détections fortes (0,9 et 0,6) ; négatives : une fausse alerte faible (0,2) une fois sur quatre."""
    def predire_positif(self, source):
        return D.compter_verite(source.replace("images", "labels").rsplit(".", 1)[0] + ".txt")[0] > 0

    def predict(self, source, conf, imgsz, verbose):
        from conftest import _Resultat
        idx = int("".join(ch for ch in os.path.basename(source).split(".")[0] if ch.isdigit()))
        if self.predire_positif(source):
            cls, sc = [0, 0, 1], [0.9, 0.6, 0.8]
        else:
            cls, sc = ([0, 1], [0.2, 0.8]) if idx % 4 == 1 else ([1], [0.8])
        garde = [i for i, c in enumerate(sc) if c >= conf]
        return [_Resultat([cls[i] for i in garde], [sc[i] for i in garde], [[0, 0, 5, 5]] * len(garde))]


def test_choix_de_la_regle_sur_la_validation(tmp_path, bbbc_factice):
    D.convertir_en_yolo(str(tmp_path), str(tmp_path / "yolo"), part_val=0.5)
    lignes, n = D.evaluer_regles_image(DetecteurParImage(), str(tmp_path / "yolo"), "val")
    assert n == 10
    regle = D.choisir_regle(lignes, rappel_min=0.95)
    assert regle["rappel"] == 1.0 and regle["specificite"] == 1.0 and regle["confiance"] >= 0.25
    bas = [l for l in lignes if l["confiance"] == 0.10 and l["min_parasitees"] == 1][0]
    assert bas["fp"] > 0 and bas["specificite"] < 1.0, "une confiance trop basse produit des fausses alertes"
    assert [l for l in lignes if l["confiance"] == 0.10 and l["min_parasitees"] == 5][0]["rappel"] == 0.0


def test_choix_de_la_regle_sans_image_negative():
    nan = float("nan")
    lignes = [{"confiance": 0.25, "min_parasitees": 1, "rappel": 1.0, "specificite": nan},
              {"confiance": 0.25, "min_parasitees": 2, "rappel": 0.5, "specificite": nan}]
    assert D.choisir_regle(lignes, 0.95)["min_parasitees"] == 1 and D.choisir_regle(lignes, 1.1)["rappel"] == 1.0


def test_evaluation_de_la_parasitemie_par_image(tmp_path, bbbc_factice):
    D.convertir_en_yolo(str(tmp_path), str(tmp_path / "yolo"), part_val=0.25)
    lignes, resume = D.evaluer_parasitemie(FauxDetecteur(1, 9), str(tmp_path / "yolo"), "test", conf=0.25, imgsz=320)
    assert resume["images_evaluees"] == 6 and len(lignes) == 6
    assert resume["image_rappel"] == 1.0 and resume["erreur_absolue_moyenne_parasitemie"] >= 0
