"""Contrôle qualité d'image : netteté, luminosité, contraste, résolution, calibration."""
import numpy as np
import pytest
from PIL import ImageEnhance, ImageFilter

from src import qualite as Q
from src.jeu_test import frottis_synthetique


@pytest.fixture(scope="module")
def nette():
    return frottis_synthetique(1, 1000, 750)


def codes(image, type_image="frottis", ref=None):
    return Q.evaluer_qualite(image, type_image, ref)["codes"]


def test_image_nette_sans_alerte(nette):
    assert codes(nette) == []


@pytest.mark.parametrize("nom,transformation,attendu", [
    ("floue", lambda im: im.filter(ImageFilter.GaussianBlur(8)), "flou"),
    ("sombre", lambda im: ImageEnhance.Brightness(im).enhance(0.3), "sombre"),
    ("surexposee", lambda im: ImageEnhance.Brightness(im).enhance(1.7), "clair"),
    ("peu contrastée", lambda im: ImageEnhance.Contrast(im).enhance(0.15), "contraste"),
    ("petite", lambda im: im.resize((400, 300)), "resolution")])
def test_defauts_detectes(nette, nom, transformation, attendu):
    assert attendu in codes(transformation(nette))


def test_mesures_coherentes(nette):
    flou = nette.filter(ImageFilter.GaussianBlur(8))
    assert Q.mesurer(nette)["nettete"] > 20 * Q.mesurer(flou)["nettete"]
    assert Q.mesurer(nette)["luminosite"] > Q.mesurer(ImageEnhance.Brightness(nette).enhance(0.3))["luminosite"]


def test_messages_bilingues(nette):
    flou = nette.filter(ImageFilter.GaussianBlur(8))
    assert "floue" in Q.evaluer_qualite(flou, "frottis", None, "fr")["messages"][0]
    assert "blurred" in Q.evaluer_qualite(flou, "frottis", None, "en")["messages"][0]
    assert Q.evaluer_qualite(nette)["niveau"] == "bon" and Q.evaluer_qualite(flou)["niveau"] == "attention"


def test_calibration_et_referentiel(tmp_path):
    chemins = []
    for s in range(10):
        p = tmp_path / f"f{s}.png"
        frottis_synthetique(s + 10, 800, 600).save(p)
        chemins.append(str(p))
    seuils = Q.calibrer(chemins, "frottis")
    assert seuils["calibre"] and seuils["n_images_calibration"] == 10
    assert seuils["nettete_min"] > 0 and seuils["lum_min"] < seuils["lum_max"] <= 255
    ref = str(tmp_path / "res" / "ref.json")
    Q.sauvegarder_referentiel(ref, "frottis", seuils)
    Q.sauvegarder_referentiel(ref, "cellule", {**seuils, "calibre": True})
    charge = Q.charger_referentiel(ref)
    assert set(charge) == {"frottis", "cellule"}
    assert Q.charger_referentiel(str(tmp_path / "absent.json")) is None
    # une image normale du même type passe, une image floue est signalée avec les seuils calibrés
    normale = frottis_synthetique(99, 800, 600)
    assert codes(normale, "frottis", charge) == []
    assert "flou" in codes(normale.filter(ImageFilter.GaussianBlur(8)), "frottis", charge)
    assert Q.evaluer_qualite(normale, "frottis", charge)["calibre"] is True


def test_calibration_deterministe(tmp_path):
    chemins = []
    for s in range(6):
        p = tmp_path / f"g{s}.png"
        frottis_synthetique(s, 600, 450).save(p)
        chemins.append(str(p))
    assert Q.calibrer(chemins, "frottis", n_max=4) == Q.calibrer(chemins, "frottis", n_max=4)


def test_image_minuscule_ne_plante_pas():
    from PIL import Image
    assert Q.mesurer(Image.new("RGB", (2, 2)))["nettete"] == 0.0
