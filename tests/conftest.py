"""Fixtures communes : environnement isolé pour chaque test, fausses images, faux détecteur (aucun réseau, aucun GPU)."""
import io
import os
import sys

import numpy as np
import pytest
from PIL import Image, ImageDraw

RACINE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if RACINE not in sys.path:
    sys.path.insert(0, RACINE)


@pytest.fixture(autouse=True)
def environnement_isole(monkeypatch):
    """Limites par défaut pour chaque test (les variables d'environnement éventuelles de la machine sont ignorées)."""
    for nom in ("MAX_IMAGES", "MAX_UPLOAD_MB", "MAX_PIXELS_MILLIONS"):
        monkeypatch.delenv(nom, raising=False)
    yield


def fabriquer_png(largeur=240, hauteur=200, graine=0, format_image="PNG"):
    """Fausse image de frottis : fond rose, cellules rondes, textures (pour que la netteté soit mesurable)."""
    rng = np.random.RandomState(graine)
    image = Image.new("RGB", (largeur, hauteur), (225, 200, 210))
    dessin = ImageDraw.Draw(image)
    for _ in range(12):
        x, y = rng.randint(0, max(1, largeur - 40)), rng.randint(0, max(1, hauteur - 40))
        dessin.ellipse([x, y, x + 30, y + 30], fill=(205, 110, 130), outline=(150, 60, 90), width=2)
    bruit = np.asarray(image).astype(np.float32) + rng.normal(0, 6, (hauteur, largeur, 3))
    image = Image.fromarray(np.clip(bruit, 0, 255).astype(np.uint8))
    tampon = io.BytesIO()
    image.save(tampon, format=format_image)
    return tampon.getvalue()


@pytest.fixture
def png_octets():
    return fabriquer_png()


# ---- faux détecteur YOLO : réponses connues d'avance, interface identique à celle d'Ultralytics ----
class _Tenseur:
    def __init__(self, a):
        self.a = np.array(a)

    def cpu(self):
        return self

    def numpy(self):
        return self.a


class _Boites:
    def __init__(self, cls, conf, xyxy):
        self.cls, self.conf, self.xyxy, self.n = _Tenseur(cls), _Tenseur(conf), _Tenseur(xyxy), len(cls)

    def __len__(self):
        return self.n


class _Resultat:
    def __init__(self, cls, conf, xyxy):
        self.boxes = _Boites(cls, conf, xyxy)


class FauxDetecteur:
    """Détecte toujours `n_para` cellules parasitées (confiance 0,9) et `n_saines` cellules saines (confiance 0,8)."""

    def __init__(self, n_para=2, n_saines=8):
        self.n_para, self.n_saines = n_para, n_saines

    def predict(self, source, conf=0.25, iou=0.5, imgsz=800, verbose=False):
        classes = [0] * self.n_para + [1] * self.n_saines
        confs = [0.9] * self.n_para + [0.8] * self.n_saines
        boites = [[10 + 12 * i, 10, 30 + 12 * i, 40] for i in range(len(classes))]
        garde = [i for i, c in enumerate(confs) if c >= conf]
        return [_Resultat([classes[i] for i in garde], [confs[i] for i in garde], [boites[i] for i in garde])]


@pytest.fixture
def faux_detecteur():
    return FauxDetecteur()


# ---- faux jeu BBBC041 (structure identique au vrai : training.json / test.json + dossier images) ----
def fabriquer_bbbc041(parent, n_train=20, n_test=6, graine=0):
    import json
    import random
    rng = random.Random(graine)
    racine = os.path.join(str(parent), "malaria")
    os.makedirs(os.path.join(racine, "images"), exist_ok=True)

    def items(n, prefixe, largeur, hauteur):
        liste = []
        for i in range(n):
            nom = f"{prefixe}{i}.png"
            Image.new("RGB", (largeur, hauteur), (200, 150, 150)).save(os.path.join(racine, "images", nom))
            objets = []
            for j in range(12):
                r0, c0 = rng.randint(0, hauteur - 130), rng.randint(0, largeur - 130)
                cat = "ring" if (i % 2 == 0 and j == 0) else rng.choice(["red blood cell"] * 8 + ["leukocyte", "difficult"])
                objets.append({"bounding_box": {"minimum": {"r": r0, "c": c0}, "maximum": {"r": r0 + 120, "c": c0 + 125}}, "category": cat})
            liste.append({"image": {"pathname": f"/images/{nom}", "shape": {"r": hauteur, "c": largeur, "channels": 3}}, "objects": objets})
        return liste
    with open(os.path.join(racine, "training.json"), "w") as f:
        json.dump(items(n_train, "tr", 400, 300), f)
    with open(os.path.join(racine, "test.json"), "w") as f:
        json.dump(items(n_test, "te", 480, 360), f)
    return racine


@pytest.fixture
def bbbc_factice(tmp_path):
    return fabriquer_bbbc041(tmp_path)
