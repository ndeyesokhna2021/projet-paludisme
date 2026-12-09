
import json
import os
import random

import numpy as np
from PIL import Image

COTE_MESURE = {"frottis": 800, "cellule": 128}

SEUILS_PAR_DEFAUT = {
    "frottis": {"nettete_min": 10.0, "lum_min": 60.0, "lum_max": 225.0, "contraste_min": 15.0, "cote_min": 500},
    "cellule": {"nettete_min": 10.0, "lum_min": 40.0, "lum_max": 225.0, "contraste_min": 10.0, "cote_min": 0},
}

MESSAGES = {
    "fr": {
        "flou": "Image possiblement floue (netteté faible) : les petits parasites peuvent être manqués.",
        "sombre": "Image trop sombre : vérifier l'éclairage du microscope.",
        "clair": "Image trop claire ou surexposée : des détails peuvent être perdus.",
        "contraste": "Contraste faible : les cellules se distinguent mal du fond.",
        "resolution": "Résolution faible : les petits parasites peuvent être manqués.",
        "ok": "Qualité d'image correcte.",
    },
    "en": {
        "flou": "Image possibly blurred (low sharpness): small parasites may be missed.",
        "sombre": "Image too dark: check the microscope lighting.",
        "clair": "Image too bright or overexposed: details may be lost.",
        "contraste": "Low contrast: cells are hard to tell apart from the background.",
        "resolution": "Low resolution: small parasites may be missed.",
        "ok": "Image quality is acceptable.",
    },
}


def _gris(image_pil, cote_max):
    """Image en niveaux de gris (tableau float32 0-255), réduite si elle dépasse 'cote_max' pixels."""
    gris = image_pil.convert("L")
    largeur, hauteur = gris.size
    echelle = cote_max / max(largeur, hauteur)
    if echelle < 1:
        gris = gris.resize((max(1, int(largeur * echelle)), max(1, int(hauteur * echelle))), Image.BILINEAR)
    return np.asarray(gris, dtype=np.float32)


def mesurer(image_pil, type_image="frottis"):
    """Renvoie les mesures de qualité d'une image : netteté, luminosité, contraste, résolution."""
    g = _gris(image_pil, COTE_MESURE[type_image])
    if min(g.shape) < 3:
        return {"nettete": 0.0, "luminosite": float(g.mean()), "contraste": float(g.std()),
                "largeur": image_pil.size[0], "hauteur": image_pil.size[1]}
    # Laplacien discret : 4*centre - haut - bas - gauche - droite
    lap = 4 * g[1:-1, 1:-1] - g[:-2, 1:-1] - g[2:, 1:-1] - g[1:-1, :-2] - g[1:-1, 2:]
    return {"nettete": float(lap.var()), "luminosite": float(g.mean()), "contraste": float(g.std()),
            "largeur": image_pil.size[0], "hauteur": image_pil.size[1]}


def calibrer(chemins, type_image="frottis", n_max=200, graine=42):

    rng = random.Random(graine)
    chemins = list(chemins)
    if len(chemins) > n_max:
        chemins = rng.sample(chemins, n_max)
    mesures = [mesurer(Image.open(c).convert("RGB"), type_image) for c in chemins]
    n = np.array([m["nettete"] for m in mesures])
    lum = np.array([m["luminosite"] for m in mesures])
    con = np.array([m["contraste"] for m in mesures])
    return {
        "nettete_min": 0.7 * float(np.percentile(n, 2)), "lum_min": 0.9 * float(np.percentile(lum, 2)),
        "lum_max": min(255.0, 1.1 * float(np.percentile(lum, 98))), "contraste_min": 0.8 * float(np.percentile(con, 2)),
        "cote_min": 0, "n_images_calibration": len(mesures), "calibre": True,
    }


def sauvegarder_referentiel(chemin, type_image, seuils):
    donnees = charger_referentiel(chemin) or {}
    donnees[type_image] = seuils
    os.makedirs(os.path.dirname(chemin), exist_ok=True)
    with open(chemin, "w") as f:
        json.dump(donnees, f, indent=1)


def charger_referentiel(chemin):
    try:
        with open(chemin) as f:
            return json.load(f)
    except Exception:
        return None


def evaluer_qualite(image_pil, type_image="frottis", referentiel=None, langue="fr"):

    seuils = (referentiel or {}).get(type_image) or SEUILS_PAR_DEFAUT[type_image]
    calibre = bool(seuils.get("calibre", False))
    m = mesurer(image_pil, type_image)
    codes = []
    if m["nettete"] < seuils["nettete_min"]:
        codes.append("flou")
    if m["luminosite"] < seuils["lum_min"]:
        codes.append("sombre")
    if m["luminosite"] > seuils["lum_max"]:
        codes.append("clair")
    if m["contraste"] < seuils["contraste_min"]:
        codes.append("contraste")
    if max(m["largeur"], m["hauteur"]) < seuils.get("cote_min", 0):
        codes.append("resolution")
    messages = [MESSAGES[langue][c] for c in codes] or [MESSAGES[langue]["ok"]]
    return {"mesures": m, "codes": codes, "messages": messages,
            "niveau": "attention" if codes else "bon", "calibre": calibre}
