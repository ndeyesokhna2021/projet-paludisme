
import os
import json
import glob
import shutil
import random

import numpy as np
from PIL import Image, ImageDraw, ImageFont

NOMS_CLASSES_DETECTION = ["parasitee", "saine"]

CORRESPONDANCE_CLASSES = {
    "ring": 0, "trophozoite": 0, "schizont": 0, "gametocyte": 0,    # -> parasitée
    "red blood cell": 1,                                            # -> saine
}


def trouver_racine(dossier):
    trouves = glob.glob(os.path.join(dossier, "**", "training.json"), recursive=True)
    if not trouves:
        raise FileNotFoundError(f"training.json introuvable dans {dossier}")
    return os.path.dirname(min(trouves, key=len))


def lire_annotations(racine, nom_fichier):
    """Lit training.json ou test.json : liste d'images, chacune avec ses objets (boîtes + catégorie)."""
    with open(os.path.join(racine, nom_fichier)) as f:
        return json.load(f)


def compter_categories(items):
    compte = {}
    for item in items:
        for obj in item["objects"]:
            compte[obj["category"]] = compte.get(obj["category"], 0) + 1
    return compte


def boite_en_yolo(obj, largeur, hauteur):

    bb = obj["bounding_box"]
    x0, x1 = bb["minimum"]["c"], bb["maximum"]["c"]
    y0, y1 = bb["minimum"]["r"], bb["maximum"]["r"]
    x0, x1 = max(0, min(x0, x1)), min(largeur, max(x0, x1))
    y0, y1 = max(0, min(y0, y1)), min(hauteur, max(y0, y1))
    return ((x0 + x1) / 2 / largeur, (y0 + y1) / 2 / hauteur, (x1 - x0) / largeur, (y1 - y0) / hauteur)


def convertir_en_yolo(dossier_bbbc, dossier_sortie, part_val=0.15, graine=42):

    racine = trouver_racine(dossier_bbbc)
    train_items = lire_annotations(racine, "training.json")
    test_items = lire_annotations(racine, "test.json")

    rng = random.Random(graine)
    indices = list(range(len(train_items)))
    rng.shuffle(indices)
    n_val = int(part_val * len(indices))
    indices_val = set(indices[:n_val])

    affectations = [("val" if i in indices_val else "train", it) for i, it in enumerate(train_items)]
    affectations += [("test", it) for it in test_items]

    for split in ["train", "val", "test"]:
        os.makedirs(os.path.join(dossier_sortie, "images", split), exist_ok=True)
        os.makedirs(os.path.join(dossier_sortie, "labels", split), exist_ok=True)

    stats = {s: {"images": 0, "parasitee": 0, "saine": 0, "ignores": 0, "images_manquantes": 0}
             for s in ["train", "val", "test"]}

    for split, item in affectations:
        nom_image = os.path.basename(item["image"]["pathname"])
        source = os.path.join(racine, "images", nom_image)
        if not os.path.exists(source):
            stats[split]["images_manquantes"] += 1
            continue
        hauteur = item["image"]["shape"]["r"]
        largeur = item["image"]["shape"]["c"]

        lignes = []
        for obj in item["objects"]:
            classe = CORRESPONDANCE_CLASSES.get(obj["category"])
            if classe is None:
                stats[split]["ignores"] += 1
                continue
            xc, yc, w, h = boite_en_yolo(obj, largeur, hauteur)
            if w <= 0 or h <= 0:
                continue
            lignes.append(f"{classe} {xc:.6f} {yc:.6f} {w:.6f} {h:.6f}")
            stats[split][NOMS_CLASSES_DETECTION[classe]] += 1

        base = os.path.splitext(nom_image)[0]
        shutil.copy2(source, os.path.join(dossier_sortie, "images", split, nom_image))
        with open(os.path.join(dossier_sortie, "labels", split, base + ".txt"), "w") as f:
            f.write("\n".join(lignes))
        stats[split]["images"] += 1

    chemin_yaml = os.path.join(dossier_sortie, "data.yaml")
    with open(chemin_yaml, "w") as f:
        f.write(f"path: {os.path.abspath(dossier_sortie)}\n")
        f.write("train: images/train\nval: images/val\ntest: images/test\n")
        f.write("names:\n")
        for i, nom in enumerate(NOMS_CLASSES_DETECTION):
            f.write(f"  {i}: {nom}\n")
    return chemin_yaml, stats


def verifier_conversion(dossier_sortie, n=3):
    fichiers = sorted(glob.glob(os.path.join(dossier_sortie, "images", "train", "*")))[:n]
    for chemin in fichiers:
        base = os.path.splitext(os.path.basename(chemin))[0]
        with open(os.path.join(dossier_sortie, "labels", "train", base + ".txt")) as f:
            valeurs = [list(map(float, l.split())) for l in f.read().splitlines() if l.strip()]
        for v in valeurs:
            assert all(0 <= x <= 1 for x in v[1:]), f"Boîte hors image dans {base}"
        print(f"{base[:12]}... {Image.open(chemin).size} -> {len(valeurs)} boîtes, toutes dans l'image")
    return True


def dessiner_boites_verite(image_pil, objets):
    image = image_pil.convert("RGB").copy()
    dessin = ImageDraw.Draw(image)
    for obj in objets:
        classe = CORRESPONDANCE_CLASSES.get(obj["category"])
        couleur = {0: (255, 0, 0), 1: (0, 200, 0)}.get(classe, (150, 150, 150))
        bb = obj["bounding_box"]
        dessin.rectangle([bb["minimum"]["c"], bb["minimum"]["r"], bb["maximum"]["c"], bb["maximum"]["r"]],
                         outline=couleur, width=3)
    return image



def calculer_parasitemie(n_parasitees, n_saines):
    """Parasitémie (%) = cellules parasitées / (parasitées + saines) x 100."""
    total = n_parasitees + n_saines
    return 100.0 * n_parasitees / total if total > 0 else 0.0


COULEURS_DETECTION = {0: (220, 38, 38), 1: (22, 163, 74)}


def _police(taille):
    """Police par défaut de Pillow (aucun téléchargement : l'application doit fonctionner hors ligne)."""
    try:
        return ImageFont.load_default(size=taille)
    except TypeError:
        return ImageFont.load_default()


def dessiner_detections(image_pil, boites, classes, confiances):

    image = image_pil.convert("RGB").copy()
    dessin = ImageDraw.Draw(image)
    cote = max(image.size)
    epaisseur = max(2, round(cote / 500))
    police = _police(max(12, round(cote / 70)))
    for (x0, y0, x1, y1), classe, conf in zip(boites, classes, confiances):
        couleur = COULEURS_DETECTION.get(int(classe), (90, 90, 90))
        dessin.rectangle([x0, y0, x1, y1], outline=couleur, width=epaisseur)
        if int(classe) == 0:
            texte = f"{conf:.0%}"
            largeur_texte = dessin.textlength(texte, font=police)
            haut = max(0, y0 - police.size - 4) if hasattr(police, "size") else max(0, y0 - 16)
            dessin.rectangle([x0, haut, x0 + largeur_texte + 6, haut + (getattr(police, "size", 12) + 4)], fill=couleur)
            dessin.text((x0 + 3, haut + 1), texte, fill=(255, 255, 255), font=police)
    return np.asarray(image)


def predire_frottis(modele_yolo, image, conf=0.25, imgsz=800, iou=0.5):

    resultat = modele_yolo.predict(source=image, conf=conf, iou=iou, imgsz=imgsz, verbose=False)[0]
    b = resultat.boxes
    if len(b):
        classes = b.cls.cpu().numpy().astype(int)
        confiances = b.conf.cpu().numpy()
        boites = b.xyxy.cpu().numpy()
    else:
        classes, confiances, boites = np.array([], dtype=int), np.array([]), np.zeros((0, 4))
    image_pil = image if isinstance(image, Image.Image) else Image.open(image)
    n_para = int((classes == 0).sum())
    n_saines = int((classes == 1).sum())
    return {
        "image_annotee": dessiner_detections(image_pil, boites, classes, confiances),
        "n_parasitees": n_para,
        "n_saines": n_saines,
        "parasitemie": calculer_parasitemie(n_para, n_saines),
        "confiances_parasitees": [float(c) for c, k in zip(confiances, classes) if k == 0],
    }


def compter_verite(chemin_label):
    """Compte les cellules parasitées / saines dans un fichier d'annotations YOLO."""
    n_para = n_saines = 0
    if os.path.exists(chemin_label):
        with open(chemin_label) as f:
            for ligne in f:
                if ligne.strip():
                    if int(ligne.split()[0]) == 0:
                        n_para += 1
                    else:
                        n_saines += 1
    return n_para, n_saines


def evaluer_parasitemie(modele_yolo, dossier_sortie, split="test", conf=0.25, imgsz=800):

    chemins = sorted(glob.glob(os.path.join(dossier_sortie, "images", split, "*")))
    lignes = []
    for chemin in chemins:
        base = os.path.splitext(os.path.basename(chemin))[0]
        vp, vs = compter_verite(os.path.join(dossier_sortie, "labels", split, base + ".txt"))
        pred = predire_frottis(modele_yolo, chemin, conf=conf, imgsz=imgsz)
        lignes.append({
            "image": os.path.basename(chemin),
            "vrai_parasitees": vp, "vrai_saines": vs,
            "pred_parasitees": pred["n_parasitees"], "pred_saines": pred["n_saines"],
            "parasitemie_vraie": calculer_parasitemie(vp, vs),
            "parasitemie_predite": pred["parasitemie"],
        })

    vrai = np.array([l["parasitemie_vraie"] for l in lignes])
    predit = np.array([l["parasitemie_predite"] for l in lignes])
    corr = float(np.corrcoef(vrai, predit)[0, 1]) if len(lignes) > 1 and vrai.std() > 0 and predit.std() > 0 else float("nan")

    # Niveau image : "au moins une cellule parasitée" vrai vs prédit
    y = np.array([l["vrai_parasitees"] > 0 for l in lignes])
    p = np.array([l["pred_parasitees"] > 0 for l in lignes])
    tp, fn = int((y & p).sum()), int((y & ~p).sum())
    tn, fp = int((~y & ~p).sum()), int((~y & p).sum())
    resume = {
        "images_evaluees": len(lignes),
        "erreur_absolue_moyenne_parasitemie": float(np.abs(vrai - predit).mean()) if lignes else float("nan"),
        "correlation": corr,
        "image_rappel": tp / (tp + fn) if (tp + fn) else float("nan"),
        "image_specificite": tn / (tn + fp) if (tn + fp) else float("nan"),
        "tp": tp, "fn": fn, "tn": tn, "fp": fp,
    }
    return lignes, resume



def evaluer_regles_image(modele_yolo, dossier_sortie, split="val", imgsz=800, conf_min=0.05,
                         confs=(0.10, 0.25, 0.40, 0.55), ks=(1, 2, 3, 5)):

    donnees = []
    for chemin in sorted(glob.glob(os.path.join(dossier_sortie, "images", split, "*"))):
        base = os.path.splitext(os.path.basename(chemin))[0]
        vp, _ = compter_verite(os.path.join(dossier_sortie, "labels", split, base + ".txt"))
        b = modele_yolo.predict(source=chemin, conf=conf_min, imgsz=imgsz, verbose=False)[0].boxes
        if len(b):
            classes, scores = b.cls.cpu().numpy().astype(int), b.conf.cpu().numpy()
            para = [float(c) for c, k in zip(scores, classes) if k == 0]
        else:
            para = []
        donnees.append((vp > 0, para))

    lignes = []
    for c in confs:
        for k in ks:
            tp = fn = tn = fp = 0
            for positif, para in donnees:
                predit = sum(1 for x in para if x >= c) >= k
                tp += positif and predit
                fn += positif and not predit
                tn += (not positif) and (not predit)
                fp += (not positif) and predit
            lignes.append({
                "confiance": c, "min_parasitees": k, "vp": int(tp), "fn": int(fn), "vn": int(tn), "fp": int(fp),
                "rappel": tp / (tp + fn) if (tp + fn) else float("nan"),
                "specificite": tn / (tn + fp) if (tn + fp) else float("nan"),
            })
    return lignes, len(donnees)


def choisir_regle(lignes, rappel_min=0.95):

    def sp(l):
        return -1.0 if l["specificite"] != l["specificite"] else l["specificite"]      # NaN -> -1
    candidates = [l for l in lignes if l["rappel"] == l["rappel"] and l["rappel"] >= rappel_min]
    if candidates:
        return max(candidates, key=lambda l: (sp(l), l["min_parasitees"], l["confiance"]))
    return max(lignes, key=lambda l: (l["rappel"] if l["rappel"] == l["rappel"] else -1, sp(l)))
