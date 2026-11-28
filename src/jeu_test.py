"""
jeu_test.py  —  Fabrique un JEU D'IMAGES DE TEST local pour valider tous les parcours de l'application.

Contenu (dossier de sortie) :
  frottis_normaux/     des frottis tels quels
  frottis_degrades/    les mêmes frottis dégradés : flou, trop sombre, surexposé, peu contrasté, bruité, JPEG compressé,
                       basse résolution  -> le contrôle qualité doit les signaler
  cas_limites/         zoom très serré (peu de cellules -> « non concluant »), image blanche, image noire, bruit pur,
                       image sans rapport avec un frottis, très petite image  -> « non concluant » attendu
  cellules/            cellules isolées (et une version floue) pour l'onglet « Cellule isolée »
  fichiers_invalides/  faux PNG, fichier vide, GIF, fichier tronqué  -> doivent être REFUSÉS à l'envoi
  attendu.csv          le comportement attendu pour chaque fichier
Sans images sources, des frottis SYNTHÉTIQUES sont fabriqués (pratique pour les tests automatiques).
Tout est local : aucune connexion réseau.
"""
import csv
import io
import os
import shutil

import numpy as np
from PIL import Image, ImageDraw, ImageEnhance, ImageFilter


def frottis_synthetique(graine=0, largeur=1000, hauteur=750):
    """Faux frottis : fond rose, globules rouges, quelques « parasites » violets, légère texture."""
    rng = np.random.RandomState(graine)
    image = Image.new("RGB", (largeur, hauteur), (225, 200, 210))
    dessin = ImageDraw.Draw(image)
    for i in range(60):
        x, y = rng.randint(10, largeur - 80), rng.randint(10, hauteur - 80)
        dessin.ellipse([x, y, x + 70, y + 70], fill=(205, 110, 130), outline=(150, 60, 90), width=3)
        if i % 12 == 0:
            dessin.ellipse([x + 22, y + 22, x + 40, y + 40], fill=(90, 30, 140))
    bruit = np.asarray(image).astype(np.float32) + rng.normal(0, 6, (hauteur, largeur, 3))
    return Image.fromarray(np.clip(bruit, 0, 255).astype(np.uint8))


def _bruiter(image, sigma=0.12, graine=1):
    tableau = np.asarray(image).astype(np.float32) / 255.0
    tableau = tableau + np.random.RandomState(graine).normal(0, sigma, tableau.shape)
    return Image.fromarray((np.clip(tableau, 0, 1) * 255).astype(np.uint8))


def _jpeg(image, qualite=8):
    tampon = io.BytesIO()
    image.convert("RGB").save(tampon, format="JPEG", quality=qualite)
    tampon.seek(0)
    return Image.open(tampon).convert("RGB")


def generer_jeu_test(dossier_sortie, images_frottis=None, images_cellules=None, graine=42):
    """
    Crée le jeu de test dans `dossier_sortie`. `images_frottis` / `images_cellules` : listes de chemins d'images réelles
    (facultatif). Renvoie la liste des lignes de attendu.csv (dictionnaires).
    """
    if os.path.exists(dossier_sortie):
        shutil.rmtree(dossier_sortie)
    sous = {nom: os.path.join(dossier_sortie, nom) for nom in ("frottis_normaux", "frottis_degrades", "cas_limites", "cellules", "fichiers_invalides")}
    for chemin in sous.values():
        os.makedirs(chemin)
    lignes = []

    def noter(dossier, nom, categorie, attendu, alerte=""):
        lignes.append({"fichier": f"{dossier}/{nom}", "categorie": categorie, "comportement_attendu": attendu, "alerte_qualite_attendue": alerte})

    # ---- frottis normaux
    sources = [Image.open(c).convert("RGB") for c in (images_frottis or [])[:4]] or [frottis_synthetique(i) for i in range(3)]
    for i, im in enumerate(sources, 1):
        nom = f"frottis_{i}.png"
        im.save(os.path.join(sous["frottis_normaux"], nom))
        noter("frottis_normaux", nom, "normal", "Accepté, qualité correcte (sauf si l'image d'origine est déjà mauvaise)")

    # ---- frottis dégradés (à partir du premier)
    base = sources[0]
    petite = base.resize((max(32, base.size[0] // 4), max(32, base.size[1] // 4)))
    degradations = [
        ("flou.png", base.filter(ImageFilter.GaussianBlur(8)), "Alerte qualité : flou", "flou"),
        ("trop_sombre.png", ImageEnhance.Brightness(base).enhance(0.3), "Alerte qualité : image trop sombre", "sombre"),
        ("surexposee.png", ImageEnhance.Brightness(base).enhance(1.7), "Alerte qualité : image trop claire", "clair"),
        ("peu_contraste.png", ImageEnhance.Contrast(base).enhance(0.15), "Alerte qualité : contraste faible", "contraste"),
        ("bruitee.png", _bruiter(base), "Accepté ; résultats à interpréter avec prudence (bruit)", ""),
        ("jpeg_qualite_8.png", _jpeg(base), "Accepté ; artefacts de compression (alerte qualité possible)", ""),
        ("basse_resolution.png", petite, "Alerte qualité : résolution faible", "resolution"),
    ]
    for nom, im, attendu, alerte in degradations:
        im.save(os.path.join(sous["frottis_degrades"], nom))
        noter("frottis_degrades", nom, "dégradé", attendu, alerte)

    # ---- cas limites
    largeur, hauteur = base.size
    zoom = base.crop((0, 0, max(64, largeur // 5), max(64, hauteur // 5))).resize((largeur, hauteur))
    rng = np.random.RandomState(graine)
    degrade = np.tile(np.linspace(0, 255, 800, dtype=np.uint8), (600, 1))
    image_texte = Image.fromarray(np.stack([degrade] * 3, axis=-1))
    ImageDraw.Draw(image_texte).text((40, 40), "Ceci n'est pas un frottis sanguin", fill=(255, 255, 0))
    cas = [
        ("zoom_tres_serre.png", zoom, "Accepté ; très peu de cellules -> dépistage NON CONCLUANT (ou positif s'il y a des parasites)", ""),
        ("image_blanche.png", Image.new("RGB", (800, 600), (255, 255, 255)), "Accepté ; aucune cellule -> NON CONCLUANT", ""),
        ("image_noire.png", Image.new("RGB", (800, 600), (0, 0, 0)), "Accepté ; alerte qualité (sombre) ; NON CONCLUANT", "sombre"),
        ("bruit_pur.png", Image.fromarray(rng.randint(0, 256, (600, 800, 3), dtype=np.uint8)), "Accepté ; résultat non interprétable ; ne doit pas être positif avec confiance", ""),
        ("sans_rapport.png", image_texte, "Accepté ; aucune cellule -> NON CONCLUANT", ""),
        ("tres_petite_40px.png", Image.new("RGB", (40, 40), (200, 120, 140)), "Accepté (>= 32 px) ; alerte résolution", "resolution"),
    ]
    for nom, im, attendu, alerte in cas:
        im.save(os.path.join(sous["cas_limites"], nom))
        noter("cas_limites", nom, "cas limite", attendu, alerte)

    # ---- cellules isolées
    cellules = [Image.open(c).convert("RGB") for c in (images_cellules or [])[:6]]
    if not cellules:
        cellules = []
        for i in range(4):
            im = Image.new("RGB", (130, 130), (20, 20, 20))
            d = ImageDraw.Draw(im)
            d.ellipse([10, 10, 120, 120], fill=(230, 150, 170))
            if i % 2:
                d.ellipse([50, 50, 75, 75], fill=(90, 30, 140))
            cellules.append(im)
    for i, im in enumerate(cellules, 1):
        nom = f"cellule_{i}.png"
        im.save(os.path.join(sous["cellules"], nom))
        noter("cellules", nom, "cellule", "Accepté ; probabilité et Grad-CAM affichés")
    cellules[0].filter(ImageFilter.GaussianBlur(3)).save(os.path.join(sous["cellules"], "cellule_floue.png"))
    noter("cellules", "cellule_floue.png", "cellule dégradée", "Accepté ; alerte de netteté possible selon la calibration")

    # ---- fichiers invalides (doivent être refusés)
    valide = io.BytesIO()
    base.save(valide, format="PNG")
    gif = io.BytesIO()
    Image.new("RGB", (100, 100), (255, 0, 0)).save(gif, format="GIF")
    invalides = [
        ("faux_png.png", b"MZ\x90\x00 ceci n'est pas une image du tout", "REFUSÉ : n'est pas une image valide"),
        ("vide.png", b"", "REFUSÉ : fichier vide"),
        ("image.gif", gif.getvalue(), "REFUSÉ : format GIF non pris en charge"),
        ("tronque.png", valide.getvalue()[:300], "REFUSÉ : n'est pas une image valide (fichier tronqué)"),
    ]
    for nom, contenu, attendu in invalides:
        with open(os.path.join(sous["fichiers_invalides"], nom), "wb") as f:
            f.write(contenu)
        noter("fichiers_invalides", nom, "invalide", attendu)

    with open(os.path.join(dossier_sortie, "attendu.csv"), "w", newline="", encoding="utf-8") as f:
        ecrivain = csv.DictWriter(f, fieldnames=["fichier", "categorie", "comportement_attendu", "alerte_qualite_attendue"])
        ecrivain.writeheader()
        ecrivain.writerows(lignes)
    return lignes


def verifier_jeu_test(dossier_sortie, referentiel=None):
    """
    Passe chaque fichier du jeu de test dans la validation et le contrôle qualité, et compare à ce qui est attendu.
    Renvoie la liste des lignes {fichier, accepte, alertes, attendu_ok, detail}. N'utilise aucun modèle.
    """
    from src import qualite as Q
    from application import validation
    resultats = []
    with open(os.path.join(dossier_sortie, "attendu.csv"), encoding="utf-8") as f:
        for ligne in csv.DictReader(f):
            chemin = os.path.join(dossier_sortie, ligne["fichier"])
            with open(chemin, "rb") as fh:
                contenu = fh.read()
            type_image = "cellule" if ligne["fichier"].startswith("cellules/") else "frottis"
            try:
                image = validation.ouvrir_image(contenu, os.path.basename(chemin))
                accepte, codes, detail = True, Q.evaluer_qualite(image, type_image, referentiel)["codes"], ""
            except validation.ErreurValidation as erreur:
                accepte, codes, detail = False, [], str(erreur)
            doit_etre_refuse = ligne["categorie"] == "invalide"
            ok = (not accepte) if doit_etre_refuse else accepte
            attendue = ligne["alerte_qualite_attendue"]
            if ok and attendue and ligne["categorie"] in ("dégradé", "cas limite"):
                ok = attendue in codes
            resultats.append({"fichier": ligne["fichier"], "accepte": accepte, "alertes": codes, "attendu_ok": ok, "detail": detail})
    return resultats
