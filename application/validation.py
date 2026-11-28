"""
validation.py  —  Contrôle des fichiers images envoyés à l'application AVANT toute analyse (100 % local, aucun réseau).

Protège contre : fichiers vides ou énormes, faux formats (un fichier quelconque renommé en .png), images « bombes de
décompression » (petit fichier qui s'étend en milliards de pixels), trop grand nombre d'images, noms de fichiers piégés.
Les limites se règlent par variables d'environnement facultatives : MAX_IMAGES, MAX_UPLOAD_MB, MAX_PIXELS_MILLIONS.
"""
import io
import os

from PIL import Image

FORMATS_AUTORISES = {"PNG", "JPEG"}
COTE_MIN = 32


def _entier(nom, defaut):
    try:
        return int(os.environ.get(nom, defaut))
    except (TypeError, ValueError):
        return defaut


def max_images():
    return _entier("MAX_IMAGES", 20)


def max_octets():
    return _entier("MAX_UPLOAD_MB", 25) * 1024 * 1024


def max_pixels():
    return _entier("MAX_PIXELS_MILLIONS", 40) * 1_000_000


class ErreurValidation(ValueError):
    """Fichier ou requête refusé(e) : le message est affichable à l'utilisateur."""


def nom_sur(nom):
    """Nom de fichier sans chemin ni caractères de contrôle, limité à 80 caractères."""
    nom = os.path.basename(str(nom or "image").replace("\\", "/"))
    nom = "".join(c for c in nom if c.isprintable())
    return (nom or "image")[:80]


def ouvrir_image(contenu, nom="image"):
    """Valide des octets d'image et renvoie une image PIL RGB. Lève ErreurValidation si le fichier est refusé."""
    nom = nom_sur(nom)
    if not contenu:
        raise ErreurValidation(f"« {nom} » est vide.")
    if len(contenu) > max_octets():
        raise ErreurValidation(f"« {nom} » est trop volumineux (maximum {max_octets() // (1024 * 1024)} Mo).")
    try:
        verification = Image.open(io.BytesIO(contenu))
        format_image = verification.format
        verification.verify()                                    # détecte les fichiers corrompus
    except Exception:
        raise ErreurValidation(f"« {nom} » n'est pas une image valide (PNG ou JPEG attendus).")
    if format_image not in FORMATS_AUTORISES:
        raise ErreurValidation(f"« {nom} » : format {format_image} non pris en charge (PNG ou JPEG attendus).")
    image = Image.open(io.BytesIO(contenu))
    largeur, hauteur = image.size                                # lecture de l'en-tête seulement, sans décoder
    if largeur * hauteur > max_pixels():
        raise ErreurValidation(f"« {nom} » est trop grande ({largeur} x {hauteur} pixels).")
    if min(largeur, hauteur) < COTE_MIN:
        raise ErreurValidation(f"« {nom} » est trop petite (minimum {COTE_MIN} pixels de côté).")
    try:
        return image.convert("RGB")
    except Exception:
        raise ErreurValidation(f"« {nom} » n'a pas pu être lue.")


def valider_nombre(n):
    """Vérifie le nombre d'images d'une analyse."""
    if n == 0:
        raise ErreurValidation("Aucune image fournie.")
    if n > max_images():
        raise ErreurValidation(f"Trop d'images ({n}) : maximum {max_images()} par analyse.")
