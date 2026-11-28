import io

import pytest
from PIL import Image

from application import validation
from application.validation import ErreurValidation, nom_sur, ouvrir_image, valider_nombre
from conftest import fabriquer_png


def test_image_valide_png_et_jpeg():
    for fmt in ("PNG", "JPEG"):
        image = ouvrir_image(fabriquer_png(format_image=fmt), "f." + fmt.lower())
        assert image.mode == "RGB" and image.size == (240, 200)


@pytest.mark.parametrize("contenu,motif", [(b"", "vide"), (b"MZ\x90\x00 pas une image", "pas une image valide"),
                                           (fabriquer_png()[:200], "pas une image valide")])
def test_fichiers_refuses(contenu, motif):
    with pytest.raises(ErreurValidation, match=motif):
        ouvrir_image(contenu, "x.png")


def test_format_non_autorise():
    tampon = io.BytesIO()
    Image.new("RGB", (100, 100)).save(tampon, format="GIF")
    with pytest.raises(ErreurValidation, match="GIF"):
        ouvrir_image(tampon.getvalue(), "x.gif")


def test_trop_volumineux(monkeypatch):
    monkeypatch.setenv("MAX_UPLOAD_MB", "1")
    with pytest.raises(ErreurValidation, match="trop volumineux"):
        ouvrir_image(b"0" * (1024 * 1024 + 1), "gros.png")


def test_bombe_de_decompression_refusee_sans_decoder():
    tampon = io.BytesIO()
    Image.new("L", (9000, 9000)).save(tampon, format="PNG")       # ~81 millions de pixels, mais quelques Ko
    assert len(tampon.getvalue()) < 1024 * 1024
    with pytest.raises(ErreurValidation, match="trop grande"):
        ouvrir_image(tampon.getvalue(), "bombe.png")


def test_trop_petite():
    with pytest.raises(ErreurValidation, match="trop petite"):
        ouvrir_image(fabriquer_png(10, 10), "mini.png")


def test_nombre_d_images(monkeypatch):
    monkeypatch.setenv("MAX_IMAGES", "3")
    valider_nombre(3)
    with pytest.raises(ErreurValidation, match="Aucune"):
        valider_nombre(0)
    with pytest.raises(ErreurValidation, match="Trop d'images"):
        valider_nombre(4)


def test_nom_de_fichier_assaini():
    assert nom_sur("../../etc/passwd") == "passwd"
    assert nom_sur("C:\\Windows\\evil.png") == "evil.png"
    assert nom_sur("a\x00b\x07.png") == "ab.png"
    assert len(nom_sur("x" * 500)) == 80 and nom_sur("") == "image" and nom_sur(None) == "image"
    assert validation.nom_sur("frottis 1.png") == "frottis 1.png"
