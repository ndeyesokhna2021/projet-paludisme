"""Logique métier : intervalle de Wilson, cumul pondéré, fiches de suivi, comparaison, règle de décision patient."""
import json

import numpy as np
import pytest

from application import logique as L
from application import rapport_pdf as R
from application.textes import TEXTES, t


def img(nom, p, s, codes=()):
    return {"nom": nom, "taille": (1600, 1200), "n_parasitees": p, "n_saines": s,
            "parasitemie": 100 * p / (p + s) if p + s else 0.0, "image_annotee": np.zeros((60, 80, 3), np.uint8),
            "qualite": {"codes": list(codes), "messages": [], "niveau": "attention" if codes else "bon", "calibre": True, "mesures": {}}}


REGLE = {"confiance": 0.25, "min_parasitees": 2, "min_cellules": 300, "calibree": True, "rappel_val": 0.96, "specificite_val": 0.88}


def test_textes_francais_et_anglais_ont_les_memes_cles():
    assert set(TEXTES["fr"]) == set(TEXTES["en"])


def test_wilson_valeurs_de_reference():
    bas, haut = L.intervalle_wilson(5, 100)
    assert (round(bas, 4), round(haut, 4)) == (0.0215, 0.1118)          # valeur classique pour 5/100
    assert L.intervalle_wilson(0, 0) == (0.0, 0.0)
    bas, haut = L.intervalle_wilson(0, 50)
    assert bas == 0.0 and 0.05 < haut < 0.09
    assert L.intervalle_wilson(50, 50)[1] == 1.0
    assert all(0 <= x <= 1 for x in L.intervalle_wilson(1, 3))


def test_cumul_pondere_et_non_moyenne_des_pourcentages():
    ag = L.agreger([img("a", 1, 0), img("b", 0, 99)])                      # 100 % sur 1 cellule, 0 % sur 99 cellules
    assert ag["parasitemie"] == pytest.approx(1.0) and np.mean([100.0, 0.0]) == 50.0
    ag = L.agreger([img("a", 1, 99), img("b", 9, 41, ["flou"]), img("c", 0, 0)])
    assert (ag["total"], ag["n_parasitees"], ag["n_images_attention"]) == (150, 10, 1)
    assert ag["ic_bas"] < ag["parasitemie"] < ag["ic_haut"] and ag["parasitemie_max"] == 18.0


def test_la_regle_des_trois_et_l_incertitude_diminuent_avec_les_cellules():
    petit, grand = L.agreger([img("a", 0, 60)]), L.agreger([img("a", 0, 600)])
    assert petit["ic_haut"] > 4 * grand["ic_haut"] / 2
    assert L.decider(L.agreger([img("a", 0, 300)]), REGLE, 0.25)["borne_haute"] == pytest.approx(1.0)


CAS = [("positif franc", [img("a", 5, 295)], "positif", None),
       ("positif au seuil", [img("a", 2, 298)], "positif", None),
       ("positif, qualité douteuse", [img("a", 4, 96, ["flou"]), img("b", 0, 100)], "positif", None),
       ("négatif fiable", [img("a", 0, 200), img("b", 0, 150)], "negatif", None),
       ("négatif trop court", [img("a", 0, 120)], "non_concluant", "peu"),
       ("cas douteux", [img("a", 1, 399)], "non_concluant", "det"),
       ("aucune cellule", [img("a", 0, 0)], "non_concluant", "aucune"),
       ("toutes images mauvaises", [img("a", 0, 400, ["flou"]), img("b", 0, 100, ["sombre"])], "non_concluant", "qualite"),
       ("négatif, 1 image sur 2 mauvaise", [img("a", 0, 400, ["flou"]), img("b", 0, 100)], "negatif", None)]


@pytest.mark.parametrize("nom,analyses,statut,raison", CAS, ids=[c[0] for c in CAS])
def test_regle_de_decision(nom, analyses, statut, raison):
    ag = L.agreger(analyses)
    d = L.decider(ag, REGLE, 0.25)
    assert (d["statut"], d["raison"]) == (statut, raison)
    for langue in ("fr", "en"):
        titre, detail, s = R.libelle_decision(d, ag, langue)
        assert titre == t(langue, "statut_" + statut) and detail and s == statut


def test_alerte_hors_calibration():
    ag = L.agreger([img("a", 5, 295)])
    assert L.decider(ag, REGLE, 0.40)["hors_calibration"] and not L.decider(ag, REGLE, 0.25)["hors_calibration"]
    assert not L.decider(ag, {**REGLE, "calibree": False}, 0.40)["hors_calibration"]
    assert "0.40" in R.libelle_decision(L.decider(ag, REGLE, 0.40), ag, "fr")[1]


def test_chargement_de_la_regle(tmp_path, monkeypatch):
    monkeypatch.setattr(L, "CHEMIN_REGLE", str(tmp_path / "regle.json"))
    assert L.charger_regle()["calibree"] is False and L.charger_regle()["min_parasitees"] == 2
    (tmp_path / "regle.json").write_text(json.dumps({"confiance": 0.4, "min_parasitees": 3, "min_cellules": 250}))
    r = L.charger_regle()
    assert r["calibree"] is True and (r["confiance"], r["min_parasitees"], r["min_cellules"]) == (0.4, 3, 250)
    (tmp_path / "regle.json").write_text("pas du json")
    assert L.charger_regle()["calibree"] is False


def fiche(date, p, n, pid="P-1", emp="abc", seuil=0.25, verif=0):
    k = round(p * n / 100)
    lo, hi = L.intervalle_wilson(k, n)
    return {"type": L.TYPE_FICHE, "version": 1, "date_analyse": "2026-11-22T10:00:00", "patient": {"id": pid, "date_prelevement": date},
            "n_images": 3, "n_cellules": n, "n_parasitees": k, "n_saines": n - k, "parasitemie": p, "ic95": [100 * lo, 100 * hi],
            "seuil_confiance": seuil, "empreinte_modele": emp, "images_a_verifier": verif}


def test_fiche_de_suivi_minimale_et_aller_retour():
    ag = L.agreger([img("a", 3, 97), img("b", 1, 99)])
    patient = {"nom": "P-0042", "age": "34 ans", "sexe": "F", "date_prelevement": "10/11/2026", "medecin": "Dr X", "notes": "SECRET"}
    f = L.creer_fiche_suivi(ag, patient, 0.25, "abc", L.decider(ag, REGLE, 0.25))
    texte = json.dumps(f)
    assert "SECRET" not in texte and "Dr X" not in texte and "image_annotee" not in f and len(texte) < 1500
    assert f["statut"] in ("positif", "negatif", "non_concluant")
    octets = L.fiche_vers_json(f)
    assert L.lire_fiche(octets)["parasitemie"] == f["parasitemie"] and L.lire_fiche(octets.decode())["type"] == L.TYPE_FICHE


@pytest.mark.parametrize("contenu,motif", [(b"pas du json", "illisible"), (b'{"type": "autre"}', "pas une fiche"),
                                           (json.dumps({**fiche("01/01/2026", 1, 100), "version": 9}), "version"),
                                           (json.dumps({k: v for k, v in fiche("01/01/2026", 1, 100).items() if k != "ic95"}), "manquant"),
                                           (b"{" + b" " * 300_000 + b"}", "volumineux")])
def test_fiches_invalides_rejetees(contenu, motif):
    with pytest.raises(ValueError, match=motif):
        L.lire_fiche(contenu)


def test_comparaison_tri_tendances_et_hasard():
    c = L.comparer_fiches([fiche("20/11/2026", 8.0, 600), fiche("10/11/2026", 1.0, 600), fiche("25/11/2026", 0.9, 300)])
    assert [l["parasitemie"] for l in c["lignes"]] == [1.0, 8.0, 0.9]
    assert [tr["tendance"] for tr in c["transitions"]] == ["hausse", "baisse"] and c["alertes"] == []
    petit = L.comparer_fiches([fiche("20/11/2026", 8.0, 600), fiche("25/11/2026", 0.9, 80)])
    assert petit["transitions"][0]["tendance"] == "stable", "80 cellules : l'intervalle est trop large pour conclure à une baisse nette"


def test_alertes_de_comparaison():
    c = L.comparer_fiches([fiche("01/11/2026", 2.0, 50), fiche("05/11/2026", 3.0, 50, pid="AUTRE", emp="zzz", seuil=0.4, verif=1),
                           fiche("pas une date", 1, 50)])
    assert set(c["alertes"]) == {"patients_differents", "modeles_differents", "seuils_differents", "qualite", "dates_analyse"}
    for langue in ("fr", "en"):
        variations, alertes = R.phrases_suivi(c, langue)
        assert len(alertes) == 5 and variations
        assert R.phrases_suivi(L.comparer_fiches([fiche("01/11/2026", 1, 50)]), langue)[0] == [t(langue, "s_une_seule")]


def test_zip_des_images_annotees():
    import io, zipfile
    z = L.zip_images_annotees([img("a.png", 1, 9), img("b.png", 0, 10)])
    assert len(zipfile.ZipFile(io.BytesIO(z)).namelist()) == 2
