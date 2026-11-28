"""Le jeu d'images de test local doit produire exactement les comportements annoncés dans attendu.csv."""
import os

from src import jeu_test as J


def test_generation_et_verification(tmp_path):
    dossier = str(tmp_path / "jeu")
    lignes = J.generer_jeu_test(dossier)
    assert len(lignes) == 25 and os.path.exists(os.path.join(dossier, "attendu.csv"))
    assert {"frottis_normaux", "frottis_degrades", "cas_limites", "cellules", "fichiers_invalides"} <= set(os.listdir(dossier))
    resultats = J.verifier_jeu_test(dossier)
    assert all(r["attendu_ok"] for r in resultats), [r for r in resultats if not r["attendu_ok"]]
    refuses = [r["fichier"] for r in resultats if not r["accepte"]]
    assert sorted(os.path.basename(f) for f in refuses) == ["faux_png.png", "image.gif", "tronque.png", "vide.png"]


def test_avec_des_images_sources_reelles(tmp_path):
    from src.jeu_test import frottis_synthetique
    sources = []
    for i in range(2):
        p = tmp_path / f"src{i}.png"
        frottis_synthetique(i + 5, 900, 700).save(p)
        sources.append(str(p))
    lignes = J.generer_jeu_test(str(tmp_path / "jeu"), images_frottis=sources)
    assert sum(1 for l in lignes if l["categorie"] == "normal") == 2
    assert all(r["attendu_ok"] for r in J.verifier_jeu_test(str(tmp_path / "jeu")))


def test_regeneration_remplace_l_ancien_jeu(tmp_path):
    dossier = str(tmp_path / "jeu")
    J.generer_jeu_test(dossier)
    open(os.path.join(dossier, "intrus.txt"), "w").write("x")
    J.generer_jeu_test(dossier)
    assert not os.path.exists(os.path.join(dossier, "intrus.txt"))
