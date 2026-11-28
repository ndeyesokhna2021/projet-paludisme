"""Chaîne PyTorch : découpage par patient, entraînement, sauvegarde, métriques, Grad-CAM (données fictives, CPU)."""
import json
import os

import numpy as np
import pytest
import torch
from PIL import Image, ImageDraw

from src import donnees, entrainement, evaluation, gradcam, modeles

torch.set_num_threads(2)


@pytest.fixture(scope="module")
def nih_factice(tmp_path_factory):
    """30 patients x (4 cellules parasitées + 4 saines). Parasite = tache violette à une position connue."""
    racine = tmp_path_factory.mktemp("nih")
    positions = {}
    rng = np.random.RandomState(0)
    for d in ("Parasitized", "Uninfected"):
        os.makedirs(racine / "cell_images" / d)
    for p in range(1, 31):
        for k in range(4):
            for label, dossier in ((1, "Parasitized"), (0, "Uninfected")):
                im = Image.new("RGB", (128, 128), (20, 20, 20))
                dr = ImageDraw.Draw(im)
                dr.ellipse([8, 8, 120, 120], fill=(230, 150, 170))
                nom = f"C{p}P{p}ThinF_IMG_{k}.png" if label else f"C{p}_thinF_IMG_{k}.png"
                if label:
                    x, y = rng.randint(25, 85), rng.randint(25, 85)
                    dr.ellipse([x, y, x + 18, y + 18], fill=(90, 30, 140))
                    positions[nom] = (x, y)
                im.save(racine / "cell_images" / dossier / nom)
    return str(racine), positions


def test_listage_et_decoupage_par_patient(nih_factice):
    elements = donnees.lister_images(nih_factice[0])
    assert len(elements) == 240 and sum(l for _, l in elements) == 120
    splits = donnees.decouper(elements)
    assert donnees.verifier_decoupage(splits, par_patient=True)
    tailles = {k: len(v) for k, v in splits.items()}
    assert sum(tailles.values()) == 240 and abs(tailles["train"] / 240 - 0.70) < 0.1
    assert [c for c, _ in donnees.decouper(elements)["test"]] == [c for c, _ in splits["test"]], "déterministe"
    avec_fuite = donnees.decouper(elements, par_patient=False)
    patients = lambda sp: {donnees.identifiant_patient(c) for c, _ in sp}
    assert patients(avec_fuite["train"]) & patients(avec_fuite["test"]), "sans découpage par patient, des patients sont partagés"
    assert not (patients(splits["train"]) & patients(splits["test"]))


def test_identifiant_patient():
    assert donnees.identifiant_patient("/a/C100P61ThinF_IMG_1.png") == "C100"
    assert donnees.identifiant_patient("/a/C1_thinF_IMG_1.png") == "C1"
    assert donnees.identifiant_patient("/a/inconnu.png") == "inconnu.png"


def test_dataloaders_et_transformations(nih_factice):
    splits = donnees.decouper(donnees.lister_images(nih_factice[0]))
    loaders = donnees.creer_dataloaders(splits, taille=128, batch=16, workers=0)
    x, y = next(iter(loaders["train"]))
    assert tuple(x.shape) == (16, 3, 128, 128) and y.dtype == torch.float32 and set(y.tolist()) <= {0.0, 1.0}
    assert donnees.denormaliser(x[0]).shape == (128, 128, 3)
    assert tuple(donnees.preparer_image(Image.new("RGB", (70, 90)), 128).shape) == (3, 128, 128)


def test_metriques_roc_et_seuil():
    rng = np.random.RandomState(0)
    y = rng.randint(0, 2, 5000)
    p = np.clip(y * 0.6 + rng.normal(0.2, 0.25, 5000), 0, 1)
    m = evaluation.metriques(y, p, 0.5)
    assert m["tp"] + m["fn"] == (y == 1).sum() and m["tn"] + m["fp"] == (y == 0).sum()
    _, _, auc = evaluation.courbe_roc(y, p)
    ref = np.mean([(a > p[y == 0]).mean() + 0.5 * (a == p[y == 0]).mean() for a in p[y == 1][:500]])
    assert abs(auc - ref) < 0.02, "AUC conforme à sa définition (probabilité qu'un positif ait un meilleur score)"
    seuil = evaluation.choisir_seuil_rappel(y, p, 0.98)
    assert evaluation.metriques(y, p, seuil)["rappel"] >= 0.98
    assert evaluation.matrice_confusion(y, (p >= 0.5).astype(int)).sum() == 5000


def test_geler_et_degeler_le_backbone():
    m = modeles.construire_modele("resnet50", pretrained=False)
    modeles.geler_backbone(m, "resnet50", True)
    assert not m.layer1[0].conv1.weight.requires_grad and m.fc.weight.requires_grad
    modeles.geler_backbone(m, "resnet50", False)
    assert m.layer1[0].conv1.weight.requires_grad


def test_entrainement_sauvegarde_evaluation_robustesse(nih_factice, tmp_path, monkeypatch):
    monkeypatch.setattr(entrainement, "construire_modele", lambda nom, pretrained=True: modeles.construire_modele(nom, pretrained=False))
    splits = donnees.decouper(donnees.lister_images(nih_factice[0]))
    loaders = donnees.creer_dataloaders(splits, taille=128, batch=32, workers=0)
    dev = torch.device("cpu")
    hist = entrainement.lancer_experience("simple_cnn", loaders, dev, str(tmp_path), 128, epochs_scratch=4)
    assert len(hist["perte_val"]) >= 1 and os.path.exists(tmp_path / "clf_simple_cnn.pt")
    assert json.load(open(tmp_path / "hist_simple_cnn.json"))["acc_val"] == hist["acc_val"]
    modele, ck = modeles.charger_modele(str(tmp_path / "clf_simple_cnn.pt"), dev)
    assert ck["nom"] == "simple_cnn" and ck["taille"] == 128 and not modele.training
    probas, labels = evaluation.predire(modele, loaders["test"], dev)
    assert len(probas) == len(splits["test"]) and ((0 <= probas) & (probas <= 1)).all()
    ck["seuil"] = 0.4
    torch.save(ck, tmp_path / "best.pt")
    assert modeles.charger_modele(str(tmp_path / "best.pt"), dev)[1]["seuil"] == 0.4
    robustesse = evaluation.evaluer_robustesse(modele, splits["test"][:16], 128, dev, workers=0)
    assert {r["perturbation"] for r in robustesse} >= {"originale", "flou gaussien", "bruit gaussien", "compression JPEG"}


@pytest.mark.slow
def test_transfer_learning_en_deux_phases(nih_factice, tmp_path, monkeypatch):
    monkeypatch.setattr(entrainement, "construire_modele", lambda nom, pretrained=True: modeles.construire_modele(nom, pretrained=False))
    splits = donnees.decouper(donnees.lister_images(nih_factice[0]))
    loaders = donnees.creer_dataloaders(splits, taille=128, batch=32, workers=0)
    hist = entrainement.lancer_experience("mobilenet_v2", loaders, torch.device("cpu"), str(tmp_path), 128, epochs_tete=1, epochs_ft=1)
    assert hist["phase_a_epochs"] == 1 and len(hist["perte_val"]) == 2


@pytest.mark.parametrize("nom", modeles.NOMS_MODELES)
def test_gradcam_sur_chaque_architecture(nom):
    modele = modeles.construire_modele(nom, pretrained=False).eval()
    tenseur = donnees.preparer_image(Image.new("RGB", (128, 128), (200, 120, 140)), 128)
    cam, proba = gradcam.calculer_gradcam(modele, nom, tenseur, torch.device("cpu"))
    assert cam.shape == (128, 128) and cam.min() >= 0 and cam.max() <= 1.0 + 1e-6 and 0 <= proba <= 1
    assert gradcam.superposer_heatmap(donnees.denormaliser(tenseur), cam).dtype == np.uint8


@pytest.mark.slow
def test_gradcam_regarde_le_parasite(nih_factice, tmp_path, monkeypatch):
    """Sur des cellules où l'emplacement du parasite est connu, la chaleur doit se concentrer dessus."""
    monkeypatch.setattr(entrainement, "construire_modele", lambda nom, pretrained=True: modeles.construire_modele(nom, pretrained=False))
    racine, positions = nih_factice
    splits = donnees.decouper(donnees.lister_images(racine))
    loaders = donnees.creer_dataloaders(splits, taille=128, batch=32, workers=0)
    entrainement.lancer_experience("simple_cnn", loaders, torch.device("cpu"), str(tmp_path), 128, epochs_scratch=10)
    modele, _ = modeles.charger_modele(str(tmp_path / "clf_simple_cnn.pt"), torch.device("cpu"))
    dedans, dehors = [], []
    for chemin, label in splits["test"]:
        if label != 1:
            continue
        x, y = positions[os.path.basename(chemin)]
        cam, _ = gradcam.calculer_gradcam(modele, "simple_cnn", donnees.preparer_image(Image.open(chemin), 128), torch.device("cpu"))
        if cam.sum() == 0:
            continue
        masque = np.zeros((128, 128), bool)
        masque[max(y - 6, 0):y + 24, max(x - 6, 0):x + 24] = True
        dedans.append(cam[masque].mean())
        dehors.append(cam[~masque].mean())
    assert len(dedans) >= 5 and np.mean(dedans) > 3 * np.mean(dehors)
