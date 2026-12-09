
import os
import re
import glob
import random

import numpy as np
import torch
from PIL import Image
from torch.utils.data import Dataset, DataLoader
from torchvision import transforms

NOMS_CLASSES = ["Saine", "Parasitée"]

# Moyenne et écart-type d'ImageNet. Les réseaux pré-entraînés (ResNet, MobileNet...)
# ont appris avec des images normalisées de cette façon : on fait pareil.
MOYENNE = [0.485, 0.456, 0.406]
ECART_TYPE = [0.229, 0.224, 0.225]



def telecharger_nih():
    import kagglehub  # importé ici car seulement utile pour le téléchargement
    return kagglehub.dataset_download("iarunava/cell-images-for-detecting-malaria")


def lister_images(chemin_dataset):

    elements = []
    for nom_dossier, label in [("Uninfected", 0), ("Parasitized", 1)]:
        # "**" + recursive=True : on cherche dans tous les sous-dossiers
        candidats = glob.glob(os.path.join(chemin_dataset, "**", nom_dossier), recursive=True)
        candidats = [c for c in candidats if os.path.isdir(c)]
        if not candidats:
            raise FileNotFoundError(f"Dossier '{nom_dossier}' introuvable dans {chemin_dataset}")
        # Si le dataset contient un dossier dupliqué imbriqué, on garde le moins profond
        dossier = min(candidats, key=len)
        for chemin in sorted(glob.glob(os.path.join(dossier, "*.png"))):
            elements.append((chemin, label))
    return elements



def identifiant_patient(chemin):

    nom = os.path.basename(chemin)
    trouve = re.match(r"^(C\d+)", nom)
    return trouve.group(1) if trouve else nom


def decouper(elements, ratios=(0.70, 0.15, 0.15), graine=42, par_patient=True):

    rng = random.Random(graine)
    noms = ["train", "val", "test"]

    # 1) Regrouper les éléments par groupe
    groupes = {}
    for chemin, label in elements:
        cle = identifiant_patient(chemin) if par_patient else chemin
        groupes.setdefault(cle, []).append((chemin, label))

    # 2) Mélanger l'ordre des groupes (de façon reproductible)
    cles = sorted(groupes.keys())
    rng.shuffle(cles)

    # 3) Affecter chaque groupe au sous-ensemble le plus "en retard" sur sa cible
    total = len(elements)
    cibles = [r * total for r in ratios]
    splits = {n: [] for n in noms}
    for cle in cles:
        retards = [(cibles[i] - len(splits[noms[i]])) / cibles[i] for i in range(3)]
        choix = int(np.argmax(retards))
        splits[noms[choix]].extend(groupes[cle])

    # 4) Mélanger l'intérieur de chaque sous-ensemble
    for n in noms:
        rng.shuffle(splits[n])
    return splits


def resume_decoupage(splits):
    lignes = []
    for nom, elems in splits.items():
        n = len(elems)
        n_para = sum(l for _, l in elems)
        groupes = len({identifiant_patient(c) for c, _ in elems})
        lignes.append({
            "ensemble": nom,
            "images": n,
            "parasitées": n_para,
            "saines": n - n_para,
            "% parasitées": round(100 * n_para / max(n, 1), 1),
            "patients/groupes": groupes,
        })
    return lignes


def verifier_decoupage(splits, par_patient=True):
    noms = list(splits.keys())
    for i in range(len(noms)):
        for j in range(i + 1, len(noms)):
            a, b = noms[i], noms[j]
            chemins_communs = {c for c, _ in splits[a]} & {c for c, _ in splits[b]}
            assert not chemins_communs, f"Images communes entre {a} et {b} !"
            if par_patient:
                pa = {identifiant_patient(c) for c, _ in splits[a]}
                pb = {identifiant_patient(c) for c, _ in splits[b]}
                assert not (pa & pb), f"Patients communs entre {a} et {b} !"
    return True


def creer_transformations(taille=128):
    """
    Renvoie deux transformations :
      - 'train'      : redimensionnement + AUGMENTATION (retournements, rotation, couleur)
      - 'evaluation' : redimensionnement + normalisation uniquement (jamais d'aléatoire)
    L'augmentation fabrique des variantes de chaque image à chaque époque : le modèle
    voit plus de variété, ce qui limite le sur-apprentissage. Une cellule au microscope
    n'a pas de "haut" ni de "bas" : retournements et rotations sont donc valides.
    Le changement de couleur imite les différences de coloration/éclairage entre labos.
    """
    normalisation = transforms.Normalize(MOYENNE, ECART_TYPE)
    train = transforms.Compose([
        transforms.Resize((taille, taille)),
        transforms.RandomHorizontalFlip(),
        transforms.RandomVerticalFlip(),
        transforms.RandomRotation(20),
        transforms.ColorJitter(brightness=0.2, contrast=0.2, saturation=0.2, hue=0.02),
        transforms.ToTensor(),
        normalisation,
    ])
    evaluation = transforms.Compose([
        transforms.Resize((taille, taille)),
        transforms.ToTensor(),
        normalisation,
    ])
    return train, evaluation


def preparer_image(image_pil, taille=128):
    """Prépare UNE image PIL pour le modèle (utilisé par l'application et Grad-CAM)."""
    _, evaluation = creer_transformations(taille)
    return evaluation(image_pil.convert("RGB"))


def denormaliser(tenseur):
    """Inverse la normalisation : tenseur (3,H,W) -> tableau numpy (H,W,3) entre 0 et 1, pour l'affichage."""
    moyenne = torch.tensor(MOYENNE).view(3, 1, 1)
    ecart = torch.tensor(ECART_TYPE).view(3, 1, 1)
    image = (tenseur.cpu() * ecart + moyenne).clamp(0, 1)
    return image.permute(1, 2, 0).numpy()


class DatasetCellules(Dataset):

    def __init__(self, elements, transformation):
        self.elements = elements
        self.transformation = transformation

    def __len__(self):
        return len(self.elements)

    def __getitem__(self, i):
        chemin, label = self.elements[i]
        image = Image.open(chemin).convert("RGB")
        if self.transformation is not None:
            image = self.transformation(image)
        return image, torch.tensor(label, dtype=torch.float32)


def creer_dataloaders(splits, taille=128, batch=64, workers=2):

    t_train, t_eval = creer_transformations(taille)
    pin = torch.cuda.is_available()
    loaders = {}
    for nom in ["train", "val", "test"]:
        transfo = t_train if nom == "train" else t_eval
        dataset = DatasetCellules(splits[nom], transfo)
        loaders[nom] = DataLoader(dataset, batch_size=batch, shuffle=(nom == "train"),
                                  num_workers=workers, pin_memory=pin)
    return loaders
