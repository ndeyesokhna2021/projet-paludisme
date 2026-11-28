"""
donnees.py  —  Tout ce qui touche aux DONNÉES du dataset NIH (cellules isolées).

Ce fichier sert à :
  1. télécharger le dataset et lister les images,
  2. découper les images en train / validation / test (SANS fuite de données),
  3. définir les transformations d'images (prétraitement + augmentation),
  4. fabriquer les Dataset et DataLoader PyTorch.

Vocabulaire :
  - label 1 = cellule PARASITÉE (c'est la classe "positive" qu'on veut détecter)
  - label 0 = cellule SAINE
"""
import os
import re
import glob
import random

import numpy as np
import torch
from PIL import Image
from torch.utils.data import Dataset, DataLoader
from torchvision import transforms

# Ordre des classes : l'indice dans cette liste = le label (0 = saine, 1 = parasitée)
NOMS_CLASSES = ["Saine", "Parasitée"]

# Moyenne et écart-type d'ImageNet. Les réseaux pré-entraînés (ResNet, MobileNet...)
# ont appris avec des images normalisées de cette façon : on fait pareil.
MOYENNE = [0.485, 0.456, 0.406]
ECART_TYPE = [0.229, 0.224, 0.225]


# ----------------------------------------------------------------------------
# 1. Téléchargement et listage des images
# ----------------------------------------------------------------------------
def telecharger_nih():
    """Télécharge le dataset NIH depuis Kaggle et renvoie le chemin du dossier."""
    import kagglehub  # importé ici car seulement utile pour le téléchargement
    return kagglehub.dataset_download("iarunava/cell-images-for-detecting-malaria")


def lister_images(chemin_dataset):
    """
    Parcourt le dataset et renvoie une liste de tuples (chemin_image, label).
    Les dossiers du dataset s'appellent 'Parasitized' et 'Uninfected' (noms imposés).
    """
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


# ----------------------------------------------------------------------------
# 2. Découpage train / validation / test SANS fuite de données
# ----------------------------------------------------------------------------
def identifiant_patient(chemin):
    """
    Les noms de fichiers du NIH commencent par un identifiant de patient/lame,
    par exemple 'C100P61ThinF_IMG_...' ou 'C1_thinF_IMG_...'  -> patient 'C100' / 'C1'.
    Toutes les cellules d'un même patient doivent rester dans le MÊME sous-ensemble,
    sinon le modèle "reconnaît" le patient (couleur de la coloration, etc.) au lieu
    d'apprendre la maladie : c'est la FUITE DE DONNÉES (data leakage).
    Si le motif n'est pas reconnu, on traite l'image comme son propre groupe.
    """
    nom = os.path.basename(chemin)
    trouve = re.match(r"^(C\d+)", nom)
    return trouve.group(1) if trouve else nom


def decouper(elements, ratios=(0.70, 0.15, 0.15), graine=42, par_patient=True):
    """
    Découpe la liste (chemin, label) en {"train": [...], "val": [...], "test": [...]}.
    - par_patient=True : on répartit des GROUPES entiers (un groupe = un patient).
    - par_patient=False : découpage image par image (plus simple, mais risque de fuite).
    Le résultat est déterministe : la même graine donne toujours le même découpage.
    """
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
    """Renvoie une liste de dictionnaires résumant chaque sous-ensemble (pour un tableau)."""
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
    """Vérifie qu'aucune image (et aucun patient) n'apparaît dans deux ensembles différents."""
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


# ----------------------------------------------------------------------------
# 3. Transformations d'images (c'est ici qu'on fait de la VISION PAR ORDINATEUR)
# ----------------------------------------------------------------------------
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
        transforms.ToTensor(),          # image PIL (0-255) -> tenseur (0-1), forme (3, H, W)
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


# ----------------------------------------------------------------------------
# 4. Dataset et DataLoader PyTorch
# ----------------------------------------------------------------------------
class DatasetCellules(Dataset):
    """
    Un Dataset PyTorch = un objet qui sait (1) combien il contient d'images
    et (2) renvoyer la i-ème image avec son label.
    """
    def __init__(self, elements, transformation):
        self.elements = elements              # liste de (chemin, label)
        self.transformation = transformation

    def __len__(self):
        return len(self.elements)

    def __getitem__(self, i):
        chemin, label = self.elements[i]
        image = Image.open(chemin).convert("RGB")     # on force 3 canaux (RGB)
        if self.transformation is not None:
            image = self.transformation(image)
        return image, torch.tensor(label, dtype=torch.float32)


def creer_dataloaders(splits, taille=128, batch=64, workers=2):
    """
    Un DataLoader découpe un Dataset en "batchs" (paquets de 64 images) et les fournit
    au modèle. Seul 'train' est mélangé (shuffle) à chaque époque.
    """
    t_train, t_eval = creer_transformations(taille)
    pin = torch.cuda.is_available()
    loaders = {}
    for nom in ["train", "val", "test"]:
        transfo = t_train if nom == "train" else t_eval
        dataset = DatasetCellules(splits[nom], transfo)
        loaders[nom] = DataLoader(dataset, batch_size=batch, shuffle=(nom == "train"),
                                  num_workers=workers, pin_memory=pin)
    return loaders
