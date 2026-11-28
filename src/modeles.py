"""
modeles.py  —  Les réseaux de neurones utilisés pour CLASSIFIER une cellule (saine / parasitée).

Quatre modèles sont comparés :
  - "simple_cnn"     : un petit CNN écrit à la main, entraîné depuis zéro (point de référence)
  - "mobilenet_v2"   : léger et rapide, pré-entraîné sur ImageNet (transfer learning)
  - "efficientnet_b0": bon compromis précision / taille, pré-entraîné
  - "resnet50"       : plus profond et plus lourd, pré-entraîné

TRANSFER LEARNING : on reprend un réseau déjà entraîné sur des millions d'images (ImageNet).
Ses premières couches savent déjà détecter des bords, des textures, des formes. On remplace
seulement la dernière couche (la "tête") par une couche à UNE sortie : un nombre (logit) qui,
passé dans une sigmoïde, donne la probabilité que la cellule soit parasitée.
"""
import torch
import torch.nn as nn
from torchvision import models

NOMS_MODELES = ["simple_cnn", "mobilenet_v2", "efficientnet_b0", "resnet50"]


class SimpleCNN(nn.Module):
    """
    CNN minimal : 4 blocs [Convolution -> BatchNorm -> ReLU (-> MaxPool)] puis une couche linéaire.
      - Convolution : détecte des motifs locaux (bords, taches...) avec des filtres 3x3
      - BatchNorm   : stabilise et accélère l'apprentissage
      - ReLU        : fonction d'activation non linéaire (garde les valeurs positives)
      - MaxPool     : divise la taille de l'image par 2 (garde le signal le plus fort)
      - Pooling global moyen : résume chaque carte de caractéristiques en un seul nombre
    """
    def __init__(self, dropout=0.3):
        super().__init__()

        def bloc(c_in, c_out, pool=True):
            couches = [nn.Conv2d(c_in, c_out, kernel_size=3, padding=1),
                       nn.BatchNorm2d(c_out),
                       nn.ReLU()]                       # pas "inplace" : nécessaire pour Grad-CAM
            if pool:
                couches.append(nn.MaxPool2d(2))
            return nn.Sequential(*couches)

        # Le dernier bloc n'a pas de MaxPool : on garde une carte 16x16 pour Grad-CAM
        self.features = nn.Sequential(bloc(3, 32), bloc(32, 64), bloc(64, 128), bloc(128, 128, pool=False))
        self.pool_globale = nn.AdaptiveAvgPool2d(1)
        self.classifieur = nn.Sequential(nn.Flatten(), nn.Dropout(dropout), nn.Linear(128, 1))

    def forward(self, x):
        x = self.features(x)
        x = self.pool_globale(x)
        return self.classifieur(x)          # forme (batch, 1) : un logit par image


def construire_modele(nom, pretrained=True):
    """Construit un modèle par son nom. pretrained=True charge les poids ImageNet (transfer learning)."""
    if nom == "simple_cnn":
        return SimpleCNN()
    if nom == "mobilenet_v2":
        m = models.mobilenet_v2(weights=models.MobileNet_V2_Weights.DEFAULT if pretrained else None)
        m.classifier[1] = nn.Linear(m.classifier[1].in_features, 1)     # nouvelle tête
        return m
    if nom == "efficientnet_b0":
        m = models.efficientnet_b0(weights=models.EfficientNet_B0_Weights.DEFAULT if pretrained else None)
        m.classifier[1] = nn.Linear(m.classifier[1].in_features, 1)
        return m
    if nom == "resnet50":
        m = models.resnet50(weights=models.ResNet50_Weights.DEFAULT if pretrained else None)
        m.fc = nn.Linear(m.fc.in_features, 1)
        return m
    raise ValueError(f"Modèle inconnu : {nom}. Choix : {NOMS_MODELES}")


def obtenir_tete(modele, nom):
    """Renvoie la dernière couche (la 'tête') du modèle."""
    return modele.fc if nom == "resnet50" else modele.classifier


def geler_backbone(modele, nom, geler=True):
    """
    geler=True  : on fige tout sauf la tête -> seule la tête apprend (phase 1 du transfer learning)
    geler=False : on dégèle tout -> FINE-TUNING (phase 2), avec un petit learning rate
    """
    for p in modele.parameters():
        p.requires_grad = not geler
    for p in obtenir_tete(modele, nom).parameters():
        p.requires_grad = True              # la tête apprend toujours


def couche_cible_gradcam(modele, nom):
    """Dernière couche convolutive : c'est elle que Grad-CAM utilise pour fabriquer la carte de chaleur."""
    if nom == "resnet50":
        return modele.layer4[-1]
    return modele.features[-1]              # simple_cnn, mobilenet_v2, efficientnet_b0


def sauvegarder_modele(chemin, modele, nom, taille, **extra):
    """Sauvegarde les poids + les informations nécessaires pour recharger le modèle plus tard."""
    torch.save({"nom": nom, "taille": taille, "etat": modele.state_dict(), **extra}, chemin)


def charger_modele(chemin, device):
    """Recharge un modèle sauvegardé. Renvoie (modele_en_mode_eval, dictionnaire_du_checkpoint)."""
    ck = torch.load(chemin, map_location=device)
    modele = construire_modele(ck["nom"], pretrained=False)
    modele.load_state_dict(ck["etat"])
    modele.to(device).eval()
    return modele, ck
