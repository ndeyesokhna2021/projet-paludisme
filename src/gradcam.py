"""
gradcam.py  —  Grad-CAM : voir OÙ le modèle regarde pour prendre sa décision.

Principe (en 4 étapes) :
  1. On fait passer l'image dans le réseau et on récupère les cartes de caractéristiques A
     de la dernière couche convolutive (chaque carte = un type de motif détecté).
  2. On calcule le gradient du score "parasitée" par rapport à ces cartes : il dit à quel
     point chaque carte a contribué à la décision.
  3. On moyenne chaque gradient -> un POIDS par carte. On fait la somme pondérée des cartes.
  4. On garde les valeurs positives (ReLU), on normalise entre 0 et 1 et on agrandit
     jusqu'à la taille de l'image : c'est la carte de chaleur (rouge = zone importante).
Si la zone rouge est sur le parasite, le modèle "regarde au bon endroit". Si elle est sur le
bord ou le fond, le modèle a peut-être appris un raccourci : très utile pour l'analyse critique.
"""
import numpy as np
import torch
import torch.nn.functional as F
import matplotlib

from .modeles import couche_cible_gradcam
from .donnees import denormaliser


def calculer_gradcam(modele, nom_modele, tenseur_image, device):
    """
    tenseur_image : tenseur (3,H,W) déjà normalisé (voir donnees.preparer_image).
    Renvoie (carte de chaleur numpy (H,W) entre 0 et 1, probabilité d'être parasitée).
    À appeler HORS de torch.no_grad() (on a besoin des gradients).
    """
    modele.eval()
    couche = couche_cible_gradcam(modele, nom_modele)
    stock = {}

    def hook_forward(module, entree, sortie):
        stock["activations"] = sortie                                   # cartes A
        sortie.register_hook(lambda grad: stock.__setitem__("gradients", grad))   # gradients dA

    poignee = couche.register_forward_hook(hook_forward)
    x = tenseur_image.unsqueeze(0).to(device).requires_grad_(True)
    logit = modele(x).squeeze()
    modele.zero_grad()
    logit.backward()                                                    # gradient du score parasitée
    poignee.remove()

    A = stock["activations"].detach()[0]            # (C, h, w)
    G = stock["gradients"].detach()[0]              # (C, h, w)
    poids = G.mean(dim=(1, 2))                      # un poids par carte
    cam = F.relu((poids[:, None, None] * A).sum(dim=0))
    cam = cam / (cam.max() + 1e-8)                  # normalisation entre 0 et 1
    cam = F.interpolate(cam[None, None], size=tenseur_image.shape[1:], mode="bilinear",
                        align_corners=False)[0, 0]  # agrandissement à la taille de l'image
    proba = torch.sigmoid(logit.detach()).item()
    return cam.cpu().numpy(), proba


def superposer_heatmap(image_rgb, cam, alpha=0.45):
    """
    image_rgb : tableau (H,W,3) entre 0 et 1 ; cam : (H,W) entre 0 et 1.
    Renvoie une image (H,W,3) uint8 : l'image avec la carte de chaleur par-dessus.
    """
    couleurs = matplotlib.colormaps["jet"](cam)[..., :3]      # colormap bleu -> rouge
    melange = (1 - alpha) * image_rgb + alpha * couleurs
    return (np.clip(melange, 0, 1) * 255).astype(np.uint8)


def grille_gradcam(modele, nom_modele, elements, taille, device, titres=None, colonnes=4):
    """
    Affiche pour chaque image : l'originale (ligne du haut) et Grad-CAM (ligne du dessous).
    elements : liste de (chemin, label).
    """
    import matplotlib.pyplot as plt
    from PIL import Image
    from .donnees import preparer_image

    n = len(elements)
    fig, axes = plt.subplots(2, n, figsize=(3 * n, 6.4), squeeze=False)
    for i, (chemin, label) in enumerate(elements):
        image = Image.open(chemin).convert("RGB")
        tenseur = preparer_image(image, taille)
        cam, proba = calculer_gradcam(modele, nom_modele, tenseur, device)
        base = denormaliser(tenseur)
        axes[0, i].imshow(base); axes[0, i].axis("off")
        axes[0, i].set_title((titres[i] if titres else f"réel : {label}") + f"\nP(parasitée)={proba:.2f}", fontsize=9)
        axes[1, i].imshow(superposer_heatmap(base, cam)); axes[1, i].axis("off")
    plt.tight_layout()
    return fig
