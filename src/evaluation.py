"""
evaluation.py  —  Mesurer correctement la qualité d'un modèle de dépistage.

En médecine, l'accuracy ne suffit pas. Vocabulaire (classe positive = parasitée) :
  - TP (vrai positif)  : cellule parasitée détectée comme parasitée
  - FN (faux négatif)  : cellule parasitée ratée  <- LE PLUS GRAVE pour un dépistage
  - FP (faux positif)  : cellule saine signalée à tort
  - TN (vrai négatif)  : cellule saine reconnue saine
  - Rappel (sensibilité) = TP / (TP + FN)   : part des parasitées qu'on retrouve
  - Précision            = TP / (TP + FP)   : part des alertes qui sont justes
  - Spécificité          = TN / (TN + FP)   : part des saines bien reconnues
  - F1 = moyenne harmonique de la précision et du rappel
  - AUC (aire sous la courbe ROC) : qualité du modèle quel que soit le seuil de décision
Les métriques sont recalculées "à la main" avec numpy pour bien comprendre ce qu'elles mesurent.
"""
import io

import numpy as np
import torch
import matplotlib.pyplot as plt
from PIL import Image
from torch.utils.data import DataLoader
from torchvision import transforms

from .donnees import DatasetCellules, MOYENNE, ECART_TYPE


@torch.no_grad()
def predire(modele, loader, device):
    """Renvoie (probabilités d'être parasitée, vrais labels) pour tout un DataLoader."""
    modele.eval()
    probas, labels = [], []
    for images, y in loader:
        logits = modele(images.to(device)).squeeze(1)
        probas.append(torch.sigmoid(logits).cpu())     # sigmoïde : logit -> probabilité entre 0 et 1
        labels.append(y)
    return torch.cat(probas).numpy(), torch.cat(labels).numpy().astype(int)


def matrice_confusion(y_vrai, y_pred):
    """Renvoie [[TN, FP], [FN, TP]]."""
    y_vrai, y_pred = np.asarray(y_vrai), np.asarray(y_pred)
    tp = int(((y_vrai == 1) & (y_pred == 1)).sum())
    tn = int(((y_vrai == 0) & (y_pred == 0)).sum())
    fp = int(((y_vrai == 0) & (y_pred == 1)).sum())
    fn = int(((y_vrai == 1) & (y_pred == 0)).sum())
    return np.array([[tn, fp], [fn, tp]])


def metriques(y_vrai, probas, seuil=0.5):
    """Calcule toutes les métriques pour un seuil de décision donné (proba >= seuil -> parasitée)."""
    y_pred = (np.asarray(probas) >= seuil).astype(int)
    (tn, fp), (fn, tp) = matrice_confusion(y_vrai, y_pred)
    div = lambda a, b: a / b if b > 0 else 0.0          # évite les divisions par zéro
    precision = div(tp, tp + fp)
    rappel = div(tp, tp + fn)
    return {
        "seuil": float(seuil),
        "accuracy": div(tp + tn, tp + tn + fp + fn),
        "precision": precision,
        "rappel": rappel,
        "specificite": div(tn, tn + fp),
        "f1": div(2 * precision * rappel, precision + rappel),
        "tn": int(tn), "fp": int(fp), "fn": int(fn), "tp": int(tp),
    }


def courbe_roc(y_vrai, probas):
    """
    Courbe ROC : pour tous les seuils possibles, on trace le taux de vrais positifs (rappel)
    en fonction du taux de faux positifs. Renvoie (fpr, tpr, auc).
    """
    y_vrai, probas = np.asarray(y_vrai), np.asarray(probas)
    ordre = np.argsort(-probas)                          # du plus "suspect" au moins suspect
    y_trie = y_vrai[ordre]
    tp = np.concatenate([[0], np.cumsum(y_trie == 1)])
    fp = np.concatenate([[0], np.cumsum(y_trie == 0)])
    tpr = tp / max(tp[-1], 1)
    fpr = fp / max(fp[-1], 1)
    auc = float(np.sum((fpr[1:] - fpr[:-1]) * (tpr[1:] + tpr[:-1]) / 2))   # aire par trapèzes
    return fpr, tpr, auc


def choisir_seuil_rappel(y_vrai, probas, rappel_min=0.98):
    """
    Pour un dépistage, on préfère rater très peu de cas. On cherche le seuil LE PLUS ÉLEVÉ
    (donc le plus précis) qui garantit un rappel >= rappel_min.
    ATTENTION : ce seuil se choisit sur la VALIDATION, jamais sur le test.
    """
    y_vrai, probas = np.asarray(y_vrai), np.asarray(probas)
    ordre = np.argsort(-probas)
    y_trie, p_triees = y_vrai[ordre], probas[ordre]
    rappels = np.cumsum(y_trie == 1) / max((y_vrai == 1).sum(), 1)
    k = int(np.argmax(rappels >= rappel_min))            # premier rang où le rappel cible est atteint
    return float(p_triees[k])


# ----------------------------------------------------------------------------
# Graphiques
# ----------------------------------------------------------------------------
def tracer_courbes_apprentissage(historique, titre=""):
    """Perte et accuracy (train vs validation) : permet de repérer le sur-apprentissage."""
    fig, axes = plt.subplots(1, 2, figsize=(11, 4))
    epoques = range(1, len(historique["perte_train"]) + 1)
    axes[0].plot(epoques, historique["perte_train"], label="train")
    axes[0].plot(epoques, historique["perte_val"], label="validation")
    axes[0].set_title(f"Perte {titre}"); axes[0].set_xlabel("Époque"); axes[0].legend()
    axes[1].plot(epoques, historique["acc_train"], label="train")
    axes[1].plot(epoques, historique["acc_val"], label="validation")
    axes[1].set_title(f"Accuracy {titre}"); axes[1].set_xlabel("Époque"); axes[1].legend()
    phase_a = historique.get("phase_a_epochs", 0)
    if phase_a:
        for ax in axes:
            ax.axvline(phase_a + 0.5, color="gray", linestyle="--", alpha=0.6)   # début du fine-tuning
    plt.tight_layout()
    return fig


def tracer_matrice_confusion(cm, titre="", ax=None):
    """Affiche une matrice de confusion avec les effectifs dans chaque case."""
    if ax is None:
        _, ax = plt.subplots(figsize=(4.2, 3.8))
    ax.imshow(cm, cmap="Blues")
    for i in range(2):
        for j in range(2):
            ax.text(j, i, str(cm[i, j]), ha="center", va="center",
                    color="white" if cm[i, j] > cm.max() / 2 else "black", fontsize=13)
    ax.set_xticks([0, 1]); ax.set_xticklabels(["Prédit saine", "Prédit parasitée"])
    ax.set_yticks([0, 1]); ax.set_yticklabels(["Réel saine", "Réel parasitée"])
    ax.set_title(titre)
    return ax


def tracer_roc(courbes):
    """courbes : dictionnaire {nom_modele: (fpr, tpr, auc)}."""
    fig, ax = plt.subplots(figsize=(5.5, 5))
    for nom, (fpr, tpr, auc) in courbes.items():
        ax.plot(fpr, tpr, label=f"{nom} (AUC = {auc:.4f})")
    ax.plot([0, 1], [0, 1], "k--", alpha=0.4, label="hasard")
    ax.set_xlabel("Taux de faux positifs"); ax.set_ylabel("Rappel (taux de vrais positifs)")
    ax.set_title("Courbes ROC"); ax.legend(loc="lower right")
    plt.tight_layout()
    return fig


# ----------------------------------------------------------------------------
# Robustesse : que se passe-t-il si les images sont de moins bonne qualité ?
# (autre microscope, mise au point floue, éclairage différent, compression...)
# ----------------------------------------------------------------------------
class AjouterBruit:
    """Ajoute un bruit gaussien à une image PIL (capteur de mauvaise qualité)."""
    def __init__(self, sigma=0.08):
        self.sigma = sigma

    def __call__(self, image):
        tableau = np.asarray(image).astype(np.float32) / 255.0
        tableau = tableau + np.random.normal(0, self.sigma, tableau.shape)
        return Image.fromarray((np.clip(tableau, 0, 1) * 255).astype(np.uint8))


class CompressionJPEG:
    """Compresse l'image en JPEG de faible qualité (artefacts de compression)."""
    def __init__(self, qualite=20):
        self.qualite = qualite

    def __call__(self, image):
        tampon = io.BytesIO()
        image.convert("RGB").save(tampon, format="JPEG", quality=self.qualite)
        tampon.seek(0)
        return Image.open(tampon).convert("RGB")


def perturbations_standard():
    """Dictionnaire {nom: transformation PIL}. None = image originale, sans perturbation."""
    return {
        "originale": None,
        "flou gaussien": transforms.GaussianBlur(kernel_size=7, sigma=2.0),
        "plus sombre": transforms.ColorJitter(brightness=(0.6, 0.6)),
        "plus claire": transforms.ColorJitter(brightness=(1.5, 1.5)),
        "faible contraste": transforms.ColorJitter(contrast=(0.5, 0.5)),
        "bruit gaussien": AjouterBruit(0.08),
        "compression JPEG": CompressionJPEG(20),
    }


def evaluer_robustesse(modele, elements_test, taille, device, seuil=0.5, batch=64, workers=2):
    """Évalue le modèle sur le jeu de test perturbé de plusieurs façons. Renvoie une liste de dictionnaires."""
    resultats = []
    for nom, perturbation in perturbations_standard().items():
        etapes = [perturbation] if perturbation is not None else []
        etapes += [transforms.Resize((taille, taille)), transforms.ToTensor(),
                   transforms.Normalize(MOYENNE, ECART_TYPE)]
        dataset = DatasetCellules(elements_test, transforms.Compose(etapes))
        loader = DataLoader(dataset, batch_size=batch, shuffle=False, num_workers=workers)
        probas, labels = predire(modele, loader, device)
        m = metriques(labels, probas, seuil)
        m["perturbation"] = nom
        resultats.append(m)
    return resultats
