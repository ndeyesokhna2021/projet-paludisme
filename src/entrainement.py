"""
entrainement.py  —  La boucle d'entraînement.

Une ÉPOQUE = le modèle voit une fois toutes les images d'entraînement.
À chaque batch :
   1. le modèle fait une prédiction (forward)
   2. on mesure l'erreur avec la fonction de perte (BCEWithLogitsLoss)
   3. on calcule les gradients (backward) : "dans quel sens corriger chaque poids ?"
   4. l'optimiseur (Adam) met à jour les poids
Après chaque époque, on mesure la perte sur la VALIDATION (images jamais utilisées pour apprendre).
Si elle ne s'améliore plus pendant 'patience' époques -> arrêt anticipé (early stopping),
et on garde les meilleurs poids : c'est la protection contre le sur-apprentissage.
"""
import os
import json
import time
import random

import numpy as np
import torch
import torch.nn as nn

from .modeles import (construire_modele, geler_backbone, sauvegarder_modele)


def fixer_graine(graine=42):
    """Rend les expériences reproductibles (mêmes tirages aléatoires à chaque lancement)."""
    random.seed(graine)
    np.random.seed(graine)
    torch.manual_seed(graine)
    torch.cuda.manual_seed_all(graine)


def entrainer_une_epoque(modele, loader, critere, optimiseur, device, scaler, utiliser_amp):
    modele.train()                                   # active dropout / batchnorm en mode apprentissage
    perte_totale, bons, total = 0.0, 0, 0
    for images, labels in loader:
        images = images.to(device, non_blocking=True)
        labels = labels.to(device, non_blocking=True)
        optimiseur.zero_grad(set_to_none=True)       # remet les gradients à zéro
        # autocast = calcul en demi-précision sur GPU : plus rapide, même résultat
        with torch.autocast(device_type=device.type, dtype=torch.float16, enabled=utiliser_amp):
            logits = modele(images).squeeze(1)       # (batch,1) -> (batch,)
            perte = critere(logits, labels)
        scaler.scale(perte).backward()               # calcule les gradients
        scaler.step(optimiseur)                      # met à jour les poids
        scaler.update()
        perte_totale += perte.item() * images.size(0)
        bons += ((logits > 0).float() == labels).sum().item()   # logit > 0 <=> probabilité > 0.5
        total += images.size(0)
    return perte_totale / total, bons / total


@torch.no_grad()                                     # pas de gradients en évaluation : plus rapide
def evaluer_une_epoque(modele, loader, critere, device):
    modele.eval()
    perte_totale, bons, total = 0.0, 0, 0
    for images, labels in loader:
        images, labels = images.to(device), labels.to(device)
        logits = modele(images).squeeze(1)
        perte_totale += critere(logits, labels).item() * images.size(0)
        bons += ((logits > 0).float() == labels).sum().item()
        total += images.size(0)
    return perte_totale / total, bons / total


def entrainer(modele, loaders, device, epochs, lr, chemin_sauvegarde, nom_modele, taille,
              patience=4, poids_decay=1e-4):
    """
    Entraîne le modèle, sauvegarde le MEILLEUR (plus faible perte de validation) dans
    'chemin_sauvegarde', recharge ces meilleurs poids à la fin et renvoie l'historique.
    """
    critere = nn.BCEWithLogitsLoss()                 # perte adaptée à la classification binaire
    parametres = [p for p in modele.parameters() if p.requires_grad]   # uniquement ceux qui apprennent
    optimiseur = torch.optim.Adam(parametres, lr=lr, weight_decay=poids_decay)
    # Si la perte de validation stagne, on divise le learning rate par 2
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(optimiseur, mode="min", factor=0.5, patience=1)
    utiliser_amp = device.type == "cuda"
    scaler = torch.amp.GradScaler("cuda", enabled=utiliser_amp)

    historique = {"perte_train": [], "perte_val": [], "acc_train": [], "acc_val": []}
    meilleure_perte, sans_amelioration = float("inf"), 0

    for epoque in range(1, epochs + 1):
        debut = time.time()
        perte_t, acc_t = entrainer_une_epoque(modele, loaders["train"], critere, optimiseur,
                                              device, scaler, utiliser_amp)
        perte_v, acc_v = evaluer_une_epoque(modele, loaders["val"], critere, device)
        scheduler.step(perte_v)

        historique["perte_train"].append(perte_t)
        historique["perte_val"].append(perte_v)
        historique["acc_train"].append(acc_t)
        historique["acc_val"].append(acc_v)

        if perte_v < meilleure_perte - 1e-4:         # amélioration : on sauvegarde
            meilleure_perte, sans_amelioration = perte_v, 0
            sauvegarder_modele(chemin_sauvegarde, modele, nom_modele, taille)
            marque = "  <- meilleur"
        else:
            sans_amelioration += 1
            marque = ""
        print(f"Époque {epoque:2d}/{epochs} | perte train {perte_t:.4f} val {perte_v:.4f} | "
              f"acc train {acc_t:.4f} val {acc_v:.4f} | {time.time() - debut:.0f}s{marque}")
        if sans_amelioration >= patience:
            print(f"Arrêt anticipé : pas d'amélioration depuis {patience} époques.")
            break

    # On recharge les meilleurs poids (et non ceux de la dernière époque)
    ck = torch.load(chemin_sauvegarde, map_location=device)
    modele.load_state_dict(ck["etat"])
    return historique


def lancer_experience(nom, loaders, device, dossier_modeles, taille,
                      epochs_tete=3, epochs_ft=8, epochs_scratch=15):
    """
    Lance l'entraînement complet d'un modèle.
      - simple_cnn : un seul entraînement depuis zéro.
      - modèles pré-entraînés : PHASE A (tête seule, lr=1e-3) puis PHASE B (fine-tuning, lr=1e-4).
    Sauvegarde 'clf_<nom>.pt' (poids) et 'hist_<nom>.json' (courbes) dans dossier_modeles.
    """
    fixer_graine(42)
    modele = construire_modele(nom, pretrained=True).to(device)
    chemin = os.path.join(dossier_modeles, f"clf_{nom}.pt")

    if nom == "simple_cnn":
        hist = entrainer(modele, loaders, device, epochs_scratch, 1e-3, chemin, nom, taille, patience=4)
        hist["phase_a_epochs"] = 0
    else:
        print(f"--- {nom} | PHASE A : seule la tête apprend ---")
        geler_backbone(modele, nom, geler=True)
        hist_a = entrainer(modele, loaders, device, epochs_tete, 1e-3, chemin, nom, taille, patience=epochs_tete)
        print(f"--- {nom} | PHASE B : fine-tuning de tout le réseau ---")
        geler_backbone(modele, nom, geler=False)
        hist_b = entrainer(modele, loaders, device, epochs_ft, 1e-4, chemin, nom, taille, patience=3)
        hist = {k: hist_a[k] + hist_b[k] for k in hist_a}
        hist["phase_a_epochs"] = len(hist_a["perte_train"])

    with open(os.path.join(dossier_modeles, f"hist_{nom}.json"), "w") as f:
        json.dump(hist, f)
    return hist
