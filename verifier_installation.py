"""
verifier_installation.py  —  Vérifie en quelques secondes que l'ordinateur est prêt à faire tourner l'application.

Usage :  python verifier_installation.py                      (vérification complète, après l'entraînement)
         python verifier_installation.py --avant-entrainement  (les modèles .pt ne sont pas encore requis)
Contrôle : version de Python, bibliothèques installées, modèles entraînés présents, génération d'un PDF de test.
Code de sortie 0 = tout est prêt ; 1 = au moins un point bloquant (les lignes marquées ECHEC).
"""
import os
import sys
import importlib

RACINE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, RACINE)
os.environ.setdefault("DOSSIER_MODELES", os.path.join(RACINE, "modeles"))

AVANT_ENTRAINEMENT = "--avant-entrainement" in sys.argv
bloquant = False


def ligne(etat, texte):
    print(f"[{etat:^6}] {texte}")


# 1. Python
ok = sys.version_info >= (3, 9)
ligne("OK" if ok else "ECHEC", f"Python {sys.version.split()[0]} (3.9 ou plus requis)")
bloquant |= not ok

# 2. Bibliothèques
for module, paquet in [("torch", "torch"), ("torchvision", "torchvision"), ("numpy", "numpy"), ("PIL", "pillow"),
                       ("matplotlib", "matplotlib"), ("pandas", "pandas"), ("reportlab", "reportlab"),
                       ("streamlit", "streamlit"), ("ultralytics", "ultralytics"), ("gradio", "gradio (facultatif)")]:
    try:
        m = importlib.import_module(module)
        ligne("OK", f"{paquet} {getattr(m, '__version__', '')}")
    except Exception:
        facultatif = "facultatif" in paquet
        ligne("AVERT" if facultatif else "ECHEC", f"{paquet} manquant -> pip install {paquet.split()[0]}")
        bloquant |= not facultatif

# 3. Modèles
dossier = os.environ["DOSSIER_MODELES"]
for fichier, role in [("detecteur_yolo.pt", "détection sur frottis (notebook 4)"), ("classifieur_meilleur.pt", "classification de cellule (notebook 2)")]:
    present = os.path.exists(os.path.join(dossier, fichier))
    ligne("OK" if present else "AVERT", f"{fichier} : {role}" + ("" if present else "  <- absent : l'onglet correspondant sera désactivé"))
if not any(os.path.exists(os.path.join(dossier, f)) for f in ("detecteur_yolo.pt", "classifieur_meilleur.pt")):
    if AVANT_ENTRAINEMENT:
        ligne("AVERT", "aucun modèle pour l'instant : normal avant l'exécution des notebooks 2 et 4")
    else:
        ligne("ECHEC", f"aucun modèle dans {dossier} : copiez-y les fichiers .pt produits par les notebooks")
        bloquant = True

# 4. Calcul
try:
    import torch
    ligne("OK", "GPU disponible" if torch.cuda.is_available() else "Pas de GPU : l'application utilisera le processeur (suffisant pour la démonstration)")
except Exception:
    pass

# 5. Génération d'un PDF de test
try:
    import numpy as np
    from application import rapport_pdf as R
    from application import logique as L
    faux = {"nom": "test.png", "taille": (100, 100), "n_parasitees": 1, "n_saines": 9, "parasitemie": 10.0,
            "image_annotee": np.zeros((100, 100, 3), np.uint8), "qualite": {"codes": [], "calibre": False, "niveau": "bon", "messages": []}}
    pdf = R.rapport_frottis_pdf(L.agreger([faux]), 0.25, None, {}, "fr")
    ligne("OK" if pdf[:5] == b"%PDF-" else "ECHEC", f"génération d'un rapport PDF de test ({len(pdf) // 1024} Ko)")
    bloquant |= pdf[:5] != b"%PDF-"
except Exception as erreur:
    ligne("ECHEC", f"génération du PDF impossible : {erreur}")
    bloquant = True

print()
print("=> Installation INCOMPLÈTE : corrigez les lignes ECHEC." if bloquant else "=> Tout est prêt.")
sys.exit(1 if bloquant else 0)
