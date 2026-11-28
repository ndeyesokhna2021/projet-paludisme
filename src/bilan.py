"""
bilan.py  —  Diagnostics COMPACTS à coller dans la conversation après l'exécution d'un notebook.

Pourquoi : les deux hypothèses fragiles du projet (identifiant de patient dans les noms de fichiers NIH ; structure des
fichiers training.json / test.json de BBBC041) ne peuvent être vérifiées qu'avec les vrais jeux de données. Ces fonctions
les contrôlent, listent les ALERTES éventuelles et affichent un bloc court « BILAN À COLLER ».
"""
import json
import os
import re
from collections import Counter

import numpy as np


def afficher_bilan(titre, dictionnaire):
    """Affiche un bilan encadré, facile à copier-coller."""
    print(f"===== BILAN À COLLER : {titre} =====")
    print(json.dumps(dictionnaire, indent=1, ensure_ascii=False, default=str))
    print("===== FIN DU BILAN =====")


# ----------------------------------------------------------------------------
# NIH : noms de fichiers, groupes « patients », découpage
# ----------------------------------------------------------------------------
def bilan_nih(elements, splits, identifiant_patient, resume_decoupage):
    """
    Contrôle le dataset NIH et son découpage par patient. `identifiant_patient` et `resume_decoupage` sont les
    fonctions de src.donnees (passées en paramètre pour garder ce module léger).
    """
    n = len(elements)
    noms = [os.path.basename(c) for c, _ in elements]
    n_para = sum(label for _, label in elements)
    conformes = sum(1 for nom in noms if re.match(r"^C\d+", nom))
    groupes = Counter(identifiant_patient(c) for c, _ in elements)
    classes_par_groupe = {}
    for c, label in elements:
        classes_par_groupe.setdefault(identifiant_patient(c), set()).add(label)
    tailles = sorted(groupes.values())
    resume = resume_decoupage(splits)
    exemples = {"Parasitized": [os.path.basename(c) for c, l in elements if l == 1][:8],
                "Uninfected": [os.path.basename(c) for c, l in elements if l == 0][:8]}

    alertes = []
    if not 26000 <= n <= 29000:
        alertes.append(f"Nombre d'images inattendu ({n}) : on attend environ 27 558. Dossier dupliqué ou téléchargement incomplet ?")
    if n and abs(n_para / n - 0.5) > 0.05:
        alertes.append(f"Classes non équilibrées ({100 * n_para / n:.1f} % de parasitées) : le dataset NIH est censé être ~50/50.")
    if n and 100 * conformes / n < 95:
        alertes.append(f"Seulement {100 * conformes / n:.1f} % des noms de fichiers commencent par « C<numéro> » : "
                       "adapter identifiant_patient() dans src/donnees.py (voir les exemples de noms ci-dessous).")
    if n and len(groupes) > 0.9 * n:
        alertes.append(f"{len(groupes)} groupes pour {n} images : presque chaque image est son propre « patient ». Le découpage n'est "
                       "donc PAS fait par patient (risque de fuite de données). Vérifier le motif des noms de fichiers.")
    if len(groupes) < 30:
        alertes.append(f"Seulement {len(groupes)} groupe(s) « patient » détecté(s) : le découpage par patient est peu fiable. "
                       "Vérifier le motif des noms de fichiers.")
    if n and tailles and tailles[-1] > 0.2 * n:
        alertes.append(f"Un seul groupe contient {100 * tailles[-1] / n:.0f} % des images : le découpage 70/15/15 sera déséquilibré.")
    cibles = {"train": 70, "val": 15, "test": 15}
    for ligne in resume:
        ecart = abs(100 * ligne["images"] / max(n, 1) - cibles[ligne["ensemble"]])
        if ecart > 5:
            alertes.append(f"Ensemble « {ligne['ensemble']} » : {100 * ligne['images'] / max(n, 1):.1f} % des images "
                           f"(cible {cibles[ligne['ensemble']]} %).")
        if ligne["images"] and not 0.3 <= ligne["parasitées"] / ligne["images"] <= 0.7:
            alertes.append(f"Ensemble « {ligne['ensemble']} » : classes très déséquilibrées ({ligne['% parasitées']} % de parasitées).")
    return {
        "images": n, "parasitees": n_para, "saines": n - n_para, "pourcentage_parasitees": round(100 * n_para / max(n, 1), 2),
        "noms_au_motif_patient_pct": round(100 * conformes / max(n, 1), 1), "groupes_patients": len(groupes),
        "taille_groupe_min_mediane_max": [tailles[0], int(np.median(tailles)), tailles[-1]] if tailles else [],
        "groupes_avec_les_deux_classes": sum(1 for v in classes_par_groupe.values() if len(v) == 2),
        "decoupage": resume, "exemples_de_noms": exemples, "alertes": alertes or ["aucune"],
    }


# ----------------------------------------------------------------------------
# BBBC041 : structure des fichiers JSON et cohérence des boîtes
# ----------------------------------------------------------------------------
def bilan_bbbc041(racine, lire_annotations, correspondance_classes):
    """
    Contrôle la structure réelle de training.json / test.json : clés attendues, boîtes valides, images présentes sur le
    disque, tailles cohérentes, catégories rencontrées. `lire_annotations` et `correspondance_classes` viennent de
    src.detection (passés en paramètre).
    """
    from PIL import Image
    rapport, alertes = {}, []
    categories_inconnues = Counter()
    for fichier in ("training.json", "test.json"):
        try:
            items = lire_annotations(racine, fichier)
        except Exception as erreur:
            alertes.append(f"{fichier} illisible : {erreur}")
            continue
        invalides = {"item_sans_structure": 0, "objet_sans_boite": 0, "boite_inversee": 0, "boite_hors_image": 0,
                     "boite_nulle": 0, "image_absente": 0, "taille_json_differente": 0}
        categories, nb_objets, objets_total = Counter(), [], 0
        verifiees = 0
        for item in items:
            try:
                nom = os.path.basename(item["image"]["pathname"])
                hauteur, largeur = item["image"]["shape"]["r"], item["image"]["shape"]["c"]
                objets = item["objects"]
            except (KeyError, TypeError):
                invalides["item_sans_structure"] += 1
                continue
            chemin = os.path.join(racine, "images", nom)
            if not os.path.exists(chemin):
                invalides["image_absente"] += 1
            elif verifiees < 25:                                  # on compare la taille réelle de 25 images (lecture de l en-tête seulement)
                verifiees += 1
                if Image.open(chemin).size != (largeur, hauteur):
                    invalides["taille_json_differente"] += 1
            nb_objets.append(len(objets))
            for obj in objets:
                objets_total += 1
                categories[obj.get("category", "?")] += 1
                if obj.get("category") not in correspondance_classes and obj.get("category") not in (
                        "leukocyte", "difficult"):
                    categories_inconnues[obj.get("category", "?")] += 1
                try:
                    r0, c0 = obj["bounding_box"]["minimum"]["r"], obj["bounding_box"]["minimum"]["c"]
                    r1, c1 = obj["bounding_box"]["maximum"]["r"], obj["bounding_box"]["maximum"]["c"]
                except (KeyError, TypeError):
                    invalides["objet_sans_boite"] += 1
                    continue
                if r1 < r0 or c1 < c0:
                    invalides["boite_inversee"] += 1
                if r0 < 0 or c0 < 0 or r1 > hauteur or c1 > largeur:
                    invalides["boite_hors_image"] += 1
                if r1 == r0 or c1 == c0:
                    invalides["boite_nulle"] += 1
        regroupees = Counter()
        for cat, n in categories.items():
            regroupees[{0: "parasitee", 1: "saine"}.get(correspondance_classes.get(cat), "ignoree")] += n
        total_utile = regroupees["parasitee"] + regroupees["saine"]
        rapport[fichier] = {
            "images": len(items), "objets": objets_total, "categories": dict(categories), "apres_regroupement": dict(regroupees),
            "pct_parasitees_parmi_cellules_retenues": round(100 * regroupees["parasitee"] / max(total_utile, 1), 2),
            "objets_par_image_min_mediane_max": [min(nb_objets), int(np.median(nb_objets)), max(nb_objets)] if nb_objets else [],
            "anomalies": {k: v for k, v in invalides.items() if v},
        }
        for cle, n in invalides.items():
            if n:
                alertes.append(f"{fichier} : {n} cas « {cle} »")
    if categories_inconnues:
        alertes.append(f"Catégories non prévues (elles seront ignorées par la conversion) : {dict(categories_inconnues)}")
    if not rapport:
        alertes.append("Aucun fichier d'annotations lisible : vérifier le téléchargement et trouver_racine().")
    rapport["alertes"] = alertes or ["aucune"]
    return rapport


# ----------------------------------------------------------------------------
# Fichiers de résultats produits par les notebooks
# ----------------------------------------------------------------------------
def bilan_fichiers(dossier_resultats, noms):
    """Affiche le contenu (tronqué) des fichiers de résultats demandés qui existent, pour les coller dans la conversation."""
    for nom in noms:
        chemin = os.path.join(dossier_resultats, nom)
        if not os.path.exists(chemin):
            print(f"--- {nom} : ABSENT (la cellule qui le produit n'a pas été exécutée ?)")
            continue
        with open(chemin, encoding="utf-8") as f:
            contenu = f.read()
        print(f"--- {nom}")
        print(contenu if len(contenu) < 4000 else contenu[:4000] + "\n[... tronqué ...]")
