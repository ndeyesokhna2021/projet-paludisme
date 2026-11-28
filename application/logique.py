"""
logique.py  —  La partie "cerveau" de l'application, SANS aucun code d'affichage.

Séparer la logique (charger les modèles, analyser une image) de l'interface (boutons, couleurs)
permet de tester l'une sans l'autre et de changer d'interface (Gradio, Streamlit...) facilement.
"""
import os
import sys
import io
import json
import math
import zipfile
import hashlib
import datetime

RACINE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if RACINE not in sys.path:
    sys.path.insert(0, RACINE)

# --- Fonctionnement HORS LIGNE : on coupe toute télémétrie / vérification réseau avant d'importer les bibliothèques ---
os.environ.setdefault("YOLO_OFFLINE", "1")
os.environ.setdefault("GRADIO_ANALYTICS_ENABLED", "False")
os.environ.setdefault("HF_HUB_OFFLINE", "1")

import numpy as np
import torch
from PIL import Image

from src.modeles import charger_modele
from src.donnees import preparer_image, denormaliser
from src.gradcam import calculer_gradcam, superposer_heatmap
from src.detection import predire_frottis
from src import qualite as Q

DOSSIER_MODELES = os.environ.get("DOSSIER_MODELES", os.path.join(RACINE, "modeles"))
DOSSIER_RESULTATS = os.environ.get("DOSSIER_RESULTATS", os.path.join(RACINE, "resultats"))
CHEMIN_CLASSIFIEUR = os.path.join(DOSSIER_MODELES, "classifieur_meilleur.pt")
CHEMIN_DETECTEUR = os.path.join(DOSSIER_MODELES, "detecteur_yolo.pt")
CHEMIN_REFERENTIEL = os.path.join(DOSSIER_RESULTATS, "reference_qualite.json")
CHEMIN_REGLE = os.path.join(DOSSIER_RESULTATS, "regle_decision.json")
APPAREIL = torch.device("cuda" if torch.cuda.is_available() else "cpu")


def etat_modeles():
    """Indique quels modèles entraînés sont présents sur le disque."""
    return {"classifieur": os.path.exists(CHEMIN_CLASSIFIEUR), "detecteur": os.path.exists(CHEMIN_DETECTEUR)}


def info_modele(nom):
    """
    Informations de traçabilité d'un modèle ('classifieur' ou 'detecteur') : une empreinte courte
    (SHA-256 du fichier de poids) qui permet de savoir EXACTEMENT quel modèle a produit un rapport.
    """
    chemin = CHEMIN_CLASSIFIEUR if nom == "classifieur" else CHEMIN_DETECTEUR
    if not os.path.exists(chemin):
        return {"empreinte": ""}
    h = hashlib.sha256()
    with open(chemin, "rb") as f:
        for bloc in iter(lambda: f.read(1 << 20), b""):
            h.update(bloc)
    return {"empreinte": h.hexdigest()[:12]}


def charger_classifieur():
    """Renvoie (modèle, checkpoint). Le checkpoint contient le nom, la taille d'entrée et le seuil."""
    return charger_modele(CHEMIN_CLASSIFIEUR, APPAREIL)


def charger_detecteur():
    from ultralytics import YOLO
    return YOLO(CHEMIN_DETECTEUR)


def evaluer_qualite(image_pil, type_image, langue="fr"):
    """Contrôle de qualité d'une image (flou, luminosité, contraste, résolution), avec les seuils calibrés si disponibles."""
    return Q.evaluer_qualite(image_pil, type_image, Q.charger_referentiel(CHEMIN_REFERENTIEL), langue)


def analyser_frottis(image_pil, detecteur, confiance=0.25, nom=None):
    """Détection sur UN frottis : image annotée, comptage, parasitémie, qualité de l'image."""
    image = image_pil.convert("RGB")
    res = predire_frottis(detecteur, image, conf=confiance)
    res["nom"] = nom or "image"
    res["taille"] = image.size
    res["qualite"] = evaluer_qualite(image, "frottis")
    return res


def analyser_cellule(image_pil, modele, ck):
    """Classification d'une cellule + Grad-CAM + qualité. Renvoie un dictionnaire de résultats."""
    taille, seuil = ck["taille"], ck.get("seuil", 0.5)
    tenseur = preparer_image(image_pil, taille)
    cam, proba = calculer_gradcam(modele, ck["nom"], tenseur, APPAREIL)
    base = denormaliser(tenseur)
    return {
        "proba": proba, "seuil": seuil, "suspecte": proba >= seuil, "nom_modele": ck["nom"],
        "originale": (base * 255).astype(np.uint8),
        "gradcam": superposer_heatmap(base, cam),
        "qualite": evaluer_qualite(image_pil.convert("RGB"), "cellule"),
    }


# ----------------------------------------------------------------------------------------
# Plusieurs images pour un même patient : résultats cumulés
# ----------------------------------------------------------------------------------------
def intervalle_wilson(k, n, z=1.96):
    """
    Intervalle de confiance à 95 % d'une proportion k/n (méthode de Wilson). Il dit à quel point la parasitémie
    estimée est INCERTAINE : peu de cellules comptées = intervalle large.
    """
    if n <= 0:
        return 0.0, 0.0
    p = k / n
    denom = 1 + z * z / n
    centre = (p + z * z / (2 * n)) / denom
    marge = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / denom
    return max(0.0, centre - marge), min(1.0, centre + marge)


def agreger(analyses):
    """
    Cumule les résultats de plusieurs images d'un même patient (plusieurs champs du frottis).
    Parasitémie cumulée = total des cellules parasitées / total des cellules détectées (et non la moyenne des
    pourcentages par image : une image avec peu de cellules ne doit pas peser autant qu'une image riche).
    """
    n_p = sum(a["n_parasitees"] for a in analyses)
    n_s = sum(a["n_saines"] for a in analyses)
    total = n_p + n_s
    bas, haut = intervalle_wilson(n_p, total)
    par_image = [a["parasitemie"] for a in analyses]
    return {
        "images": analyses, "n_images": len(analyses), "n_parasitees": n_p, "n_saines": n_s, "total": total,
        "parasitemie": 100.0 * n_p / total if total else 0.0,
        "ic_bas": 100 * bas, "ic_haut": 100 * haut,
        "parasitemie_min": min(par_image) if par_image else 0.0, "parasitemie_max": max(par_image) if par_image else 0.0,
        "n_images_attention": sum(1 for a in analyses if a["qualite"].get("niveau") == "attention" or a["qualite"].get("codes")),
    }


# ----------------------------------------------------------------------------------------
# Décision au niveau du PATIENT : dépistage positif / négatif / non concluant
# ----------------------------------------------------------------------------------------
# Valeurs INDICATIVES utilisées tant que la règle n'a pas été calibrée (notebook 4, cellule « règle de décision »).
REGLE_PAR_DEFAUT = {"confiance": 0.25, "min_parasitees": 2, "min_cellules": 300, "calibree": False}


def charger_regle():
    """Règle de décision calibrée (resultats/regle_decision.json) ou, à défaut, valeurs indicatives."""
    try:
        with open(CHEMIN_REGLE) as f:
            regle = {**REGLE_PAR_DEFAUT, **json.load(f)}
        regle["calibree"] = True
        return regle
    except Exception:
        return dict(REGLE_PAR_DEFAUT)


def decider(agregat, regle=None, confiance=None):
    """
    Décide du résultat de DÉPISTAGE du patient à partir des images cumulées. Trois issues :
      - positif        : au moins 'min_parasitees' cellules parasitées détectées ;
      - négatif        : aucune cellule parasitée ET assez de cellules analysées ('min_cellules') ET images de qualité ;
      - non concluant  : aucune cellule détectée, trop peu de cellules, détections sous le minimum (cas douteux),
                         ou toutes les images de mauvaise qualité (un négatif ne serait pas fiable).
    Les paramètres viennent de la règle calibrée sur la validation (notebook 4). Ce n'est PAS un diagnostic médical.
    """
    regle = regle or charger_regle()
    p, n, k_img = agregat["n_parasitees"], agregat["total"], agregat["n_images"]
    kmin, minc = regle["min_parasitees"], regle["min_cellules"]
    toutes_mauvaises = agregat["n_images_attention"] >= k_img and k_img > 0
    raison = None
    if n == 0:
        statut, raison = "non_concluant", "aucune"
    elif p >= kmin:
        statut = "positif"
    elif p > 0:
        statut, raison = "non_concluant", "det"
    elif toutes_mauvaises:
        statut, raison = "non_concluant", "qualite"
    elif n < minc:
        statut, raison = "non_concluant", "peu"
    else:
        statut = "negatif"
    return {
        "statut": statut, "raison": raison, "regle": regle, "min_parasitees": kmin, "min_cellules": minc,
        "borne_haute": 300.0 / n if (n > 0 and p == 0) else None,        # « règle des trois » : ~3/n au seuil de 95 %
        "qualite_a_verifier": agregat["n_images_attention"] > 0,
        "hors_calibration": bool(regle.get("calibree") and confiance is not None and abs(confiance - regle["confiance"]) > 1e-9),
        "confiance_utilisee": confiance,
    }


def zip_images_annotees(analyses):
    """Archive ZIP (octets) contenant toutes les images annotées."""
    tampon = io.BytesIO()
    with zipfile.ZipFile(tampon, "w", zipfile.ZIP_DEFLATED) as z:
        for i, a in enumerate(analyses, 1):
            base = os.path.splitext(os.path.basename(a["nom"]))[0] or f"image{i}"
            z.writestr(f"{i:02d}_{base}_annote.png", image_vers_octets(a["image_annotee"]))
    return tampon.getvalue()


# ----------------------------------------------------------------------------------------
# Suivi d'un patient dans le temps : fiches de suivi (petits fichiers JSON, SANS images)
# ----------------------------------------------------------------------------------------
TYPE_FICHE = "fiche_suivi_parasitemie"
VERSION_FICHE = 1


def creer_fiche_suivi(agregat, patient, confiance, empreinte="", decision=None):
    """
    Fiche de suivi : résumé chiffré d'une analyse, à conserver pour la comparer plus tard à une analyse ultérieure.
    Elle ne contient AUCUNE image, ni les notes cliniques. Conseil : utiliser un identifiant plutôt que le nom du patient.
    """
    p = patient or {}
    return {
        "type": TYPE_FICHE, "version": VERSION_FICHE,
        "date_analyse": datetime.datetime.now().isoformat(timespec="seconds"),
        "patient": {"id": p.get("nom", ""), "age": p.get("age", ""), "sexe": p.get("sexe", ""),
                    "date_prelevement": p.get("date_prelevement", "")},
        "n_images": agregat["n_images"], "n_cellules": agregat["total"],
        "n_parasitees": agregat["n_parasitees"], "n_saines": agregat["n_saines"],
        "parasitemie": round(agregat["parasitemie"], 4),
        "ic95": [round(agregat["ic_bas"], 4), round(agregat["ic_haut"], 4)],
        "seuil_confiance": confiance, "empreinte_modele": empreinte,
        "images_a_verifier": agregat["n_images_attention"],
        "statut": decision["statut"] if decision else "",
    }


def fiche_vers_json(fiche):
    return json.dumps(fiche, indent=1, ensure_ascii=False).encode("utf-8")


def lire_fiche(contenu):
    """Lit et VALIDE une fiche de suivi (octets ou texte). Lève ValueError avec un message clair si elle est invalide."""
    if len(contenu) > 200_000:
        raise ValueError("fichier trop volumineux pour une fiche de suivi")
    try:
        fiche = json.loads(contenu.decode("utf-8") if isinstance(contenu, bytes) else contenu)
    except Exception:
        raise ValueError("fichier illisible (ce n'est pas un JSON valide)")
    if not isinstance(fiche, dict) or fiche.get("type") != TYPE_FICHE:
        raise ValueError("ce fichier n'est pas une fiche de suivi de cette application")
    if fiche.get("version") != VERSION_FICHE:
        raise ValueError(f"version de fiche non prise en charge ({fiche.get('version')})")
    for cle in ("n_parasitees", "n_saines", "parasitemie", "ic95", "date_analyse"):
        if cle not in fiche:
            raise ValueError(f"champ manquant : {cle}")
    if not (isinstance(fiche["ic95"], list) and len(fiche["ic95"]) == 2):
        raise ValueError("champ ic95 invalide")
    return fiche


def _date_fiche(fiche):
    """Date servant à ordonner les fiches : date du prélèvement (jj/mm/aaaa) si valide, sinon date de l'analyse."""
    texte = str(fiche.get("patient", {}).get("date_prelevement", "")).strip()
    try:
        return datetime.datetime.strptime(texte, "%d/%m/%Y"), "prelevement"
    except ValueError:
        return datetime.datetime.fromisoformat(fiche["date_analyse"]), "analyse"


def comparer_fiches(fiches):
    """
    Compare des analyses successives. Renvoie les lignes triées par date, les variations entre analyses consécutives
    et des alertes (codes). Une variation n'est dite 'nette' que si les intervalles de confiance NE se chevauchent PAS.
    """
    lignes = []
    for f in fiches:
        date, source = _date_fiche(f)
        lignes.append({"date": date, "date_source": source, "parasitemie": f["parasitemie"],
                       "ic_bas": f["ic95"][0], "ic_haut": f["ic95"][1], "n_cellules": f.get("n_cellules", 0),
                       "n_images": f.get("n_images", 1), "patient_id": f.get("patient", {}).get("id", ""),
                       "seuil": f.get("seuil_confiance"), "empreinte": f.get("empreinte_modele", ""),
                       "a_verifier": f.get("images_a_verifier", 0), "statut": f.get("statut", "")})
    lignes.sort(key=lambda l: l["date"])

    transitions = []
    for a, b in zip(lignes[:-1], lignes[1:]):
        delta = b["parasitemie"] - a["parasitemie"]
        chevauche = not (a["ic_haut"] < b["ic_bas"] or b["ic_haut"] < a["ic_bas"])
        tendance = "stable" if chevauche else ("baisse" if delta < 0 else "hausse")
        transitions.append({"de": a["date"], "vers": b["date"], "p_avant": a["parasitemie"], "p_apres": b["parasitemie"],
                            "delta": delta, "chevauchement": chevauche, "tendance": tendance})

    alertes = []
    ids = {l["patient_id"].strip().lower() for l in lignes if str(l["patient_id"]).strip()}
    if len(ids) > 1:
        alertes.append("patients_differents")
    if len({l["empreinte"] for l in lignes if l["empreinte"]}) > 1:
        alertes.append("modeles_differents")
    if len({l["seuil"] for l in lignes if l["seuil"] is not None}) > 1:
        alertes.append("seuils_differents")
    if any(l["a_verifier"] for l in lignes):
        alertes.append("qualite")
    if any(l["date_source"] == "analyse" for l in lignes):
        alertes.append("dates_analyse")
    return {"lignes": lignes, "transitions": transitions, "alertes": alertes}


def lister_exemples(sous_dossier):
    """Liste les images d'exemple créées par les notebooks 3 et 4 (dans resultats/)."""
    dossier = os.path.join(DOSSIER_RESULTATS, sous_dossier)
    if not os.path.isdir(dossier):
        return {}
    return {f: os.path.join(dossier, f) for f in sorted(os.listdir(dossier))
            if f.lower().endswith((".png", ".jpg", ".jpeg"))}


def image_vers_octets(tableau_rgb):
    """Convertit un tableau numpy RGB en octets PNG (pour le bouton de téléchargement)."""
    tampon = io.BytesIO()
    Image.fromarray(tableau_rgb).save(tampon, format="PNG")
    return tampon.getvalue()
