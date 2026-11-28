"""
Garde-fous du cahier des charges, verrouillés par des tests :
  1. ZÉRO authentification et ZÉRO API dans le code de l'application ;
  2. ZÉRO appel réseau à l'exécution : le test SIMULE un ordinateur sans internet (toute tentative de connexion est interceptée
     et comptée) et vérifie qu'il y en a zéro. Cela prouve que l'application n'a pas besoin d'internet et n'envoie rien
     à l'extérieur ; avec le Wi-Fi activé, elle se comporte de façon identique.
"""
import os
import re
import socket

import numpy as np
from PIL import Image

RACINE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def fichiers_python(*dossiers):
    for dossier in dossiers:
        for racine, _, fichiers in os.walk(os.path.join(RACINE, dossier)):
            for f in fichiers:
                if f.endswith(".py"):
                    yield os.path.join(racine, f)


def test_aucune_authentification_ni_api_dans_le_code():
    interdit = re.compile(r"\b(fastapi|flask|uvicorn|starlette|django|aiohttp|bottle)\b|authenticat|authentif|"
                          r"\bjwt\b|oauth|\bpassword\b|mot_de_passe|\bapi[_-]?key\b|session_state\[[\"']utilisateur|st\.login", re.I)
    fautes = []
    for chemin in fichiers_python("src", "application"):
        for i, ligne in enumerate(open(chemin, encoding="utf-8"), 1):
            if interdit.search(ligne) and not ligne.lstrip().startswith("#"):
                fautes.append(f"{os.path.relpath(chemin, RACINE)}:{i}: {ligne.strip()[:90]}")
    assert not fautes, "authentification ou API détectée :\n" + "\n".join(fautes)


def test_aucun_fichier_d_authentification_ou_d_api():
    for interdit in ("api.py", "securite.py", "audit.py", "config.py"):
        assert not os.path.exists(os.path.join(RACINE, "application", interdit)), interdit
    exigences = open(os.path.join(RACINE, "requirements.txt")).read().lower()
    assert not re.search(r"fastapi|flask|uvicorn|django", exigences)


def test_aucune_bibliotheque_reseau_dans_l_application():
    reseau = re.compile(r"^\s*(import|from)\s+(requests|urllib|http\.client|httpx|socket|ftplib|smtplib|websocket)", re.M)
    for chemin in fichiers_python("application", "src"):
        assert not reseau.search(open(chemin, encoding="utf-8").read()), os.path.relpath(chemin, RACINE)


def test_seul_le_telechargement_du_dataset_utilise_kagglehub():
    for chemin in fichiers_python("application", "src"):
        contenu = open(chemin, encoding="utf-8").read()
        if "kagglehub" in contenu:
            assert chemin.endswith(os.path.join("src", "donnees.py")), chemin
    donnees = open(os.path.join(RACINE, "src", "donnees.py"), encoding="utf-8").read()
    assert "def telecharger_nih" in donnees and donnees.count("import kagglehub") == 1


def test_parcours_complet_sans_aucune_connexion(monkeypatch, tmp_path):
    tentatives = []
    local = {"127.0.0.1", "localhost", "::1", "", "::", "0.0.0.0"}

    def garde(*a, **k):
        tentatives.append(a)
        raise OSError("réseau interdit (test hors ligne)")

    vrai_gai, vrai_connect = socket.getaddrinfo, socket.socket.connect
    monkeypatch.setattr(socket, "getaddrinfo", lambda h, *a, **k: garde(h) if str(h) not in local else vrai_gai(h, *a, **k))
    monkeypatch.setattr(socket.socket, "connect", lambda self, addr: garde(addr) if str(addr[0] if isinstance(addr, tuple) else addr) not in local
                        else vrai_connect(self, addr))
    monkeypatch.setattr(socket, "create_connection", garde)

    from application import logique as L, rapport_pdf as R, validation
    from conftest import FauxDetecteur
    from src import bilan, jeu_test
    assert os.environ.get("YOLO_OFFLINE") == "1" and os.environ.get("GRADIO_ANALYTICS_ENABLED") == "False"

    jeu = str(tmp_path / "jeu")
    jeu_test.generer_jeu_test(jeu)
    assert all(r["attendu_ok"] for r in jeu_test.verifier_jeu_test(jeu))
    analyses = []
    for nom in ("frottis_1.png", "frottis_2.png"):
        with open(os.path.join(jeu, "frottis_normaux", nom), "rb") as f:
            image = validation.ouvrir_image(f.read(), nom)
        analyses.append(L.analyser_frottis(image, FauxDetecteur(3, 57), 0.25, nom))
    ag = L.agreger(analyses)
    decision = L.decider(ag, L.charger_regle(), 0.25)
    for langue in ("fr", "en"):
        assert R.rapport_frottis_pdf(ag, 0.25, {"nom": "P"}, {}, langue, decision)[:5] == b"%PDF-"
        assert R.rapport_frottis_texte(ag, 0.25, None, langue, decision)
    comp = L.comparer_fiches([L.creer_fiche_suivi(ag, {"nom": "P", "date_prelevement": "01/11/2026"}, 0.25, "x", decision),
                              L.creer_fiche_suivi(ag, {"nom": "P", "date_prelevement": "08/11/2026"}, 0.25, "x", decision)])
    assert R.rapport_suivi_pdf(comp, "fr")[:5] == b"%PDF-"
    bilan.afficher_bilan("test", {"ok": True})
    assert tentatives == [], f"tentatives de connexion détectées : {tentatives}"
