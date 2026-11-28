#!/usr/bin/env bash
# Lance l'application (interface Streamlit) sur Linux / macOS. Aucune connexion internet nécessaire.
cd "$(dirname "$0")" || exit 1
export DOSSIER_MODELES="$PWD/modeles"
export DOSSIER_RESULTATS="$PWD/resultats"
export YOLO_OFFLINE=1
export GRADIO_ANALYTICS_ENABLED=False
python3 verifier_installation.py || { echo "Corrigez les points signalés ci-dessus, puis relancez."; exit 1; }
streamlit run application/app_streamlit.py --browser.gatherUsageStats false
