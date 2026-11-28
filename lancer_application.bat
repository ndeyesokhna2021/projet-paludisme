@echo off
rem Lance l'application (interface Streamlit) sous Windows. Aucune connexion internet necessaire.
cd /d "%~dp0"
set DOSSIER_MODELES=%CD%\modeles
set DOSSIER_RESULTATS=%CD%\resultats
set YOLO_OFFLINE=1
set GRADIO_ANALYTICS_ENABLED=False
python verifier_installation.py
if errorlevel 1 (
  echo Corrigez les points signales ci-dessus, puis relancez.
  pause
  exit /b 1
)
streamlit run application/app_streamlit.py --browser.gatherUsageStats false
pause
