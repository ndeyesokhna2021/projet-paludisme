"""
textes.py  —  Tous les textes des rapports, en FRANÇAIS et en ANGLAIS.

Utilisation :  t("en", "sec_resultat")   ou   t("fr", "note_cumul", k=3, n=240, lo=1.2, hi=3.4)
Pour ajouter une langue : ajouter un nouveau dictionnaire dans TEXTES avec exactement les mêmes clés.
"""

LANGUES = {"fr": "Français", "en": "English"}

TEXTES = {
    "fr": {
        "titre_court": "Aide au dépistage du paludisme — Rapport d'analyse",
        "rapport_no": "Rapport n°",
        "page": "Page",
        "pied": "Document généré automatiquement — outil d'aide à la décision, à valider par un professionnel de santé.",
        "non_renseigne": "Non renseigné",
        "format_date": "%d/%m/%Y à %H:%M",
        "format_jour": "%d/%m/%Y",
        # ---- patient ----
        "sec_patient": "Informations du patient",
        "f_nom": "Nom / identifiant du patient", "f_age": "Âge", "f_sexe": "Sexe", "f_date": "Date du prélèvement",
        "f_medecin": "Médecin / structure d'origine", "f_notes": "Contexte clinique / symptômes / notes",
        # ---- titres ----
        "titre_frottis": "Rapport d'analyse d'un frottis sanguin",
        "sous_frottis": "Détection automatique des cellules parasitées et estimation de la parasitémie",
        "titre_cellule": "Rapport d'analyse d'une cellule sanguine",
        "sous_cellule": "Classification automatique (saine / parasitée) avec carte d'explication Grad-CAM",
        "titre_suivi": "Rapport de suivi de la parasitémie",
        "sous_suivi": "Comparaison d'analyses successives (estimations automatiques)",
        # ---- résultat ----
        "sec_resultat": "Résultat de l'analyse automatique",
        "k_cellules": "Cellules détectées", "k_para": "Parasitées", "k_saines": "Saines",
        "k_parasitemie": "Parasitémie estimée", "k_proba": "Probabilité de parasitisme",
        "k_seuil": "Seuil de décision", "k_verdict": "Verdict du modèle",
        "v_suspecte": "Suspecte", "v_saine": "Probablement saine",
        "verdict_aucune": "<b>Aucune cellule détectée.</b> L'image n'est peut-être pas un frottis exploitable (qualité, "
                          "grossissement, mise au point) : l'analyse automatique n'est pas concluante.",
        "verdict_zero": "<b>Aucune cellule parasitée détectée</b> à ce seuil de confiance. Ce résultat n'exclut pas une "
                        "infection (parasites rares, images insuffisantes, limites du modèle) : une lecture par un "
                        "microscopiste reste nécessaire.",
        "verdict_susp": "<b>{n} cellule(s) suspecte(s) détectée(s)</b> sur {total} cellules analysées. "
                        "Résultat à confirmer par un microscopiste avant toute conclusion.",
        "verdict_cell_susp": "<b>Cellule suspecte (parasitée).</b> La probabilité estimée dépasse le seuil de décision. "
                             "Résultat à confirmer par un microscopiste.",
        "verdict_cell_saine": "<b>Cellule probablement saine.</b> La probabilité estimée est inférieure au seuil de décision. "
                              "Ce résultat concerne une seule cellule et n'exclut pas une infection.",
        "note_formule": "Parasitémie estimée = cellules parasitées / (cellules parasitées + cellules saines détectées) × 100. "
                        "Elle dépend de la qualité de la détection automatique et du nombre de champs analysés.",
        "note_cumul": "Résultat cumulé sur {k} image(s) : {n} cellules détectées. Intervalle de confiance à 95 % de la "
                      "parasitémie : {lo:.2f} à {hi:.2f} % (moins il y a de cellules, plus l'estimation est incertaine).",
        "th_image": "Image", "th_cellules": "Cellules", "th_para": "Parasitées", "th_parasitemie": "Parasitémie",
        "th_qualite": "Qualité", "q_ok": "Correcte", "q_verif": "À vérifier",
        "leg_annot": "Image annotée par le système : rouge = cellule parasitée (avec son score), vert = cellule saine.",
        "leg_cellule": "Cellule analysée", "leg_gradcam": "Grad-CAM : les zones rouges ont le plus influencé la décision",
        # ---- qualité ----
        "sec_qualite": "Qualité des images",
        "q_aucun": "Aucun problème de qualité détecté par le contrôle automatique.",
        "q_intro": "Le contrôle automatique a signalé des points d'attention ; les résultats correspondants sont à "
                   "interpréter avec prudence :",
        "q_indicatifs": "Seuils de qualité indicatifs (non calibrés sur des images locales).",
        "q_calibres": "Seuils de qualité calibrés sur des images d'entraînement.",
        # ---- traçabilité ----
        "sec_trace": "Traçabilité de l'analyse",
        "r_numero": "Rapport n°", "r_genere": "Généré le", "r_image": "Image analysée", "r_images": "Images analysées",
        "r_taille": "Taille de l'image", "r_pixels": "pixels",
        "r_modele_det": "Modèle de détection", "r_modele_det_val": "YOLOv8 (réseau de neurones, transfert d'apprentissage)",
        "r_empreinte": "Empreinte du modèle", "r_seuil_conf": "Seuil de confiance",
        "r_donnees": "Données d'entraînement", "r_donnees_bbbc": "BBBC041 (frottis de P. vivax annotés), usage académique",
        "r_modele_clf": "Modèle de classification", "r_clf_val": "{nom} (réseau de neurones convolutif)",
        "r_seuil_dec": "Seuil de décision", "r_seuil_dec_val": "{seuil:.2f} (choisi sur le jeu de validation pour favoriser le rappel)",
        "r_donnees_nih": "NIH Malaria Cell Images, usage académique", "r_image_defaut": "image téléversée",
        # ---- limites ----
        "sec_limites": "Limites et avertissement",
        "avertissement": "Ce document est généré automatiquement par un outil d'aide à la décision développé dans un cadre "
                         "académique. Il ne constitue <b>ni un diagnostic, ni une prescription</b>, et n'a fait l'objet d'aucune "
                         "validation clinique. Tout résultat doit être confirmé par un professionnel de santé qualifié "
                         "(examen microscopique, contexte clinique, examens complémentaires si nécessaire). La gravité d'un "
                         "paludisme dépend du tableau clinique et ne se déduit pas de ce seul document : en cas de doute ou de "
                         "signes inquiétants, suivre sans délai les protocoles médicaux en vigueur. Le modèle de détection a été entraîné sur des "
                         "frottis de P. vivax : la détection d'autres espèces peut être moins fiable.",
        # ---- validation ----
        "sec_validation": "Validation et orientation (à compléter par le professionnel de santé)",
        "v_concl": "Conclusion du microscopiste / du médecin", "v_exam": "Examens complémentaires demandés",
        "v_orient": "Orientation / transfert vers (structure, service)", "v_obs": "Observations pour le confrère",
        "v_sign": "Nom, qualité, date, signature et cachet",
        # ---- rapports texte ----
        "txt_titre_frottis": "RAPPORT D'ANALYSE — FROTTIS SANGUIN", "txt_titre_cellule": "RAPPORT D'ANALYSE — CELLULE ISOLÉE",
        "txt_non_diag": "(Outil d'aide à la décision : ne constitue pas un diagnostic)",
        "txt_date": "Date", "txt_image": "Image", "txt_images": "Images analysées", "txt_notes": "Notes",
        "txt_seuil_conf": "Seuil de confiance", "txt_cellules": "Cellules détectées", "txt_para": "Parasitées",
        "txt_saines": "Saines", "txt_parasitemie": "Parasitémie estimée", "txt_ic": "Intervalle de confiance à 95 %",
        "txt_par_image": "Détail par image", "txt_a_confirmer": "À confirmer par un microscopiste avant toute conclusion.",
        "txt_modele": "Modèle", "txt_proba": "Probabilité de parasitisme", "txt_seuil_dec": "Seuil de décision",
        "txt_verdict": "Verdict", "txt_susp": "cellule suspecte (parasitée)", "txt_saine": "cellule probablement saine",
        "txt_qualite": "Qualité d'image à vérifier",
        # ---- suivi ----
        "s_th_date": "Date", "s_th_source": "Source de la date", "s_th_parasitemie": "Parasitémie (%)",
        "s_th_ic": "IC à 95 % (%)", "s_th_cellules": "Cellules", "s_th_images": "Images",
        "s_src_prelevement": "prélèvement", "s_src_analyse": "analyse",
        "s_patient": "Patient (identifiant)", "s_trans_titre": "Évolution entre analyses successives",
        "s_stable": "Du {d1} au {d2} : parasitémie de {p1:.2f} % à {p2:.2f} %. Pas de différence nette : les intervalles de "
                    "confiance se chevauchent (la variation peut s'expliquer par l'échantillonnage des cellules).",
        "s_baisse": "Du {d1} au {d2} : parasitémie de {p1:.2f} % à {p2:.2f} %. Diminution apparente (les intervalles de "
                    "confiance ne se chevauchent pas).",
        "s_hausse": "Du {d1} au {d2} : parasitémie de {p1:.2f} % à {p2:.2f} %. Augmentation apparente (les intervalles de "
                    "confiance ne se chevauchent pas).",
        "s_une_seule": "Une seule analyse fournie : au moins deux sont nécessaires pour une comparaison.",
        "s_prudence": "Ces comparaisons portent sur des estimations automatiques. Elles dépendent du nombre de cellules "
                      "comptées, de la qualité des images et du modèle utilisé. Leur interprétation clinique revient au médecin.",
        "s_alertes": "Points d'attention",
        "a_patients_differents": "Les fiches ne portent pas toutes le même identifiant de patient : vérifiez qu'elles concernent bien la même personne.",
        "a_modeles_differents": "Les analyses n'ont pas été produites par le même modèle : la comparaison est moins fiable.",
        "a_seuils_differents": "Les seuils de confiance utilisés diffèrent d'une analyse à l'autre.",
        "a_qualite": "Certaines analyses comportent des images signalées comme de qualité à vérifier.",
        "a_dates_analyse": "Certaines fiches n'ont pas de date de prélèvement valide : la date de l'analyse est utilisée pour l'ordre.",
        "s_graph_titre": "Parasitémie estimée au cours du temps", "s_graph_y": "Parasitémie (%)",
        "s_graph_legende": "barres verticales = intervalle de confiance à 95 %",
    },
    "en": {
        "titre_court": "Malaria screening aid — Analysis report",
        "rapport_no": "Report no.",
        "page": "Page",
        "pied": "Automatically generated document — decision-support tool, to be validated by a healthcare professional.",
        "non_renseigne": "Not provided",
        "format_date": "%Y-%m-%d %H:%M",
        "format_jour": "%Y-%m-%d",
        "sec_patient": "Patient information",
        "f_nom": "Patient name / identifier", "f_age": "Age", "f_sexe": "Sex", "f_date": "Sample collection date",
        "f_medecin": "Referring physician / facility", "f_notes": "Clinical context / symptoms / notes",
        "titre_frottis": "Blood smear analysis report",
        "sous_frottis": "Automatic detection of parasitized cells and parasitemia estimate",
        "titre_cellule": "Blood cell analysis report",
        "sous_cellule": "Automatic classification (healthy / parasitized) with Grad-CAM explanation map",
        "titre_suivi": "Parasitemia follow-up report",
        "sous_suivi": "Comparison of successive analyses (automatic estimates)",
        "sec_resultat": "Automatic analysis result",
        "k_cellules": "Cells detected", "k_para": "Parasitized", "k_saines": "Healthy",
        "k_parasitemie": "Estimated parasitemia", "k_proba": "Probability of infection",
        "k_seuil": "Decision threshold", "k_verdict": "Model verdict",
        "v_suspecte": "Suspicious", "v_saine": "Probably healthy",
        "verdict_aucune": "<b>No cell detected.</b> The image may not be a usable blood smear (quality, magnification, "
                          "focus): the automatic analysis is inconclusive.",
        "verdict_zero": "<b>No parasitized cell detected</b> at this confidence threshold. This does not rule out an "
                        "infection (rare parasites, insufficient images, model limitations): reading by a microscopist "
                        "is still required.",
        "verdict_susp": "<b>{n} suspicious cell(s) detected</b> out of {total} cells analyzed. "
                        "Result to be confirmed by a microscopist before any conclusion.",
        "verdict_cell_susp": "<b>Suspicious (parasitized) cell.</b> The estimated probability exceeds the decision threshold. "
                             "Result to be confirmed by a microscopist.",
        "verdict_cell_saine": "<b>Probably healthy cell.</b> The estimated probability is below the decision threshold. "
                              "This result concerns a single cell and does not rule out an infection.",
        "note_formule": "Estimated parasitemia = parasitized cells / (parasitized + healthy cells detected) × 100. "
                        "It depends on the quality of the automatic detection and on the number of fields analyzed.",
        "note_cumul": "Pooled result over {k} image(s): {n} cells detected. 95% confidence interval of the parasitemia: "
                      "{lo:.2f} to {hi:.2f} % (the fewer cells counted, the more uncertain the estimate).",
        "th_image": "Image", "th_cellules": "Cells", "th_para": "Parasitized", "th_parasitemie": "Parasitemia",
        "th_qualite": "Quality", "q_ok": "Acceptable", "q_verif": "To check",
        "leg_annot": "Image annotated by the system: red = parasitized cell (with its score), green = healthy cell.",
        "leg_cellule": "Analyzed cell", "leg_gradcam": "Grad-CAM: red areas influenced the decision the most",
        "sec_qualite": "Image quality",
        "q_aucun": "No quality issue detected by the automatic check.",
        "q_intro": "The automatic check flagged points of attention; the corresponding results should be "
                   "interpreted with caution:",
        "q_indicatifs": "Indicative quality thresholds (not calibrated on local images).",
        "q_calibres": "Quality thresholds calibrated on training images.",
        "sec_trace": "Analysis traceability",
        "r_numero": "Report no.", "r_genere": "Generated on", "r_image": "Analyzed image", "r_images": "Analyzed images",
        "r_taille": "Image size", "r_pixels": "pixels",
        "r_modele_det": "Detection model", "r_modele_det_val": "YOLOv8 (neural network, transfer learning)",
        "r_empreinte": "Model fingerprint", "r_seuil_conf": "Confidence threshold",
        "r_donnees": "Training data", "r_donnees_bbbc": "BBBC041 (annotated P. vivax smears), academic use",
        "r_modele_clf": "Classification model", "r_clf_val": "{nom} (convolutional neural network)",
        "r_seuil_dec": "Decision threshold", "r_seuil_dec_val": "{seuil:.2f} (chosen on the validation set to favor recall)",
        "r_donnees_nih": "NIH Malaria Cell Images, academic use", "r_image_defaut": "uploaded image",
        "sec_limites": "Limitations and disclaimer",
        "avertissement": "This document is automatically generated by a decision-support tool developed in an academic "
                         "setting. It is <b>neither a diagnosis nor a prescription</b>, and has not undergone any clinical "
                         "validation. Any result must be confirmed by a qualified healthcare professional (microscopic "
                         "examination, clinical context, additional tests if necessary). The severity of malaria depends on "
                         "the clinical picture and cannot be inferred from this document alone: in case of doubt or "
                         "worrying signs, follow the applicable medical protocols without delay. The detection model was trained on "
                         "P. vivax smears: detection of other species may be less reliable.",
        "sec_validation": "Validation and referral (to be completed by the healthcare professional)",
        "v_concl": "Microscopist's / physician's conclusion", "v_exam": "Additional tests requested",
        "v_orient": "Referral / transfer to (facility, department)", "v_obs": "Remarks for the colleague",
        "v_sign": "Name, title, date, signature and stamp",
        "txt_titre_frottis": "ANALYSIS REPORT — BLOOD SMEAR", "txt_titre_cellule": "ANALYSIS REPORT — SINGLE CELL",
        "txt_non_diag": "(Decision-support tool: not a diagnosis)",
        "txt_date": "Date", "txt_image": "Image", "txt_images": "Analyzed images", "txt_notes": "Notes",
        "txt_seuil_conf": "Confidence threshold", "txt_cellules": "Cells detected", "txt_para": "Parasitized",
        "txt_saines": "Healthy", "txt_parasitemie": "Estimated parasitemia", "txt_ic": "95% confidence interval",
        "txt_par_image": "Per-image detail", "txt_a_confirmer": "To be confirmed by a microscopist before any conclusion.",
        "txt_modele": "Model", "txt_proba": "Probability of infection", "txt_seuil_dec": "Decision threshold",
        "txt_verdict": "Verdict", "txt_susp": "suspicious (parasitized) cell", "txt_saine": "probably healthy cell",
        "txt_qualite": "Image quality to check",
        "s_th_date": "Date", "s_th_source": "Date source", "s_th_parasitemie": "Parasitemia (%)",
        "s_th_ic": "95% CI (%)", "s_th_cellules": "Cells", "s_th_images": "Images",
        "s_src_prelevement": "sample collection", "s_src_analyse": "analysis",
        "s_patient": "Patient (identifier)", "s_trans_titre": "Change between successive analyses",
        "s_stable": "From {d1} to {d2}: parasitemia from {p1:.2f} % to {p2:.2f} %. No clear difference: the confidence "
                    "intervals overlap (the change may be explained by cell sampling).",
        "s_baisse": "From {d1} to {d2}: parasitemia from {p1:.2f} % to {p2:.2f} %. Apparent decrease (the confidence "
                    "intervals do not overlap).",
        "s_hausse": "From {d1} to {d2}: parasitemia from {p1:.2f} % to {p2:.2f} %. Apparent increase (the confidence "
                    "intervals do not overlap).",
        "s_une_seule": "Only one analysis provided: at least two are needed for a comparison.",
        "s_prudence": "These comparisons are based on automatic estimates. They depend on the number of cells counted, "
                      "on image quality and on the model used. Their clinical interpretation is up to the physician.",
        "s_alertes": "Points of attention",
        "a_patients_differents": "The sheets do not all carry the same patient identifier: check that they concern the same person.",
        "a_modeles_differents": "The analyses were not produced by the same model: the comparison is less reliable.",
        "a_seuils_differents": "The confidence thresholds used differ between analyses.",
        "a_qualite": "Some analyses include images flagged as needing a quality check.",
        "a_dates_analyse": "Some sheets have no valid sample collection date: the analysis date is used for ordering.",
        "s_graph_titre": "Estimated parasitemia over time", "s_graph_y": "Parasitemia (%)",
        "s_graph_legende": "vertical bars = 95% confidence interval",
    },
}

# ----------------------------------------------------------------------------------------
# Résultat de dépistage du PATIENT (positif / négatif / non concluant) et règle de décision
# ----------------------------------------------------------------------------------------
TEXTES["fr"].update({
    "sec_depistage": "Résultat du dépistage",
    "statut_positif": "DÉPISTAGE POSITIF — paludisme probable",
    "statut_negatif": "DÉPISTAGE NÉGATIF — aucun parasite détecté",
    "statut_non_concluant": "DÉPISTAGE NON CONCLUANT",
    "court_positif": "Positif", "court_negatif": "Négatif", "court_non_concluant": "Non concluant",
    "detail_positif": "{p} cellule(s) parasitée(s) détectée(s) sur {n} cellules analysées ({k} image(s)). Règle de décision : "
                      "au moins {kmin} cellule(s) parasitée(s) détectée(s). À confirmer par un microscopiste ou un test de "
                      "diagnostic avant toute décision médicale.",
    "detail_negatif": "Aucune cellule parasitée détectée sur {n} cellules analysées ({k} image(s)). Avec ce nombre de cellules, "
                      "une parasitémie allant jusqu'à environ {borne:.2f} % ne peut pas être exclue. Ce résultat n'exclut pas "
                      "le paludisme : si les symptômes persistent, un nouvel examen peut être nécessaire (suivre l'avis médical).",
    "detail_nc_aucune": "Aucune cellule n'a pu être détectée : l'image n'est peut-être pas un frottis exploitable.",
    "detail_nc_peu": "Aucune cellule parasitée détectée, mais seulement {n} cellules analysées (minimum retenu pour un résultat "
                     "négatif fiable : {minc}). Ajoutez des images (autres champs du frottis) pour conclure.",
    "detail_nc_det": "{p} cellule(s) suspecte(s) détectée(s), mais moins que le minimum de la règle de décision ({kmin}) : cas "
                     "douteux. Une lecture par un microscopiste est nécessaire.",
    "detail_nc_qualite": "Toutes les images sont signalées comme de qualité à vérifier : un résultat négatif ne serait pas "
                         "fiable. Refaire l'acquisition des images.",
    "note_qualite_positif": "Attention : certaines images sont de qualité à vérifier.",
    "note_hors_calibration": "Le seuil de confiance utilisé ({c:.2f}) diffère de celui de la règle calibrée ({r:.2f}) : la règle "
                             "de décision n'a pas été validée à ce seuil.",
    "r_regle": "Règle de décision",
    "regle_valeur": "Positif si au moins {kmin} cellule(s) parasitée(s) détectée(s) avec une confiance supérieure ou égale à "
                    "{conf:.2f} ; négatif fiable à partir de {minc} cellules analysées ; sinon non concluant.",
    "regle_calibree": " Règle calibrée sur le jeu de validation (niveau image) : rappel {rappel:.0%}, spécificité {spec:.0%}.",
    "regle_indicative": " Valeurs INDICATIVES, non calibrées : exécutez la cellule de calibration du notebook 4.",
    "s_th_statut": "Dépistage",
})
TEXTES["en"].update({
    "sec_depistage": "Screening result",
    "statut_positif": "POSITIVE SCREENING — malaria likely",
    "statut_negatif": "NEGATIVE SCREENING — no parasite detected",
    "statut_non_concluant": "INCONCLUSIVE SCREENING",
    "court_positif": "Positive", "court_negatif": "Negative", "court_non_concluant": "Inconclusive",
    "detail_positif": "{p} parasitized cell(s) detected out of {n} cells analyzed ({k} image(s)). Decision rule: at least "
                      "{kmin} parasitized cell(s) detected. To be confirmed by a microscopist or a diagnostic test before any "
                      "medical decision.",
    "detail_negatif": "No parasitized cell detected among {n} cells analyzed ({k} image(s)). With this number of cells, a "
                      "parasitemia of up to about {borne:.2f} % cannot be ruled out. This result does not rule out malaria: if "
                      "symptoms persist, a repeat examination may be needed (follow medical advice).",
    "detail_nc_aucune": "No cell could be detected: the image may not be a usable blood smear.",
    "detail_nc_peu": "No parasitized cell detected, but only {n} cells analyzed (minimum for a reliable negative result: "
                     "{minc}). Add images (other fields of the smear) to conclude.",
    "detail_nc_det": "{p} suspicious cell(s) detected, but fewer than the decision rule minimum ({kmin}): doubtful case. "
                     "Reading by a microscopist is required.",
    "detail_nc_qualite": "All images are flagged as needing a quality check: a negative result would not be reliable. "
                         "Acquire the images again.",
    "note_qualite_positif": "Warning: some images are flagged as needing a quality check.",
    "note_hors_calibration": "The confidence threshold used ({c:.2f}) differs from that of the calibrated rule ({r:.2f}): the "
                             "decision rule has not been validated at this threshold.",
    "r_regle": "Decision rule",
    "regle_valeur": "Positive if at least {kmin} parasitized cell(s) detected with confidence greater than or equal to "
                    "{conf:.2f}; reliable negative from {minc} cells analyzed; otherwise inconclusive.",
    "regle_calibree": " Rule calibrated on the validation set (image level): recall {rappel:.0%}, specificity {spec:.0%}.",
    "regle_indicative": " INDICATIVE values, not calibrated: run the calibration cell of notebook 4.",
    "s_th_statut": "Screening",
})


def t(langue, cle, **kw):
    """Renvoie le texte 'cle' dans la langue demandée (français par défaut), en remplissant les {champs}."""
    texte = TEXTES.get(langue, TEXTES["fr"])[cle]
    return texte.format(**kw) if kw else texte
