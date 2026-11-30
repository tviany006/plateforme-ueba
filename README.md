# Plateforme — Analyse comportementale pour la détection des menaces internes

Version en ligne de la plateforme du mémoire (CERT r4.2). Elle lit uniquement les résultats figés de `results/` ; aucun modèle n'est entraîné ici.

Lancement local :

```
pip install -r requirements.txt
streamlit run app/streamlit_app.py
```

Données : CERT Insider Threat Test Dataset r4.2 (Carnegie Mellon University, Software Engineering Institute). Seuls les résultats agrégés, la liste officielle des initiés et le fichier psychométrique sont inclus ; les journaux bruts ne le sont pas.
