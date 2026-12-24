# Phish or Legit ? — Streamlit

Démonstration académique du projet de traitement automatique du langage de **Wijdane AARROUB**, Master SDIA, ENSET Mohammedia.

## Démarrer (Windows / PowerShell)

Décompresser le ZIP (ne pas lancer directement depuis l'archive). Ouvrir PowerShell dans le dossier `Phish_or_Legit_Streamlit`.

```powershell
py -3.11 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe -m streamlit run app.py
```

Si Python 3.11 n'est pas installé, utiliser `py -3.12` ou `python`. L'adresse par défaut est **http://localhost:8501**. L'application est liée à l'interface locale par défaut et n'appelle aucun service externe à l'inférence.

Sur macOS/Linux :

```bash
python3 -m venv .venv
.venv/bin/python -m pip install -r requirements.txt
.venv/bin/python -m streamlit run app.py
```

## Ce qui fonctionne

- Analyse en temps réel de messages (en anglais recommandé) par les quatre modèles neuronaux **vraiment entraînés**, graine 42 : MLP et RNN, avec et sans attention. Les quatre NPZ et leur vocabulaire viennent du ZIP original du TP ; NumPy réimplémente l'inférence décrite dans `demo.py` de ce ZIP (sans TensorFlow).
- Affichage des scores, de la décision au seuil fixe 0,50, de la tokenisation et des poids par position. La moyenne uniforme constitue le repère.
- Résultats de l'évaluation des **six variantes**, avec comparaison interne/externe, métriques, effet de l'attention, deux matrices par famille et export CSV.
- Calculateur pédagogique interactif Accuracy / Balanced Accuracy.

Les résultats observés proviennent des tableaux du notebook corrigé, section 12, sur les trois graines 42, 123 et 2026. Le jeu interne contient 3 373 e-mails ; le benchmark externe contient 40 scénarios. Le CSV et l'interface affichent les valeurs arrondies à deux décimales. Les données de l'évaluation ne sont pas recalculées pendant l'inférence.

## Activer le HMM corrigé pour les prédictions en direct

Les paramètres du HMM aligné et ses deux têtes supervisées ne sont pas dans le ZIP original. Son ancien fichier HMM n'est **pas** utilisé : il ne correspond pas au protocole corrigé. Les résultats du HMM sont disponibles dans le tableau de bord indépendamment de l'inférence.

Le notebook **TP_Phish_or_Legit_Export.ipynb** reprend le notebook corrigé et ajoute trois exports NPZ. Pour obtenir les deux variantes HMM :

1. Exécuter entièrement ce notebook (en local ou Colab) avec les dépendances d'entraînement et données de référence indiquées dans le notebook. Le notebook peut télécharger les corpus si leur copie locale est absente. Les sorties historiques conservées ne constituent pas une nouvelle exécution.
2. Après exécution, récupérer les fichiers `modeles/hmm_base_aligne.npz`, `modeles/hmm_tete_alignee_0.npz`, `modeles/hmm_tete_alignee_1.npz`. Les têtes correspondent à la graine 42. Copier ces trois fichiers dans le dossier `modeles/` de l'application, et, si le notebook a été intégralement réentraîné, copier aussi son `config.json` et ses quatre NPZ pour maintenir le même vocabulaire.
3. Redémarrer Streamlit. Les deux variantes deviennent disponibles automatiquement. Aucun entraînement n'est lancé par le serveur.

Le notebook conserve les hyperparamètres et le découpage de référence. L'inférence HMM utilise l'algorithme avant-arrière normalisé, avec le même alphabet réduit à 256 symboles, puis l'agrégation et la tête sigmoid. Cette voie HMM a été testée sur des coefficients synthétiques de contrôle, pas sur les paramètres alignés manquants. Les scores présentés ne prouvent pas une supériorité statistique et ne constituent pas un outil de protection en production. Les poids d'attention ne sont pas des explications causales.

## Vérifications

```powershell
.\.venv\Scripts\python.exe -m unittest discover -s tests -v
```

Les tests vérifient le prétraitement, les vraies sorties neuronales reproduites à la précision affichée dans le notebook, les poids normalisés, la BA et les postérieurs HMM par comparaison avec une énumération exacte sur un petit exemple synthétique.

## Structure

- `app.py` : interface Streamlit.
- `inference.py` : prédictions NumPy hors ligne et métriques.
- `modeles/` : quatre modèles neuronaux et configuration d'origine.
- `data/resultats.json` : résultats corrigés des six modèles.
- `TP_Phish_or_Legit_Export.ipynb` : export facultatif des deux variantes HMM.
- `tests/` : tests reproductibles.

L'application ne stocke pas volontairement les messages sur disque. Elle conserve les prédictions en mémoire de session. Ne pas exposer publiquement le serveur sans authentification et mesures de sécurité adaptées.
