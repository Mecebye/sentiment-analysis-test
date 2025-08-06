# Analyse de Sentiments – Projet de Classification Automatique d’Avis

Ce projet met en œuvre un pipeline complet de Machine Learning pour analyser des critiques de films issues d’IMDb, et prédire leur **polarité** (positive ou négative) à partir du **texte brut**.

---

## Contenu du dépôt

| Fichier                        | Description                                                                 |
|-------------------------------|-----------------------------------------------------------------------------|
| `sentiment_analysis.ipynb`    | Notebook principal contenant l’intégralité du pipeline d’analyse            |
| `data/imdb_reviews.csv`       | Jeu de données IMDb avec critiques et sentiments associés                   |

---

## Prérequis

- **Python** ≥ 3.8  
- **Jupyter Notebook** ou **JupyterLab**  
- Bibliothèques Python à installer :

```bash
pip install pandas numpy scikit-learn nltk matplotlib wordcloud
```

*Remarque : Le notebook télécharge automatiquement certaines ressources NLTK (stopwords et WordNet). Assurez-vous d’avoir une connexion internet lors de la première exécution.*

---

## Jeu de données

Le fichier `data/imdb_reviews.csv` contient deux colonnes :

- `review` : texte de la critique de film  
- `sentiment` : étiquette textuelle (“positive” ou “negative”)  

Le notebook convertit ces étiquettes en valeurs numériques :
- `1` pour les avis positifs  
- `-1` pour les avis négatifs (`sentiment_numeric`)

---

## Étapes du pipeline (dans le notebook)

1. **Import des bibliothèques**
2. **Chargement des données**
3. **Prétraitement du texte** :
   - Conversion en minuscules
   - Suppression des balises HTML
   - Nettoyage des caractères non alphabétiques
   - Suppression des stopwords
   - Lemmatisation
4. **Vectorisation TF-IDF**
5. **Séparation des données** (80 % entraînement / 20 % test)
6. **Entraînement du modèle** :
   - SVM linéaire
   - Recherche de paramètres via `GridSearchCV`
7. **Évaluation des performances** :
   - Accuracy
   - Rapport de classification
8. **Visualisation** :
   - Nuages de mots (positif / négatif)
   - Tableau comparatif des sentiments prédits vs réels

---

## Sauvegarde et réutilisation du modèle

Pour sauvegarder le modèle entraîné et le vectoriseur TF-IDF :

```python
import joblib
joblib.dump(best_model, 'sentiment_model.joblib')
joblib.dump(vectorizer, 'tfidf_vectorizer.joblib')
```

Pour les recharger ensuite :

```python
model = joblib.load('sentiment_model.joblib')
vectorizer = joblib.load('tfidf_vectorizer.joblib')
```

---

## Remarques & pistes d’amélioration

- **Performance actuelle** : ~88 % d’accuracy sur le jeu IMDb (satisfaisant pour un modèle simple).
- **Limites** : certaines critiques mélangent positif et négatif, ce qui rend la classification difficile.
- **Améliorations possibles** :
  - Tester d’autres modèles (Régression Logistique, Naive Bayes…)
  - Raffiner la vectorisation TF-IDF (n-grammes, gestion des négations…)
  - Utiliser des modèles pré-entraînés comme BERT pour une meilleure compréhension contextuelle.


---

**Auteur** : *Projet réalisé dans le cadre d’un test technique en data science créée par MESKI Amal*  
**Date** : 06 Août 2025