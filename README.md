# 🦠 Analyse de sentiments — Tweets COVID-19 (NLP)

Classification de tweets liés au COVID-19 en **5 niveaux de sentiment**, à l'aide d'un pipeline de **Traitement Automatique du Langage (NLP)** complet et de plusieurs modèles de machine learning.

> Projet académique — module Data Science, Licence Sciences des Données, Université Chouaïb Doukkali (El Jadida).

## 🔧 Technologies
`Python` · `scikit-learn` · `NLTK` · `pandas` · `matplotlib` · `seaborn` · `WordCloud`

## 📊 Données
- **Jeu de données :** Coronavirus Tweets (Corona_NLP)
- **Volume :** 41 157 tweets (entraînement) + 3 798 (test)
- **Classes :** Extremely Negative · Negative · Neutral · Positive · Extremely Positive
- **Période :** 16 mars → 14 avril 2020

## ⚙️ Pipeline NLP
1. **Nettoyage du texte** — suppression des URLs, mentions, hashtags, chiffres et ponctuation ; passage en minuscules
2. **Tokenisation + lemmatisation** (NLTK), suppression des *stopwords*
3. **Vectorisation** — Bag of Words & **TF-IDF** (avec bigrammes), 5 000 features
4. **Modélisation** — 6 configurations comparées : Naïve Bayes, Régression logistique, SVM linéaire, Random Forest × (BoW / TF-IDF)
5. **Évaluation** — accuracy, F1 macro & pondéré, matrice de confusion + **validation croisée 5-fold**

## 🏆 Résultats

| Modèle | Accuracy | F1 macro |
|---|:---:|:---:|
| **Régression logistique + BoW** | **0.60** | **0.61** |
| Régression logistique + TF-IDF | 0.54 | 0.55 |
| SVM + TF-IDF | 0.53 | 0.55 |
| Random Forest + TF-IDF | 0.49 | 0.49 |
| Naïve Bayes + BoW | 0.48 | 0.49 |

> Sur un problème à **5 classes** (hasard ≈ 20 %), un F1 macro de **0.61** est un résultat solide.
> Validation croisée 5-fold : F1 macro **0.604 (± 0.003)** → performances stables.

## 📈 Visualisations
Distribution des classes · évolution du sentiment dans le temps · *word clouds* par sentiment · matrice de confusion.

## ▶️ Lancer le projet
```bash
pip install pandas numpy scikit-learn nltk matplotlib seaborn wordcloud
jupyter notebook ProjetData_sc.ipynb
```
