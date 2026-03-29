# Système de Recommandation Immobilier - Vaucluse

Un tutoriel complet sur la création d'un système de recommandation pour les biens immobiliers en Vaucluse utilisant différentes techniques de Machine Learning.

## Vue d'ensemble

Ce projet explore plusieurs approches pour recommander des biens immobiliers :
- **Filtrage collaboratif** : recommandations basées sur les utilisateurs similaires
- **Filtrage basé sur le contenu** : recommandations basées sur les descriptions des biens
- **Factorisation matricielle** : SVD (Surprise) et ALS (Spark)
- **Deep Learning** : Autoencodeurs et Embeddings Keras
- **Système hybride** : combinaison des approches collaboratives et contenu

## Caractéristiques principales

### 1. Préparation du dataset
- Téléchargement et nettoyage des données DVF (Demandes de Valeurs Foncières)
- Génération de 50 utilisateurs avec préférences réalistes
- Création de descriptions synthétiques pour les biens
- Export en fichiers CSV

### 2. Filtrage collaboratif
- Matrice utilisateur × propriété
- Similarité cosinus entre utilisateurs
- Recommandations basées sur les utilisateurs proches

### 3. Filtrage basé sur le contenu
- **TF-IDF** : vectorisation des descriptions
- **Word2Vec** : embeddings sémantiques avec Gensim
- Similarité cosinus entre descriptions

### 4. Factorisation matricielle
- **SVD (Surprise)** : décomposition en valeurs singulières
- **ALS (PySpark)** : factorisation alternée des moindres carrés
- Évaluation RMSE (Root Mean Squared Error)

### 5. Deep Learning
- **Autoencodeur** : reconstruction de la matrice de notes
- **Embeddings** : factorisation via réseaux de neurones (Keras)
- **RNN/LSTM** : modélisation de séquences (optionnel)

### 6. Système hybride
- Combinaison du filtrage collaboratif et contenu
- Normalisation des scores
- Weighting personnalisé (60% collaboratif, 40% contenu)

## Performances

| Modèle | RMSE | Temps (sec) |
|--------|------|-------------|
| SVD (Surprise) | 0.746 | 0.0087 |
| ALS (Spark) | 0.476 | 1.4283 |
| Autoencoder | 0.456 | - |
| Embeddings | 0.477 | - |

## Installation

### Prérequis
- Python 3.8+
- Jupyter Notebook

### Dépendances
```bash
pip install faker pandas "numpy<2" scikit-learn matplotlib seaborn nltk gensim tensorflow surprise pyspark keras
```

### Commandes
```bash
# Télécharger les ressources NLTK
python -c "import nltk; nltk.download('stopwords'); nltk.download('wordnet'); nltk.download('punkt_tab')"

# Lancer Jupyter
jupyter notebook Systeme_de_recommandation.ipynb
```

## Structure du projet

```
Systeme-recommandation-immobilier/
├── README.md
├── .gitignore
├── Systeme_de_recommandation.ipynb    # Notebook principal
├── properties.csv                     # Données des biens générées
└── users.csv                          # Données des utilisateurs générées
```

## Utilisation

1. Ouvrez le notebook `Systeme_de_recommandation.ipynb` dans Jupyter
2. Installez les dépendances via `pip install`
3. Exécutez les cellules dans l'ordre
4. Les fichiers `properties.csv` et `users.csv` seront générés automatiquement

## Concepts clés expliqués

### Similarité cosinus
Mesure l'angle entre deux vecteurs. Plus proche de 1 → plus similaire.

### TF-IDF
- **TF** (Term Frequency) : fréquence d'un mot dans un document
- **IDF** (Inverse Document Frequency) : rareté du mot dans la collection

### Word2Vec
Apprentissage de représentations sémantiques des mots. Les mots similaires ont des vecteurs proches.

### RMSE
$ RMSE = \sqrt{\frac{1}{n} \sum_{i=1}^{n} (y_i - \hat{y}_i)^2} $

Plus faible = meilleur modèle

## Résultats

- Système hybride : recommandations cohérentes et pertinentes
- Le modèle comprend les préférences utilisateur
- Apporte une diversité réaliste dans les résultats
- Scores bien hiérarchisés entre biens pertinents et non pertinents

## Tutoriel étape par étape

### Partie 1 : Préparation du dataset
1. Importation des données DVF
2. Nettoyage et transformation des colonnes
3. Filtrage des usaagers (Maisons et Appartements)
4. Génération d'utilisateurs synthétiques
5. Export des datasets

### Partie 2 : Systèmes de recommandation classiques
1. Construction de la matrice utilisateur-item
2. Calcul des similarités (user-user)
3. Implémentation du filtrage collaboratif
4. Nettoyage du texte des descriptions
5. TF-IDF et similarité cosinus
6. Word2Vec et embeddings sémantiques
7. Système hybride (60/40)

### Partie 3 : Filtrage matriciel (Deep Learning)
1. SVD avec Surprise
2. ALS avec PySpark
3. Autoencodeur Keras
4. Embeddings utilisateur/produit
5. RNN/LSTM (optionnel)
6. Comparaison des performances

## Ressources

- [Scikit-learn](https://scikit-learn.org/)
- [TensorFlow/Keras](https://www.tensorflow.org/)
- [Surprise Library](http://surpriselib.com/)
- [PySpark](https://spark.apache.org/)
- [Gensim Word2Vec](https://radimrehurek.com/gensim/)

## Notes importantes

- Les données sont générées synthétiquement (pas de données réelles)
- Les modèles sont entraînés sur un dataset petit (50 utilisateurs)
- Pour la production, utiliser un dataset plus large
- Attention : Word2Vec utilise la moyenne des embeddings (approche simplifiée)

## Améliorations futures

- [ ] Ajouter des features supplémentaires (prix, localisation, etc.)
- [ ] Implémenter un système de notation en temps réel
- [ ] Créer une API REST pour les recommandations
- [ ] Interface Web interactive
- [ ] Pipeline de production avec MLOps

## Auteur

[Hafssa Makka](https://github.com/hafssamakka/)

## Licence

MIT - Libre d'utilisation et de modification

---

**Créé le** : Mars 2026  
**Département** : Vaucluse, France
