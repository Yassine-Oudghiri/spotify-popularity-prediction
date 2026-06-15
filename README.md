# 🎵 Prédiction de la popularité de titres musicaux (Spotify)

> Un pipeline de *data science* complet — de la donnée brute à la décision — appliqué à **114 000 titres** du catalogue Spotify.

![Python](https://img.shields.io/badge/Python-3.11+-blue?logo=python&logoColor=white)
![scikit-learn](https://img.shields.io/badge/scikit--learn-ML-orange?logo=scikitlearn&logoColor=white)
![pandas](https://img.shields.io/badge/pandas-data-150458?logo=pandas&logoColor=white)

---

##  Problématique

À partir des seules caractéristiques d'un morceau (descripteurs audio de l'API Spotify + genre musical),
**peut-on prédire qu'un titre sera populaire ?**
C'est une question concrète de l'industrie musicale : repérer en amont les titres à fort potentiel pour orienter
la mise en avant éditoriale (playlists, recommandations).

Le problème est traité comme une **classification binaire** : un titre est *populaire* s'il dépasse la **médiane**
de popularité du catalogue (voir le choix du seuil, justifié dans le notebook).

##  Aperçu

| | |
|---|---|
| **Distribution de la cible** | ![Cible](images/target_distribution.png) |
| **Corrélations** | ![Corrélations](images/correlation_heatmap.png) |
| **Courbes ROC** | ![ROC](images/roc_curves.png) |
| **Variables importantes** | ![Importance](images/feature_importance.png) |
| **Familles sonores (ACP + k-means)** | ![Clusters](images/clusters_pca.png) |

##  Démarche

Le notebook déroule un pipeline supervisé de bout en bout, puis une analyse non supervisée :

1. **Exploration & analyse descriptive** — structure, statistiques, distributions, corrélations, définition argumentée de la cible.
2. **Préparation des données** — valeurs manquantes, déduplication par `track_id` (anti-fuite), traitement des valeurs aberrantes (suppression / *capping*), encodage *one-hot*, standardisation (ajustée sur le train uniquement), séparation *train/test* stratifiée.
3. **Modélisation & évaluation** — régression logistique vs forêt aléatoire, validation croisée *k-fold*, métriques (accuracy, précision, rappel, F1, AUC-ROC), matrices de confusion, courbes ROC, analyse du sur-apprentissage, importance des variables.
4. **Data mining non supervisé** — réduction de dimension par **ACP** et clustering **k-means** (méthode du coude) pour révéler les familles sonores du catalogue.

##  Résultats

Évaluation sur le jeu de test (20 %, jamais vu à l'apprentissage) :

| Modèle | Accuracy | Précision | Rappel | F1 | AUC-ROC |
|---|:---:|:---:|:---:|:---:|:---:|
| Baseline (classe majoritaire) | 0,517 | — | — | — | — |
| Régression logistique | 0,779 | 0,773 | 0,767 | 0,770 | 0,863 |
| **Forêt aléatoire** | **0,821** | **0,821** | **0,806** | **0,813** | **0,899** |

### Enseignements clés
-  **La forêt aléatoire surpasse la régression logistique sur toutes les métriques** → la relation entre caractéristiques et popularité est **non linéaire**.
-  **Les descripteurs audio sont faiblement corrélés à la popularité** (|r| < 0,1) ; en revanche, le **genre musical** est fortement discriminant.
-  **Le clustering révèle 4 familles sonores** cohérentes (acoustique/calme, énergique, dansant/joyeux, live/parlé) — obtenues *sans* la cible.
-  **Conclusion honnête** : on prédit la popularité **mieux que le hasard**, mais le son seul ne suffit pas. La popularité dépend largement de facteurs **hors dataset** (notoriété de l'artiste, marketing, playlists éditoriales, date de sortie).

##  Structure du dépôt

```
spotify-popularity-prediction/
├── notebook.ipynb        # Le projet complet, commenté et interprété
├── requirements.txt      # Dépendances Python
├── images/               # Figures clés exportées (pour ce README)
├── dataset.csv           # Données (à télécharger, voir ci-dessous)
└── README.md
```

##  Installation & exécution

```bash
# 1. Cloner le dépôt
git clone https://github.com/<votre-utilisateur>/spotify-popularity-prediction.git
cd spotify-popularity-prediction

# 2. (Optionnel) Créer un environnement virtuel
python -m venv .venv
source .venv/bin/activate        # Windows : .venv\Scripts\activate

# 3. Installer les dépendances
pip install -r requirements.txt

# 4. Télécharger le dataset depuis Kaggle (voir section Données) et le placer
#    à la racine sous le nom dataset.csv

# 5. Lancer le notebook
jupyter notebook notebook.ipynb
```

##  Données

**Spotify Tracks Dataset** — 114 000 titres, 20 variables (descripteurs audio, genre, popularité).
Source : [Kaggle — Spotify Tracks Dataset](https://www.kaggle.com/datasets/maharshipandya/-spotify-tracks-dataset).

> Le fichier `dataset.csv` n'est pas versionné (voir `.gitignore`). Téléchargez-le sur Kaggle
> et placez-le à la racine du projet sous le nom `dataset.csv`.

##  Stack technique

`Python` · `pandas` · `NumPy` · `scikit-learn` · `Matplotlib` · `seaborn` · `Jupyter`

##  Pistes d'amélioration
- Intégrer des **données externes** (notoriété de l'artiste, date de sortie, présence en playlist).
- Tester un modèle de ***gradient boosting*** (XGBoost / LightGBM).
- **Optimiser les hyperparamètres** (GridSearchCV / RandomizedSearchCV).

---

*Projet réalisé par **Yassine OUDGHIRI**. Données : Spotify Tracks Dataset (Kaggle).*
