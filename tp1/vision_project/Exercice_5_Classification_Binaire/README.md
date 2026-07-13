# Exercice 5 - Classification binaire simple (K-NN, SVM, Softmax)

## Objectif
Classifier des cellules tumorales du dataset Breast Cancer Wisconsin en utilisant trois algorithmes de Machine Learning.

## Travail demandé
1. Installer et importer les packages
2. Charger le dataset `load_breast_cancer()`
3. Split train/test (80%/20%)
4. Standardisation avec `StandardScaler`
5. Entraîner et évaluer :
   - K-NN (KNeighborsClassifier, k=5)
   - SVM (SVC, kernel linéaire)
   - Softmax (LogisticRegression, max_iter=1000)
6. Afficher les matrices de confusion

## Méthodologie
- **Dataset** : Breast Cancer Wisconsin (569 échantillons, 30 features, classes 0=malin / 1=bénin)
- **Preprocessing** : `StandardScaler()` pour normaliser les features
- **Split** : `train_test_split(X, y, test_size=0.2, random_state=42)`
- **Évaluation** : `accuracy_score` + `ConfusionMatrixDisplay`

## Résultats
- `resultats/knn_confusion.png` - Matrice de confusion K-NN
- `resultats/svm_confusion.png` - Matrice de confusion SVM
- `resultats/softmax_confusion.png` - Matrice de confusion Softmax

## Performance
- Precision K-NN : **94.7%**
- Precision SVM : **95.6%**
- Precision Softmax : **97.4%**

## Exécution
```bash
python classification_binaire.py
```
