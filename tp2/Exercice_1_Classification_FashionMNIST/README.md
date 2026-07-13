# Exercice 1 - Classification Fashion-MNIST avec CNN (PyTorch)

## Objectif
Construire et entraîner un réseau de neurones convolutif pour classifier les images du dataset Fashion-MNIST en 10 catégories.

## Travail demandé
1. Charger le dataset Fashion-MNIST via PyTorch (60 000 images 28x28 en niveaux de gris)
2. Construire un CNN à 2 couches convolutives
3. Entraîner le modèle avec Adam et CrossEntropyLoss (10 époques, batch size 64)
4. Évaluer la précision sur le test set
5. Sauvegarder les courbes d'apprentissage (accuracy/loss) et la matrice de confusion

## Méthodologie
- Architecture : Conv2D(32) → ReLU → Conv2D(64) → ReLU → MaxPool2D(2x2) → Dropout(0.25) → Dense(128) → Dense(10)
- Optimisation : Adam
- Fonction de perte : CrossEntropyLoss
- Batch size : 64
- Époques : 10

## Résultats
- `resultats/fashion_mnist_training_curves.png` - Courbes d'accuracy et loss
- `resultats/fashion_mnist_confusion_matrix.png` - Matrice de confusion

## Exécution
```bash
python exercice1.py
```
