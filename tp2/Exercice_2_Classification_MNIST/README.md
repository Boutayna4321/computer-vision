# Exercice 2 - Classification MNIST avec CNN avancé (PyTorch)

## Objectif
Construire et entraîner un CNN avancé avec régularisation pour classifier les chiffres manuscrits du dataset MNIST.

## Travail demandé
1. Charger le dataset MNIST via PyTorch avec séparation train/validation/test
2. Construire un CNN à 3 couches convolutives avec BatchNormalization
3. Appliquer de la data augmentation (rotation, translation, zoom)
4. Entraîner le modèle avec dropout et batchnorm (10 époques, batch size 128)
5. Évaluer sur le test set et afficher les images mal classées
6. Expérimenter des variantes (sans dropout, avec plus de filtres)

## Méthodologie
- Architecture : Conv2D(32) → BatchNorm → MaxPool → Dropout(0.25) → Conv2D(64) → BatchNorm → MaxPool → Dropout(0.25) → Conv2D(128) → BatchNorm → MaxPool → Dropout(0.25) → Dense(128) → Dense(10)
- Data augmentation : RandomRotation(15°), Translation(±10%), Zoom(±10%)
- Optimisation : Adam
- Fonction de perte : CrossEntropyLoss
- Split : 54 000 train / 6 000 validation / 10 000 test
- Batch size : 128
- Époques : 10

## Résultats
- `resultats/mnist_training_curves.png` - Courbes d'accuracy et loss
- `resultats/mnist_misclassified.png` - Images mal classées du test set

## Comparaison des modèles
- Modèle de base (avec Dropout/BatchNorm) : ~99.3%
- Modèle sans Dropout : overfitting observé
- Modèle avec plus de filtres : temps d'entraînement plus long

## Exécution
```bash
python exercice2.py
```
