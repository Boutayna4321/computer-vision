# Exercice 1 - Classification CIFAR-10 avec modèle VGG-like

Implémentation d'une variante simplifiée du modèle VGG pour la classification d'images CIFAR-10.

## Architecture du modèle
- **Bloc 1** : 2 Conv2D(32 filtres 3x3) + ReLU + MaxPooling + Dropout(0.25)
- **Bloc 2** : 2 Conv2D(64 filtres 3x3) + ReLU + MaxPooling + Dropout(0.25)
- **Bloc 3** : 2 Conv2D(128 filtres 3x3) + ReLU + MaxPooling + Dropout(0.25)
- **Classification** : Flatten + Dense(512) + ReLU + Dropout(0.5) + Dense(10) + Softmax

## Entraînement
- Optimiseur : Adam
- Fonction de perte : sparse_categorical_crossentropy
- Epochs : 20
- Batch size : 64
- Validation split : 20% des données d'entraînement

## Sorties
- Courbes d'accuracy (train/val) : `vgg_accuracy.png`
- Courbes de loss (train/val) : `vgg_loss.png`
- Modèle sauvegardé : `vgg_cifar10_model.h5`