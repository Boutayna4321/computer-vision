# TP 2 - Réseaux de neurones convolutifs (Partie 2)

## Structure du projet
- `Exercice_1_VGG_CIFAR10/` - Implémentation VGG-like sur CIFAR-10 (TensorFlow/Keras)
- `Exercice_2_TransferLearning_CatsDogs/` - Transfer learning classification chat/chien

## Exercice 1 : Modèle VGG-like sur CIFAR-10

Architecture :
- Bloc 1 : 2 Conv2D(32) + MaxPooling + Dropout(0.25)
- Bloc 2 : 2 Conv2D(64) + MaxPooling + Dropout(0.25)
- Bloc 3 : 2 Conv2D(128) + MaxPooling + Dropout(0.25)
- Classification : Flatten + Dense(512) + Dropout(0.5) + Dense(10)

Exécution :
```bash
cd Exercice_1_VGG_CIFAR10
python vgg_cifar10.py
```

## Exercice 2 : Transfer learning Cats vs Dogs

Architectures comparées :
- VGG16
- MobileNetV2
- ResNet50
- EfficientNetB0

Métriques : Accuracy, Precision, Recall, F1-score, ROC-AUC

Exécution :
```bash
cd Exercice_2_TransferLearning_CatsDogs
python transfer_learning_catsdogs.py
```

## Dépendances
- tensorflow
- tensorflow-datasets
- scikit-learn
- matplotlib
- numpy