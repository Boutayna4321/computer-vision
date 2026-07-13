# Exercice 2 - Transfer Learning Classification Chat vs Chien

Classification binaire des images chats/chiens en utilisant le transfert learning avec plusieurs architectures pré-entraînées.

## Dataset
- **Nom** : cats_vs_dogs (TensorFlow Datasets)
- **Classes** : 0 = Cat, 1 = Dog
- **Nombre d'images** : ~8000 utilisées (subset pour rapidité)
- **Dimensions** : 224x224 pixels (redimensionné)
- **Split** : 80% train, 10% validation, 10% test

## Architectures comparées
1. **VGG16** - Architecture classique avec blocs convolutifs simples
2. **MobileNetV2** - Optimisée pour mobile, depthwise separable convolutions
3. **ResNet50** - Résiduelles (skip connections)
4. **EfficientNetB0** - Optimisation efficace du nombre de paramètres

## Préparation des données
- Redimensionnement à 224x224
- Normalisation [0,1]
- Data augmentation : rotation, translation, flip horizontal

## Entraînement
- **Loss** : binary_crossentropy
- **Optimizer** : Adam (lr=0.0001)
- **Callbacks** : ModelCheckpoint + EarlyStopping
- **Epochs max** : 20

## Évaluation
Métriques calculées sur le test set :
- Accuracy
- Precision
- Recall
- F1-score
- ROC-AUC

## Sorties
- Modèles sauvegardés : `{architecture}_model.h5`
- Courbes d'accuracy : `{architecture}_accuracy.png`
- Courbes de loss : `{architecture}_loss.png`
- Courbes ROC : `{architecture}_roc.png`