# Exercice 2 - Transfer Learning Classification Chat vs Chien

Classification binaire des images chats/chiens en utilisant le transfert learning avec 4 architectures pre-entraînees.

## Dataset
- **Nom** : Oxford-IIIT Pet (filtré : 12 races de chats + 25 races de chiens)
- **Classes** : 0 = Chat, 1 = Chien
- **Nombre d'images** : ~779 (subset du dataset Oxford-IIIT Pet)
- **Dimensions** : 224x224 pixels (redimensionné)
- **Split** : 80% train, 10% validation, 10% test

## Architectures comparees
1. **VGG16** - Architecture classique avec blocs convolutifs simples
2. **MobileNetV2** - Optimisee pour mobile, depthwise separable convolutions
3. **ResNet50** - Residuelles (skip connections)
4. **EfficientNetB0** - Optimisation efficace du nombre de parametres

## Preparation des donnees
- Redimensionnement a 224x224
- Normalisation ImageNet : mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]
- Data augmentation (train) : rotation, flip horizontal, ColorJitter

## Entrainement
- **Loss** : BCEWithLogitsLoss
- **Optimizer** : Adam (lr=0.0001)
- **Callbacks** : EarlyStopping (patience=5) + ModelCheckpoint
- **Epochs max** : 20

## Evaluation
Metriques calculees sur le test set :
- Accuracy
- Precision
- Recall
- F1-score
- ROC-AUC
- Matrice de confusion

## Sorties (dossier resultats/)
- Modeles sauvegardes : `{architecture}_model.pth`
- Courbes d'accuracy : `{architecture}_accuracy.png`
- Courbes de loss : `{architecture}_loss.png`
- Courbes ROC : `{architecture}_roc.png`
- Matrices de confusion : `{architecture}_confusion_matrix.png`
- Echantillons de predictions : `{architecture}_predictions.png`
- Feature maps : `{architecture}_feature_maps.png`
- Analyse des erreurs : `{architecture}_errors.png`
