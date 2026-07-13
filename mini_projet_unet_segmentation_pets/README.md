# Mini-Projet : Segmentation d'images avec U-Net

**Sujet :** Segmentation sémantique binaire d'animaux domestiques (chats & chiens)
**Dataset :** [Oxford-IIIT Pet](https://www.robots.ox.ac.uk/~vgg/data/pets/) (masques de segmentation fournis)
**Modèle :** U-Net (architecture encodeur-décodeur avec connexions de saut)
**Perte :** `CrossEntropyLoss` + `Dice Loss` (combinaison 50/50)
**Métrique :** IoU (Intersection over Union)

## Pourquoi ce sujet ?
Plutôt que des formes géométriques synthétiques, ce projet segmente de **vraies photos**
: le réseau apprend à isoler la silhouette d'un animal sur n'importe quel fond. Le résultat
est visuel, immédiatement compréhensible, et parfait pour illustrer la segmentation en
vision par ordinateur.

## Structure
```
mini_projet_unet_segmentation_pets/
├── unet_pet_segmentation.py   # Entrainement complet (telechargement, train, eval)
├── inference.py               # Inférence + visuels (overlay, animal isole)
├── demo.py                    # Démo interactive web (Gradio) : depose une photo -> masque
├── EXPLICATION.md             # Explication complete du concept (pour l'oral)
├── resultats/
│   ├── unet_model.pth         # Poids du modele entraine
│   ├── unet_training_curves.png
│   ├── unet_predictions.png   # Original | Overlay | Animal isole | Masque reel
│   └── examples/              # Photos d'exemple pour la demo
└── README.md
```

## Lancer le projet
```bash
pip install torch torchvision opencv-python scikit-learn numpy matplotlib gradio
python unet_pet_segmentation.py     # entrainement (dataset telecharge automatiquement ~800 Mo)
python inference.py                 # regenere le visuel wow (resultats/unet_predictions.png)
python demo.py                      # DEMO INTERACTIVE -> http://127.0.0.1:7860
```

## Démo « waouh » (presentation / LinkedIn)
Lance `python demo.py`, ouvre le lien, dépose une photo (ou utilise la webcam) :
le modele affiche instantanement le **masque rose** et l'**animal isole sur fond blanc**.
Parfait pour une video LinkedIn ou un live en soutenance.

## Résultats
- IoU de validation final : **0.7307**
- IoU de test final : **0.7370**
- 12 epochs, 1200 images (Oxford-IIIT Pet), résolution 96x96, sur CPU.
- Exemples de prédictions dans `resultats/unet_predictions.png`.

## Aperçu du modèle U-Net
```
Entrée (3, 96, 96)
  enc1 (32) -> pool -> enc2 (64) -> pool -> enc3 (128) -> pool -> enc4 (256)
                                                         ↓ (upsample + skip)
  dec1 (128) <- dec2 (64) <- dec3 (32) -> conv 1x1 -> Sortie (2 classes)
```

---
### 🔗 LinkedIn post (à adapter)
> 🐶🐱 Mini-projet de Vision par Ordinateur — Segmentation avec U-Net !
> J'ai entraîné un réseau U-Net (encodeur/décodeur + connexions de saut) pour isoler
> automatiquement la silhouette d'un chat ou d'un chien sur photo réelle, à partir du
> dataset Oxford-IIIT Pet. Combinaison CrossEntropy + Dice Loss, évaluée par l'IoU.
> Résultat : IoU de ~0.74 sur des images jamais vues, entraîné en quelques epochs… sur CPU ! 🚀
> #ComputerVision #DeepLearning #PyTorch #Segmentation #IA #MachineLearning
