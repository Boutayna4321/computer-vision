# Explication du projet (pour la soutenance)

> Objectif : faire comprendre EN QUELQUES MINUTES « qu'est-ce que le modèle fait,
> comment il le fait, et pourquoi le résultat est bluffant ». À lire à voix haute.

---

## 1. Le problème : classer ≠ localiser
- **Classification** : « cette image contient un chat » → on donne **une étiquette** pour toute l'image.
- **Segmentation sémantique** (notre cas) : « pour chaque pixel, est-ce l'animal ou le fond ? »
  → on produit une **carte de pixels** (un masque) de la même taille que l'image.
- C'est bien plus fin : on ne dit pas seulement « c'est un chat », on **dessine le contour**
  exact de l'animal. C'est ça le côté « waouh » : le modèle « voit » la forme.

## 2. Les données
- Dataset **Oxford-IIIT Pet** : ~7 000 **vraies photos** de chats et chiens, avec un
  **masque de vérité terrain** fourni (chaque pixel = animal ou fond).
- On travaille sur un sous-ensemble (1 200 images), à 96×96 px, **sur CPU** (pas de GPU).
- Pourquoi ce dataset : des photos réelles, fond varié, éclairage varié → le modèle apprend
  quelque chose de **général**, pas des formes synthétiques simples.

## 3. Le modèle : U-Net
U-Net a une forme de « U ». Deux parties reliées par des « connexions de saut ».

```
IMAGE (3, 96, 96)
   │  enc1 (32)
   ▼  pool
   │  enc2 (64)
   ▼  pool
   │  enc3 (128)
   ▼  pool
   │  enc4 (256)            ← "le cerveau" : comprend la forme globale
   │  upsample ──────────┐
   ▼  déc1 (128) ◄────────┤  (skip : on réinjecte les détails fins)
   ▼  déc2 (64)  ◄────────┤
   ▼  déc3 (32)  ◄────────┘
   ▼  conv 1×1
MASQUE (2 classes : fond / animal)
```

- **Encodeur (à gauche, on rétrécit)** : extrait des caractéristiques de plus en plus
  abstraites (bords → textures → forme globale de l'animal).
- **Décodeur (à droite, on agrandit)** : reconstruit le masque à la résolution d'origine.
- **Connexions de saut** : on recopie les détails fins de l'encodeur vers le décodeur →
  le contour final reste **précis** (sinon l'image redeviendrait floue).

## 4. L'apprentissage
- **Entrée** : une photo. **Sortie attendue** : le masque réel.
- **Perte** = moitié `CrossEntropy` (compare pixel par pixel) + moitié `Dice Loss`
  (favorise le recouvrement de la zone animal, utile car l'animal occupe peu de pixels).
- **Métrique** : **IoU** (Intersection over Union) = surface correctement segmentée /
  surface totale pertinente. Proche de 1 = masque parfait.

## 5. Résultats (notre entraînement)
- 12 epochs, CPU.
- **IoU validation ≈ 0.76**, **IoU test ≈ 0.74** → sur des photos jamais vues, le modèle
  isole correctement ~74 % de la zone de l'animal. Visuellement : le contour « colle ».
- `resultats/unet_predictions.png` : Original | Overlay rose | Animal isolé | Masque réel.

## 6. La démo « waouh »
- `python -m src.demo` → interface web : on dépose n'importe quelle photo (ou webcam),
  le modèle affiche **instantanément** le masque rose et l'animal découpé sur fond blanc.
- Message clé : « un réseau entraîné sur CPU, à partir de vraies photos, arrive à
  reconnaître et découper la silhouette d'un animal qu'il n'a jamais vu. »

## 7. Limites (montre ton esprit critique)
- Résolution modeste (96 px) → contours un peu moins fins que sur GPU.
- Parfois confond un objet proche de la couleur de l'animal avec lui.
- Piste d'amélioration : plus de données / augmentations / U-Net plus profonde.

---

### Phrase-résumé à dire en fin de présentation
« Aujourd'hui, à partir de vraies photos et sans GPU, un U-Net apprend à isoler
la silhouette d'un chat ou d'un chien pixel par pixel — la base de la vision par
ordinateur appliquée (médecine, voitures autonomes, retouche d'image). »
