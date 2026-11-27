"""
=============================================================================
MINI-PROJET : Segmentation d'images avec U-Net
=============================================================================
Ce script implémente un réseau U-Net pour la segmentation sémantique d'images.
Le but est de classifier chaque pixel d'une image dans une des 4 classes :
  0 = Fond, 1 = Cercle, 2 = Rectangle, 3 = Triangle

On génère des images synthétiques (pas besoin de dataset externe) contenant
des formes géométriques colorées, puis on entraîne U-Net à segmenter ces formes.

Architecture U-Net :
  Encodeur (contractant) : capture le contexte / les features de l'image
  Décodeur (expansif)    : reconstruit la carte de segmentation pixel par pixel
  Skip connections        : relient encodeur <-> décodeur pour garder la précision

Pipeline du script :
  1. Générer des données synthétiques (images + masques)
  2. Préparer les DataLoaders (train / val / test)
  3. Construire le modèle U-Net
  4. Entraîner le modèle
  5. Évaluer et visualiser les résultats
=============================================================================
"""

# =============================================================================
# IMPORTS
# =============================================================================
import torch                    # Framework principal pour le deep learning
import torch.nn as nn           # Module contant toutes les couches réseau (Conv2d, BatchNorm, etc.)
import torch.optim as optim     # Optimiseurs (Adam, SGD, etc.)
from torch.utils.data import DataLoader, TensorDataset  # Chargement des données par batchs

import matplotlib
matplotlib.use('Agg')           # Backend non-interactif (pas besoin d'afficher les fenêtres)
import matplotlib.pyplot as plt # Pour tracer les courbes et visualiser les résultats
import numpy as np              # Manipulation de tableaux
import os                       # Gestion des chemins de fichiers
import cv2                      # OpenCV : dessiner les formes géométriques
import sys                      # Gestion des erreurs / exit
import traceback                # Afficher les erreurs en détail

print('=== Script U-Net Segmentation ===', flush=True)

try:
    # =========================================================================
    # CONFIGURATION GÉNÉRALE
    # =========================================================================
    BASE_DIR = os.path.dirname(os.path.abspath(__file__))   # Dossier du script
    RESULT_DIR = os.path.join(BASE_DIR, 'resultats')         # Dossier pour sauvegarder les résultats
    os.makedirs(RESULT_DIR, exist_ok=True)                   # Créer le dossier s'il n'existe pas

    IMG_SIZE = 128          # Taille des images (128x128 pixels)
    BATCH_SIZE = 16         # Nombre d'images traitées en même temps (par batch)
    EPOCHS = 10             # Nombre de passes complètes sur tout le dataset
    NUM_CLASSES = 4         # Nombre de classes : Fond + 3 formes

    # Noms et couleurs pour chaque classe
    CLASS_NAMES = ['Fond', 'Cercle', 'Rectangle', 'Triangle']
    CLASS_COLORS = [(0, 0, 0), (255, 0, 0), (0, 255, 0), (0, 0, 255)]
    # Fond=noir, Cercle=rouge, Rectangle=vert, Triangle=bleu

    # =========================================================================
    # GÉNÉRATION DES DONNÉES SYNTHÉTIQUES
    # =========================================================================
    # Au lieu de télécharger un dataset, on crée nos propres images.
    # Chaque image contient 3-6 formes géométriques aléatoires (cercles, rectangles, triangles).
    # Pour chaque image, on génère aussi le masque : chaque pixel est étiqueté
    # selon la forme qu'il appartient (0=fond, 1=cercle, 2=rectangle, 3=triangle).
    def generate_synthetic_segmentation(num_images=500):
        print(f'Generating {num_images} synthetic images...', flush=True)
        np.random.seed(42)  # Seed pour la reproductibilité (toujours les mêmes résultats)
        images = []   # Liste pour stocker les images RGB
        masks = []    # Liste pour stocker les masques de segmentation (un entier par pixel)

        for i in range(num_images):
            if i % 100 == 0:
                print(f'  Generated {i}/{num_images}...', flush=True)

            # Créer une image noire (fond) et un masque noir (tous les pixels = 0 = fond)
            img = np.zeros((IMG_SIZE, IMG_SIZE, 3), dtype=np.uint8)   # Image RGB 128x128
            mask = np.zeros((IMG_SIZE, IMG_SIZE), dtype=np.uint8)     # Masque 128x128 (une valeur par pixel)

            # Ajouter 3 à 6 formes aléatoires sur l'image
            num_shapes = np.random.randint(3, 7)
            for _ in range(num_shapes):
                # Choisir un type de forme aléatoire (1=cercle, 2=rectangle, 3=triangle)
                shape_type = np.random.randint(1, NUM_CLASSES)

                # Position centrale de la forme (éloignée des bords pour ne pas dépasser)
                x = np.random.randint(20, IMG_SIZE - 20)
                y = np.random.randint(20, IMG_SIZE - 20)
                size = np.random.randint(15, 35)   # Taille aléatoire
                color = CLASS_COLORS[shape_type]    # Couleur selon le type de forme

                # Dessiner la forme sur l'image (en couleur) ET sur le masque (en valeur numérique)
                if shape_type == 1:
                    # Cercle : centre (x,y), rayon=size
                    cv2.circle(img, (x, y), size, color, -1)       # -1 = rempli
                    cv2.circle(mask, (x, y), size, shape_type, -1) # shape_type = label du pixel
                elif shape_type == 2:
                    # Rectangle : coin supérieur-gauche et coin inférieur-droit
                    cv2.rectangle(img, (x - size, y - size), (x + size, y + size), color, -1)
                    cv2.rectangle(mask, (x - size, y - size), (x + size, y + size), shape_type, -1)
                elif shape_type == 3:
                    # Triangle : 3 points formant un triangle
                    pts = np.array([[x, y - size], [x - size, y + size], [x + size, y + size]], np.int32)
                    cv2.fillPoly(img, [pts], color)       # Remplir le triangle sur l'image
                    cv2.fillPoly(mask, [pts], shape_type)  # Remplir sur le masque

            # Normaliser les pixels de l'image entre 0 et 1 (au lieu de 0-255)
            images.append(img / 255.0)
            masks.append(mask)

        return np.array(images), np.array(masks)

    # Générer 300 images avec leurs masques
    print('Generating synthetic segmentation data...', flush=True)
    images, masks = generate_synthetic_segmentation(300)
    print(f'Dataset generated: {images.shape[0]} images, {masks.shape[0]} masks', flush=True)
    print(f'Classes: {CLASS_NAMES}', flush=True)

    # =========================================================================
    # PRÉPARATION DES DONNÉES
    # =========================================================================
    # Convertir en tenseurs PyTorch :
    # images_tensor : (300, 3, 128, 128) → batch de 300 images RGB 128x128
    #   - permute(0, 3, 1, 2) convertit de (N, H, W, C) vers (N, C, H, W)
    #     car PyTorch attend le format (batch, canaux, hauteur, largeur)
    # masks_tensor : (300, 128, 128) → batch de 300 masques (un entier par pixel)
    images_tensor = torch.FloatTensor(images).permute(0, 3, 1, 2)
    masks_tensor = torch.LongTensor(masks)   # LongTensor = entiers (requis pour CrossEntropyLoss)

    # Séparer les données en 3 ensembles :
    # - Train (70%) : pour entraîner le modèle
    # - Val (15%)   : pour vérifier que le modèle généralise bien (pas de surapprentissage)
    # - Test (15%)  : pour évaluer les performances finales
    from sklearn.model_selection import train_test_split
    X_train, X_temp, y_train, y_temp = train_test_split(images_tensor, masks_tensor, test_size=0.3, random_state=42)
    X_val, X_test, y_val, y_test = train_test_split(X_temp, y_temp, test_size=0.5, random_state=42)

    print(f'Train: {X_train.shape[0]}, Val: {X_val.shape[0]}, Test: {X_test.shape[0]}', flush=True)

    # Créer les datasets et dataLoaders
    # TensorDataset : regroupe les images et masques ensemble
    # DataLoader : fournit les données par batchs (16 à la fois) et les mélange (shuffle)
    train_dataset = TensorDataset(X_train, y_train)
    val_dataset = TensorDataset(X_val, y_val)
    test_dataset = TensorDataset(X_test, y_test)

    train_loader = DataLoader(train_dataset, batch_size=BATCH_SIZE, shuffle=True)   # shuffle=True pour mélanger les données à chaque epoch
    val_loader = DataLoader(val_dataset, batch_size=BATCH_SIZE, shuffle=False)       # shuffle=False car on ne veut pas mélanger la validation
    test_loader = DataLoader(test_dataset, batch_size=BATCH_SIZE, shuffle=False)

    # =========================================================================
    # ARCHITECTURE U-NET
    # =========================================================================
    # DoubleConv : le bloc de base de U-Net
    # C'est 2 couches de convolution successives, chacune suivie de BatchNorm + ReLU
    # Pourquoi double ? Chaque bloc extrait des features plus riches
    # - Conv2d(in, out, 3, padding=1) : convolution 3x3, padding=1 garde la même taille
    # - BatchNorm2d : normalise les activations (accélère l'entraînement)
    # - ReLU : fonction d'activation (introduit la non-linéarité)
    class DoubleConv(nn.Module):
        def __init__(self, in_ch, out_ch):
            super().__init__()
            self.conv = nn.Sequential(
                nn.Conv2d(in_ch, out_ch, 3, padding=1),  # 1ère convolution 3x3
                nn.BatchNorm2d(out_ch),                    # Normalisation
                nn.ReLU(inplace=True),                     # Activation (inplace = optimisation mémoire)
                nn.Conv2d(out_ch, out_ch, 3, padding=1),  # 2ème convolution 3x3
                nn.BatchNorm2d(out_ch),                    # 2ème Normalisation
                nn.ReLU(inplace=True)                      # 2ème Activation
            )
        def forward(self, x):
            return self.conv(x)   # Appliquer les 2 convolutions + batchnorm + relu

    # U-Net complet : architecture en forme de "U"
    #
    # Structure :
    # ENCODEUR (gauche)                    DÉCODEUR (droite)
    # enc1: 3→32   ──────skip────────────  dec3 + up3: 32→32 → final: 32→4
    #   ↓ pool                                ↑ up3 (ConvTranspose)
    # enc2: 32→64  ──────skip────────────  dec2 + up2: 64→64
    #   ↓ pool                                ↑ up2 (ConvTranspose)
    # enc3: 64→128 ──────skip────────────  dec1 + up1: 128→128
    #   ↓ pool                                ↑ up1 (ConvTranspose)
    # enc4: 128→256 ────── bottleneck ────
    #
    # - L'encodeur réduit la taille spatiale et augmente les canaux (features)
    # - Le décodeur restaure la taille spatiale et réduit les canaux
    # - Les skip connections concatènent les features de l'encodeur avec le décodeur
    #   pour garder les détails spatiaux perdus lors du pooling
    class UNet(nn.Module):
        def __init__(self, n_classes=NUM_CLASSES):
            super().__init__()
            # --- ENCODEUR (contractant) ---
            # Chaque enc coule : DoubleConv, puis on fait un MaxPool pour réduire la taille de moitié
            self.enc1 = DoubleConv(3, 32)       # 3 canaux (RGB) → 32 features, taille: 128x128
            self.enc2 = DoubleConv(32, 64)      # 32 → 64 features, taille: 64x64
            self.enc3 = DoubleConv(64, 128)     # 64 → 128 features, taille: 32x32
            self.enc4 = DoubleConv(128, 256)    # 128 → 256 features, taille: 16x16 (bottleneck)

            self.pool = nn.MaxPool2d(2)         # MaxPool 2x2 : divise la taille par 2

            # --- DÉCODEUR (expansif) ---
            # ConvTranspose2d = "anti-pooling" : double la taille spatiale
            # C'est l'inverse de la convolution : au lieu de compresser, ça agrandit
            self.up1 = nn.ConvTranspose2d(256, 128, 2, stride=2)  # 16x16 → 32x32
            self.up2 = nn.ConvTranspose2d(128, 64, 2, stride=2)   # 32x32 → 64x64
            self.up3 = nn.ConvTranspose2d(64, 32, 2, stride=2)    # 64x64 → 128x128

            # Décodeurs : reçoivent la concaténation (up + skip) donc le nombre de canaux double
            # ex: up1 produit 128 canaux + skip de enc3 (128 canaux) = 256 canaux en entrée
            self.dec1 = DoubleConv(256, 128)    # 256 (128+128) → 128
            self.dec2 = DoubleConv(128, 64)     # 128 (64+64) → 64
            self.dec3 = DoubleConv(64, 32)      # 64 (32+32) → 32

            # Couche finale : 1x1 convolution qui mappe 32 features vers 4 classes
            self.final = nn.Conv2d(32, n_classes, 1)  # 4 logits (un par classe) pour chaque pixel

        def forward(self, x):
            # --- ENCODEUR ---
            e1 = self.enc1(x)              # Premier bloc : (B, 3, 128, 128) → (B, 32, 128, 128)
            e2 = self.enc2(self.pool(e1))  # Pool + 2ème bloc : (B, 32, 64, 64)
            e3 = self.enc3(self.pool(e2))  # Pool + 3ème bloc : (B, 128, 32, 32)
            e4 = self.enc4(self.pool(e3))  # Pool + bottleneck : (B, 256, 16, 16)

            # --- DÉCODEUR avec SKIP CONNECTIONS ---
            # up1 agrandit e4 de 16→32, puis on concatène avec e3 (skip connection)
            # torch.cat([...], 1) : concatène sur la dimension des canaux (dim=1)
            # dec1 traite la concaténation (256 canaux) → 128 canaux
            d1 = self.dec1(torch.cat([self.up1(e4), e3], 1))  # (B, 128, 32, 32)
            d2 = self.dec2(torch.cat([self.up2(d1), e2], 1))  # (B, 64, 64, 64)
            d3 = self.dec3(torch.cat([self.up3(d2), e1], 1))  # (B, 32, 128, 128)

            # Couche finale : (B, 32, 128, 128) → (B, 4, 128, 128)
            # 4 canaux = 4 scores (logits) par pixel, un pour chaque classe
            return self.final(d3)

    # =========================================================================
    # MODÈLE + OPTIMISEUR
    # =========================================================================
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')  # GPU si disponible, sinon CPU
    print(f'Using device: {device}', flush=True)
    model = UNet().to(device)  # Créer le modèle et le mettre sur le device (GPU/CPU)
    print(f'U-Net created. Parameters: {sum(p.numel() for p in model.parameters() if p.requires_grad):,}', flush=True)

    # CrossEntropyLoss : loss standard pour la classification multi-classes
    # Elle prend les logits (sortie brute du modèle) et les labels entiers
    criterion = nn.CrossEntropyLoss()

    # Adam : optimiseur adaptatif (ajuste le learning rate pour chaque paramètre)
    # lr=1e-4 : learning rate petit pour un entraînement stable
    optimizer = optim.Adam(model.parameters(), lr=1e-4)

    # =========================================================================
    # DICE LOSS (loss complémentaire pour la segmentation)
    # =========================================================================
    # CrossEntropyLoss traite chaque pixel indépendamment, ce qui pose problème
    # quand il y a beaucoup plus de pixels de fond que de formes (déséquilibre).
    # DiceLoss mesure la similarité entre la prédiction et le masque réel :
    #   Dice = 2 * |intersection| / |union|
    # - intersection = pixels correctement prédits (entre prédiction et vérité)
    # - union = tous les pixels prédits ou dans la vérité
    # DiceLoss = 1 - Dice (on minimise)
    # smooth = évite la division par zéro
    class DiceLoss(nn.Module):
        def __init__(self, smooth=1e-6):
            super().__init__()
            self.smooth = smooth
        def forward(self, pred, target):
            pred = torch.softmax(pred, dim=1)          # Convertir les logits en probabilités (somme = 1)
            target_onehot = torch.zeros_like(pred)     # Créer un tenseur vide de même taille que pred
            target_onehot.scatter_(1, target.unsqueeze(1), 1)  # Convertir les labels en one-hot encoding
            # Exemple : label 2 (rectangle) → [0, 0, 1, 0]
            intersection = (pred * target_onehot).sum(dim=(2, 3))  # Somme des produits = intersection pixel par pixel
            union = pred.sum(dim=(2, 3)) + target_onehot.sum(dim=(2, 3))  # Union
            dice = (2. * intersection + self.smooth) / (union + self.smooth)  # Score de Dice
            return 1 - dice.mean()   # Loss = 1 - Dice (on veut maximiser le Dice)

    # =========================================================================
    # MÉTRIQUE IoU (Intersection over Union)
    # =========================================================================
    # IoU est LA métrique standard pour la segmentation :
    #   IoU = |intersection| / |union|
    # - IoU = 1.0 → prédiction parfaite
    # - IoU = 0.0 → aucune intersection
    # On calcule l'IoU séparément pour chaque classe, puis on fait la moyenne
    def iou_score(pred, target, n_classes=NUM_CLASSES, smooth=1e-6):
        pred = torch.argmax(pred, dim=1)   # Convertir les logits en classes prédites (le score max)
        ious = []
        for cls in range(n_classes):       # Calculer l'IoU pour chaque classe
            pred_mask = (pred == cls)       # Masque binaire : True où le modèle prédit cette classe
            target_mask = (target == cls)   # Masque binaire : True où la vérité terrain est cette classe
            intersection = (pred_mask & target_mask).sum().float()  # ET logique = pixels communs
            union = (pred_mask | target_mask).sum().float()          # OU logique = tous les pixels concernés
            ious.append((intersection + smooth) / (union + smooth))
        return torch.stack(ious).mean()    # Moyenne des IoU de toutes les classes

    # =========================================================================
    # BOUCLE D'ENTRAÎNEMENT
    # =========================================================================
    train_losses, val_losses, val_ious = [], [], []   # Historique pour les courbes

    print('Starting training...', flush=True)
    for epoch in range(EPOCHS):
        # --- PHASE D'ENTRAÎNEMENT ---
        print(f'Epoch {epoch+1}/{EPOCHS} - training...', flush=True)
        model.train()    # Met le modèle en mode entraînement (active BatchNorm dropout, etc.)
        epoch_loss = 0.0
        batch_count = 0

        for images_batch, masks_batch in train_loader:
            batch_count += 1
            images_batch = images_batch.to(device)   # Déplacer les données sur GPU/CPU
            masks_batch = masks_batch.to(device)

            optimizer.zero_grad()    # Remettre les gradients à zéro (sinon ils s'accumulent)

            outputs = model(images_batch)  # Forward pass : passer les images dans le modèle
            # Loss combinée : 50% CrossEntropy + 50% DiceLoss
            # Pourquoi combiner ? CrossEntropy gère bien la classification, DiceLoss gère le déséquilibre des classes
            loss = 0.5 * criterion(outputs, masks_batch) + 0.5 * DiceLoss()(outputs, masks_batch)

            loss.backward()     # Backpropagation : calculer les gradients
            optimizer.step()    # Mettre à jour les poids du modèle avec les gradients

            epoch_loss += loss.item()
            if batch_count % 10 == 0:
                print(f'  Batch {batch_count}/{len(train_loader)} - loss: {loss.item():.4f}', flush=True)

        train_losses.append(epoch_loss / len(train_loader))   # Loss moyenne de l'epoch
        print(f'  Train loss: {train_losses[-1]:.4f}', flush=True)

        # --- PHASE DE VALIDATION ---
        # La validation évalue le modèle sur des données qu'il n'a JAMAIS vues pendant l'entraînement
        # Cela permet de détecter le surapprentissage (overfitting)
        model.eval()     # Met le modèle en mode évaluation (désactive BatchNorm, etc.)
        val_loss = 0.0
        val_iou = 0.0
        with torch.no_grad():    # Désactiver le calcul des gradients ( économise de la mémoire)
            for images_batch, masks_batch in val_loader:
                images_batch = images_batch.to(device)
                masks_batch = masks_batch.to(device)
                outputs = model(images_batch)
                loss = 0.5 * criterion(outputs, masks_batch) + 0.5 * DiceLoss()(outputs, masks_batch)
                val_loss += loss.item()
                val_iou += iou_score(outputs, masks_batch).item()

        val_losses.append(val_loss / len(val_loader))
        val_ious.append(val_iou / len(val_loader))
        print(f'Epoch {epoch+1}/{EPOCHS} - Train Loss: {train_losses[-1]:.4f} - Val Loss: {val_losses[-1]:.4f} - Val IoU: {val_ious[-1]:.4f}', flush=True)

    # =========================================================================
    # SAUVEGARDE DES COURBES D'ENTRAÎNEMENT
    # =========================================================================
    # On trace 2 graphiques :
    # 1. Loss (train vs val) : si val_loss augmente alors que train_loss diminue → overfitting
    # 2. IoU (val) : montre l'amélioration de la qualité de la segmentation
    print('Training completed. Saving results...', flush=True)

    plt.figure(figsize=(12, 4))
    plt.subplot(1, 2, 1)
    plt.plot(range(1, EPOCHS+1), train_losses, label='Train Loss')
    plt.plot(range(1, EPOCHS+1), val_losses, label='Val Loss')
    plt.title('Loss - U-Net Segmentation')
    plt.xlabel('Epochs')
    plt.ylabel('Loss')
    plt.legend()
    plt.subplot(1, 2, 2)
    plt.plot(range(1, EPOCHS+1), val_ious, label='Val IoU', color='green')
    plt.title('IoU - U-Net Segmentation')
    plt.xlabel('Epochs')
    plt.ylabel('IoU')
    plt.legend()
    plt.tight_layout()
    plt.savefig(os.path.join(RESULT_DIR, 'unet_training_curves.png'))
    plt.close()
    print(f'Saved: unet_training_curves.png', flush=True)

    # =========================================================================
    # VISUALISATION DES PRÉDICTIONS
    # =========================================================================
    # Pour 6 images du test set, on affiche :
    # - L'image originale (ligne 1)
    # - Le masque réel (ligne 2) = ce qu'on attend
    # - La prédiction du modèle (ligne 3) = ce que le modèle a trouvé
    # Cela permet de voir visuellement si le modèle segmente bien les formes
    def visualize_predictions(model, dataset, num_samples=6):
        print('Generating prediction visualizations...', flush=True)
        model.eval()
        indices = np.random.choice(len(dataset), num_samples, replace=False)  # Choisir 6 images aléatoires
        fig, axes = plt.subplots(3, num_samples, figsize=(num_samples*3, 9))  # Grille 3 lignes x 6 colonnes
        with torch.no_grad():
            for i, idx in enumerate(indices):
                img, true_mask = dataset[idx]
                img_tensor = img.unsqueeze(0).to(device)         # Ajouter la dimension batch : (1, 3, 128, 128)
                pred_mask = torch.argmax(model(img_tensor), dim=1).squeeze().cpu().numpy()  # Prédiction → classe par pixel
                img_np = img.permute(1, 2, 0).numpy()            # Reconvertir en (H, W, C) pour matplotlib

                axes[0, i].imshow(img_np)                        # Image originale
                axes[0, i].set_title('Image')
                axes[0, i].axis('off')

                axes[1, i].imshow(true_mask.numpy(), cmap='tab10', vmin=0, vmax=NUM_CLASSES-1)  # Masque réel
                axes[1, i].set_title('Vrai masque')
                axes[1, i].axis('off')

                axes[2, i].imshow(pred_mask, cmap='tab10', vmin=0, vmax=NUM_CLASSES-1)  # Masque prédit
                axes[2, i].set_title('Prédiction')
                axes[2, i].axis('off')
        plt.tight_layout()
        plt.savefig(os.path.join(RESULT_DIR, 'unet_predictions.png'))
        plt.close()
        print(f'Saved: unet_predictions.png', flush=True)

    visualize_predictions(model, test_dataset)

    # =========================================================================
    # SAUVEGARDE DU MODÈLE
    # =========================================================================
    # Sauvegarder les poids du modèle entraîné pour pouvoir le réutiliser plus tard
    # sans avoir à ré-entraîner (torch.load pour recharger)
    torch.save(model.state_dict(), os.path.join(RESULT_DIR, 'unet_model.pth'))
    print(f'Saved: unet_model.pth', flush=True)

    # =========================================================================
    # ÉVALUATION FINALE SUR LE TEST SET
    # =========================================================================
    # Mesurer les performances finales sur les données de test (jamais vues)
    model.eval()
    test_iou = 0.0
    test_loss = 0.0
    with torch.no_grad():
        for images_batch, masks_batch in test_loader:
            images_batch = images_batch.to(device)
            masks_batch = masks_batch.to(device)
            outputs = model(images_batch)
            loss = 0.5 * criterion(outputs, masks_batch) + 0.5 * DiceLoss()(outputs, masks_batch)
            test_loss += loss.item()
            test_iou += iou_score(outputs, masks_batch).item()
    print(f'\nTest Loss: {test_loss/len(test_loader):.4f} - Test IoU: {test_iou/len(test_loader):.4f}', flush=True)

    print('\nMini-projet U-Net terminé ! Résultats sauvegardés dans resultats/', flush=True)

except Exception as e:
    print(f'ERROR: {e}', flush=True)
    traceback.print_exc()
    sys.exit(1)
