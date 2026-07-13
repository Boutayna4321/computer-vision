# ============================================================
# Exercice 1 : Réseau VGG simplifié sur le dataset CIFAR-10
# Objectif : Entraîner un CNN inspiré de VGG pour classifier
#            des images 32x32 en 10 catégories.
# ============================================================

import torch                      # Bibliothèque principale de deep learning
import torch.nn as nn             # Modules pour construire les réseaux de neurones
import torch.optim as optim       # Optimiseurs (Adam, SGD, etc.)
from torch.utils.data import DataLoader, TensorDataset  # Chargement et mise en batch
import torchvision                 # Utilitaires pour les jeux de données d'images
import torchvision.transforms as transforms  # transformations d'images
from sklearn.model_selection import train_test_split  # Séparation train/validation
import matplotlib
matplotlib.use('Agg')             # Backend non-interactif pour sauvegarder les figures
import matplotlib.pyplot as plt   # Pour tracer les courbes d'apprentissage
import os                          # Gestion des chemins et dossiers
import numpy as np                 # Manipulation de tableaux numériques

# Répertoire de sauvegarde des résultats (graphiques + modèle)
RESULT_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'resultats')
os.makedirs(RESULT_DIR, exist_ok=True)

import pickle  # Pour charger les fichiers bruts de CIFAR-10 (.p)


# ------------------------------------------------------------
# Fonction de chargement manuel des fichiers pickle CIFAR-10
# ------------------------------------------------------------
def load_cifar10_from_pickle(data_dir):
    """
    Charge les données CIFAR-10 depuis les fichiers pickle officiels.
    Retourne : images et labels d'entraînement, puis de test.
    Les images sont normalisées dans [0, 1] et remises en format HWC.
    """
    train_images, train_labels = [], []
    # CIFAR-10 est divisé en 5 lots d'entraînement
    for i in range(1, 6):
        with open(os.path.join(data_dir, 'cifar-10-batches-py', f'data_batch_{i}'), 'rb') as f:
            batch = pickle.load(f, encoding='bytes')
            train_images.append(batch[b'data'])           # Données brutes (N, 3072)
            train_labels.extend(batch[b'labels'])         # Étiquettes (0-9)

    # Concaténation : aplati -> (N, 3, 32, 32), transposé en (N, 32, 32, 3) HWC, puis normalisation /255
    train_images = np.concatenate(train_images, axis=0).reshape(-1, 3, 32, 32).transpose(0, 2, 3, 1) / 255.0
    train_labels = np.array(train_labels)
    
    # Chargement du batch de test (un seul fichier)
    with open(os.path.join(data_dir, 'cifar-10-batches-py', 'test_batch'), 'rb') as f:
        test_batch = pickle.load(f, encoding='bytes')
        test_images = test_batch[b'data'].reshape(-1, 3, 32, 32).transpose(0, 2, 3, 1) / 255.0
        test_labels = np.array(test_batch[b'labels'])
    
    return train_images, train_labels, test_images, test_labels


# ------------------------------------------------------------
# Chargement et préparation des données
# ------------------------------------------------------------

# Chemin vers le dossier contenant les fichiers pickle CIFAR-10
DATA_DIR = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'data'))
train_images, train_labels, test_images, test_labels = load_cifar10_from_pickle(DATA_DIR)

# Séparation du jeu d'entraînement en train (80%) et validation (20%)
# random_state=42 garantit la reproductibilité
train_images, val_images, train_labels, val_labels = train_test_split(
    train_images, train_labels, test_size=0.2, random_state=42
)

print(f"Train: {train_images.shape[0]}, Val: {val_images.shape[0]}, Test: {test_images.shape[0]}")

# Conversion en tenseurs PyTorch avec permutation des canaux :
# De (N, H, W, C) [HWC] vers (N, C, H, W) [CHW] requis par PyTorch
train_images_tensor = torch.FloatTensor(train_images).permute(0, 3, 1, 2)
val_images_tensor   = torch.FloatTensor(val_images).permute(0, 3, 1, 2)
test_images_tensor  = torch.FloatTensor(test_images).permute(0, 3, 1, 2)

# Conversion des labels en tenseurs entiers longs
train_labels_tensor = torch.LongTensor(train_labels)
val_labels_tensor   = torch.LongTensor(val_labels)
test_labels_tensor  = torch.LongTensor(test_labels)

# Création des DataLoaders : mini-batches de 64 images, mélangées pour l'entraînement
batch_size = 64
train_loader = DataLoader(TensorDataset(train_images_tensor, train_labels_tensor),
                          batch_size=batch_size, shuffle=True)
val_loader   = DataLoader(TensorDataset(val_images_tensor, val_labels_tensor),
                          batch_size=batch_size, shuffle=False)
test_loader  = DataLoader(TensorDataset(test_images_tensor, test_labels_tensor),
                          batch_size=batch_size, shuffle=False)


# ------------------------------------------------------------
# Définition de l'architecture du réseau VGG simplifié
# ------------------------------------------------------------
class VGG_CIFAR10(nn.Module):
    """
    Réseau de neurones convolutionnel inspiré de VGG.
    Architecture :
        - 6 couches de convolution 3x3 (avec padding=1 pour garder la taille)
        - 3 couches de MaxPooling 2x2 (réduisent la taille spatiale)
        - 1 couche entièrement connectée (128*4*4 -> 512)
        - 1 couche de sortie (512 -> 10 classes)
        - Dropout appliqué après chaque bloc pour la régularisation
    """
    def __init__(self):
        super(VGG_CIFAR10, self).__init__()
        # Bloc 1 : 3 canaux -> 32 filtres (deux convolutions 3x3)
        self.conv1 = nn.Conv2d(3, 32, kernel_size=3, padding=1)
        self.conv2 = nn.Conv2d(32, 32, kernel_size=3, padding=1)

        # Bloc 2 : 32 canaux -> 64 filtres (deux convolutions 3x3)
        self.conv3 = nn.Conv2d(32, 64, kernel_size=3, padding=1)
        self.conv4 = nn.Conv2d(64, 64, kernel_size=3, padding=1)

        # Bloc 3 : 64 canaux -> 128 filtres (deux convolutions 3x3)
        self.conv5 = nn.Conv2d(64, 128, kernel_size=3, padding=1)
        self.conv6 = nn.Conv2d(128, 128, kernel_size=3, padding=1)

        # Pooling maximal : réduit la hauteur et la largeur par 2
        self.pool = nn.MaxPool2d(2, 2)

        # Dropout : désactive aléatoirement 25% des neurones pour éviter le surapprentissage
        self.dropout = nn.Dropout(0.25)

        # Couches entièrement connectées (fully connected)
        # Après 3 poolings successifs : 32 -> 16 -> 8 -> 4 (d'où 128*4*4)
        self.fc1 = nn.Linear(128 * 4 * 4, 512)  # Aplatissement puis projection
        self.fc2 = nn.Linear(512, 10)            # 10 classes CIFAR-10

        # Fonction d'activation ReLU (Rectified Linear Unit)
        self.relu = nn.ReLU()

    def forward(self, x):
        """
        Propagation avant (forward pass) :
        Définit comment les données traversent les couches du réseau.
        """
        # ----- Bloc 1 -----
        x = self.relu(self.conv1(x))  # Convolution + ReLU
        x = self.relu(self.conv2(x))  # Convolution + ReLU
        x = self.pool(x)              # Réduction spatiale (32 -> 16)
        x = self.dropout(x)           # Régularisation

        # ----- Bloc 2 -----
        x = self.relu(self.conv3(x))  # Convolution + ReLU
        x = self.relu(self.conv4(x))  # Convolution + ReLU
        x = self.pool(x)              # (16 -> 8)
        x = self.dropout(x)

        # ----- Bloc 3 -----
        x = self.relu(self.conv5(x))  # Convolution + ReLU
        x = self.relu(self.conv6(x))  # Convolution + ReLU
        x = self.pool(x)              # (8 -> 4)
        x = self.dropout(x)

        # Passage en couches entièrement connectées
        # Aplatissement du tenseur (N, 128, 4, 4) -> (N, 128*4*4)
        x = x.view(-1, 128 * 4 * 4)
        x = self.relu(self.fc1(x))    # Couche cachée + ReLU
        x = self.dropout(x)           # Régularisation
        x = self.fc2(x)               # Couche de sortie (logits)
        return x


# ------------------------------------------------------------
# Initialisation du modèle, de la perte et de l'optimiseur
# ------------------------------------------------------------
model = VGG_CIFAR10()              # Instanciation du réseau
print(model)                       # Affichage de l'architecture et du nombre de paramètres

# Fonction de perte : entropie croisée pour classification multi-classes
criterion = nn.CrossEntropyLoss()

# Optimiseur Adam avec le taux d'apprentissage par défaut (lr=0.001)
optimizer = optim.Adam(model.parameters())

# Nombre d'époques (passes complètes sur tout le jeu d'entraînement)
epochs = 20
train_losses, train_accs, val_accs = [], [], []  # Historiques pour le tracé


# ------------------------------------------------------------
# Boucle d'entraînement
# ------------------------------------------------------------
for epoch in range(epochs):
    # ----- Phase d'entraînement -----
    model.train()                   # Active lesDropout/BatchNorm pour l'entraînement
    running_loss = 0.0              # Somme des pertes sur le batch
    correct = 0                     # Nombre de prédictions correctes
    total = 0                       # Nombre total d'échantillons

    for images, labels in train_loader:
        optimizer.zero_grad()       # Remet à zéro les gradients accumulés
        outputs = model(images)     # Propagation avant : prédictions du modèle
        loss = criterion(outputs, labels)  # Calcul de la perte (erreur)
        loss.backward()             # Rétropropagation : calcul des gradients
        optimizer.step()            # Mise à jour des poids

        # Accumulation pour les statistiques
        running_loss += loss.item()
        _, predicted = torch.max(outputs.data, 1)  # Classe prédite (softmax implicit)
        total += labels.size(0)
        correct += (predicted == labels).sum().item()

    # Moyenne de la perte et précision sur l'ensemble d'entraînement
    train_losses.append(running_loss / len(train_loader))
    train_accs.append(correct / total)

    # ----- Phase de validation (sans mise à jour des poids) -----
    model.eval()                    # Désactive Dropout pour l'évaluation
    correct = 0
    total = 0
    with torch.no_grad():           # Pas de calcul de gradients pour gagner de la mémoire
        for images, labels in val_loader:
            outputs = model(images)
            _, predicted = torch.max(outputs.data, 1)
            total += labels.size(0)
            correct += (predicted == labels).sum().item()

    val_accs.append(correct / total)
    # Affichage de la progression pour l'époque courante
    print(f"Époque {epoch+1}/{epochs} - Loss: {train_losses[-1]:.4f} "
          f"- Train Acc: {train_accs[-1]:.4f} - Val Acc: {val_accs[-1]:.4f}")


# ------------------------------------------------------------
# Évaluation finale sur le jeu de test (jamais vu pendant l'entraînement)
# ------------------------------------------------------------
model.eval()                        # Mode évaluation
correct = 0
total = 0
with torch.no_grad():
    for images, labels in test_loader:
        outputs = model(images)
        _, predicted = torch.max(outputs.data, 1)
        total += labels.size(0)
        correct += (predicted == labels).sum().item()

test_acc = correct / total
print(f"\nPrécision finale sur le test set : {test_acc:.4f}")


# ------------------------------------------------------------
# Visualisation des courbes d'apprentissage
# ------------------------------------------------------------
plt.figure(figsize=(12, 4))

# Graphique 1 : Précision Train vs Validation
plt.subplot(1, 2, 1)
plt.plot(range(1, epochs+1), train_accs, label='Train Accuracy')  # Précision entraînement
plt.plot(range(1, epochs+1), val_accs, label='Validation Accuracy')  # Précision validation
plt.title('Accuracy - VGG CIFAR-10')
plt.xlabel('Époques')
plt.ylabel('Accuracy')
plt.legend()

# Graphique 2 : Perte d'entraînement
plt.subplot(1, 2, 2)
plt.plot(range(1, epochs+1), train_losses, label='Train Loss')
plt.title('Loss - VGG CIFAR-10')
plt.xlabel('Époques')
plt.ylabel('Loss')
plt.legend()

# Sauvegarde de la figure dans le dossier de résultats
plt.tight_layout()
plt.savefig(os.path.join(RESULT_DIR, 'vgg_training_curves.png'))
plt.close()


# ------------------------------------------------------------
# Sauvegarde des poids du modèle entraîné
# ------------------------------------------------------------
torch.save(model.state_dict(), os.path.join(RESULT_DIR, 'vgg_cifar10_model.pth'))

print("Exercice 1 terminé ! Les graphiques ont été sauvegardés.")
