# TP 2 - Réseaux de neurones convolutifs
# Exercice 1 - Classification d'images Fashion-MNIST avec un CNN (PyTorch)

# ============================================
# 1. Importation des bibliothèques
# ============================================

import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, TensorDataset
import torchvision
import torchvision.transforms as transforms
import numpy as np
import matplotlib.pyplot as plt
import os

# ============================================
# 2. Chargement et préparation des données
# ============================================

# Chargement du dataset Fashion-MNIST via PyTorch
DATA_ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'data')
transform = transforms.Compose([transforms.ToTensor()])

train_dataset = torchvision.datasets.FashionMNIST(root=DATA_ROOT, train=True, download=True, transform=transform)
test_dataset = torchvision.datasets.FashionMNIST(root=DATA_ROOT, train=False, download=True, transform=transform)

# Conversion en numpy pour manipulation
train_images = train_dataset.data.numpy().reshape(-1, 28, 28, 1) / 255.0
train_labels = train_dataset.targets.numpy()
test_images = test_dataset.data.numpy().reshape(-1, 28, 28, 1) / 255.0
test_labels = test_dataset.targets.numpy()

print(f"Forme des images d'entraînement : {train_images.shape}")
print(f"Forme des labels d'entraînement : {train_labels.shape}")
print(f"Forme des images de test : {test_images.shape}")
print(f"Forme des labels de test : {test_labels.shape}")

# Conversion en tenseurs PyTorch et one-hot encoding
train_images_tensor = torch.FloatTensor(train_images).permute(0, 3, 1, 2)  # (N, H, W, C) -> (N, C, H, W)
test_images_tensor = torch.FloatTensor(test_images).permute(0, 3, 1, 2)

train_labels_onehot = torch.FloatTensor(np.eye(10)[train_labels])
test_labels_onehot = torch.FloatTensor(np.eye(10)[test_labels])

# DataLoaders
batch_size = 64
train_loader = DataLoader(TensorDataset(train_images_tensor, train_labels_onehot), batch_size=batch_size, shuffle=True)
test_loader = DataLoader(TensorDataset(test_images_tensor, test_labels_onehot), batch_size=batch_size, shuffle=False)

# ============================================
# 3. Construction du modèle CNN
# ============================================

class CNNFashionMNIST(nn.Module):
    def __init__(self):
        super(CNNFashionMNIST, self).__init__()
        self.conv1 = nn.Conv2d(1, 32, kernel_size=3, padding=1)  # 32 filtres, 3x3, ReLU
        self.conv2 = nn.Conv2d(32, 64, kernel_size=3, padding=1)   # 64 filtres, 3x3, ReLU
        self.pool = nn.MaxPool2d(2, 2)                            # MaxPooling 2x2
        self.dropout = nn.Dropout(0.25)
        self.fc1 = nn.Linear(64 * 14 * 14, 128)                # Dense 128 neurones, ReLU
        self.fc2 = nn.Linear(128, 10)                           # Dense sortie 10 neurones, softmax
        self.relu = nn.ReLU()
    
    def forward(self, x):
        x = self.relu(self.conv1(x))
        x = self.relu(self.conv2(x))
        x = self.pool(x)
        x = self.dropout(x)
        x = x.view(-1, 64 * 14 * 14)
        x = self.relu(self.fc1(x))
        x = self.fc2(x)
        return torch.softmax(x, dim=1)

model = CNNFashionMNIST()
print(model)

# ============================================
# 4. Compilation du modèle
# ============================================

criterion = nn.CrossEntropyLoss()
optimizer = optim.Adam(model.parameters())

# ============================================
# 5. Entraînement du modèle
# ============================================

epochs = 10
train_losses, train_accs, val_accs = [], [], []

for epoch in range(epochs):
    model.train()
    running_loss = 0.0
    correct = 0
    total = 0
    
    for images, labels_onehot in train_loader:
        optimizer.zero_grad()
        outputs = model(images)
        loss = criterion(outputs, labels_onehot)
        loss.backward()
        optimizer.step()
        
        running_loss += loss.item()
        _, predicted = torch.max(outputs.data, 1)
        _, true_labels = torch.max(labels_onehot, 1)
        total += labels_onehot.size(0)
        correct += (predicted == true_labels).sum().item()
    
    train_losses.append(running_loss / len(train_loader))
    train_accs.append(correct / total)
    
    # Validation
    model.eval()
    correct = 0
    total = 0
    with torch.no_grad():
        for images, labels_onehot in test_loader:
            outputs = model(images)
            _, predicted = torch.max(outputs.data, 1)
            _, true_labels = torch.max(labels_onehot, 1)
            total += labels_onehot.size(0)
            correct += (predicted == true_labels).sum().item()
    
    val_accs.append(correct / total)
    print(f"Époque {epoch+1}/{epochs} - Loss: {train_losses[-1]:.4f} - Train Acc: {train_accs[-1]:.4f} - Val Acc: {val_accs[-1]:.4f}")

# ============================================
# 6. Évaluation et analyse
# ============================================

model.eval()
correct = 0
total = 0
all_preds = []
all_labels = []

with torch.no_grad():
    for images, labels_onehot in test_loader:
        outputs = model(images)
        _, predicted = torch.max(outputs.data, 1)
        _, true_labels = torch.max(labels_onehot, 1)
        total += labels_onehot.size(0)
        correct += (predicted == true_labels).sum().item()
        all_preds.extend(predicted.numpy())
        all_labels.extend(true_labels.numpy())

test_acc = correct / total
print(f"\nPrécision sur le test set : {test_acc:.4f}")

# Tracé des courbes accuracy et loss
plt.figure(figsize=(12, 4))

plt.subplot(1, 2, 1)
plt.plot(range(1, epochs+1), train_accs, label='Train Accuracy')
plt.plot(range(1, epochs+1), val_accs, label='Validation Accuracy')
plt.title('Accuracy')
plt.xlabel('Époques')
plt.ylabel('Accuracy')
plt.legend()

plt.subplot(1, 2, 2)
plt.plot(range(1, epochs+1), train_losses, label='Train Loss')
plt.title('Loss')
plt.xlabel('Époques')
plt.ylabel('Loss')
plt.legend()

plt.tight_layout()
plt.savefig('resultats/fashion_mnist_training_curves.png')
plt.close()

# Matrice de confusion
from sklearn.metrics import confusion_matrix
import seaborn as sns

class_names = ['T-shirt/top', 'Trouser', 'Pullover', 'Dress', 'Coat',
               'Sandal', 'Shirt', 'Sneaker', 'Bag', 'Ankle boot']

cm = confusion_matrix(all_labels, all_preds)
plt.figure(figsize=(10, 8))
sns.heatmap(cm, annot=True, fmt='d', cmap='Blues',
            xticklabels=class_names, yticklabels=class_names)
plt.title('Matrice de confusion - Fashion-MNIST')
plt.xlabel('Classe prédite')
plt.ylabel('Classe réelle')
plt.savefig('resultats/fashion_mnist_confusion_matrix.png')
plt.close()

print("Exercice 1 terminé ! Les graphiques ont été sauvegardés.")