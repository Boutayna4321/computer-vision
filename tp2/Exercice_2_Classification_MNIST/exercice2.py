# TP 2 - Réseaux de neurones convolutifs
# Exercice 2 - Classification d'images MNIST avec un CNN (PyTorch)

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
from sklearn.metrics import confusion_matrix
import seaborn as sns
import os

# ============================================
# 2. Chargement et préparation des données
# ============================================

# Chargement du dataset MNIST via PyTorch
DATA_ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'data')
transform = transforms.Compose([transforms.ToTensor()])

full_train_dataset = torchvision.datasets.MNIST(root=DATA_ROOT, train=True, download=True, transform=transform)
test_dataset = torchvision.datasets.MNIST(root=DATA_ROOT, train=False, download=True, transform=transform)

# Conversion en numpy
train_images_all = full_train_dataset.data.numpy().reshape(-1, 28, 28, 1) / 255.0
train_labels_all = full_train_dataset.targets.numpy()
test_images = test_dataset.data.numpy().reshape(-1, 28, 28, 1) / 255.0
test_labels = test_dataset.targets.numpy()

print(f"Forme des images d'entraînement : {train_images_all.shape}")
print(f"Forme des labels d'entraînement : {train_labels_all.shape}")

# Séparation train/validation : 54000 train, 6000 validation
train_images = train_images_all[:54000]
train_labels = train_labels_all[:54000]
val_images = train_images_all[54000:]
val_labels = train_labels_all[54000:]

print(f"Forme après séparation - Train : {train_images.shape}")
print(f"Forme après séparation - Validation : {val_images.shape}")
print(f"Forme après séparation - Test : {test_images.shape}")

# Conversion en tenseurs PyTorch
train_images_tensor = torch.FloatTensor(train_images).permute(0, 3, 1, 2)
val_images_tensor = torch.FloatTensor(val_images).permute(0, 3, 1, 2)
test_images_tensor = torch.FloatTensor(test_images).permute(0, 3, 1, 2)

train_labels_tensor = torch.LongTensor(train_labels)
val_labels_tensor = torch.LongTensor(val_labels)
test_labels_tensor = torch.LongTensor(test_labels)

# DataLoaders
batch_size = 128
train_loader = DataLoader(TensorDataset(train_images_tensor, train_labels_tensor), batch_size=batch_size, shuffle=True)
val_loader = DataLoader(TensorDataset(val_images_tensor, val_labels_tensor), batch_size=batch_size, shuffle=False)
test_loader = DataLoader(TensorDataset(test_images_tensor, test_labels_tensor), batch_size=batch_size, shuffle=False)

# ============================================
# 3. Data Augmentation
# ============================================

# Création d'un transform avec augmentation
augment_transform = transforms.Compose([
    transforms.ToPILImage(),
    transforms.RandomRotation(15),          # rotation légère (15°)
    transforms.RandomAffine(0, translate=(0.1, 0.1)),  # translation (10%)
    transforms.RandomAffine(0, scale=(0.9, 1.1)),      # zoom (±10%)
    transforms.ToTensor()
])

# L'augmentation permet d'éviter l'overfitting et rend le modèle plus robuste
print("\nL'augmentation de données permet de générer des variations artificielles")
print("des images d'entraînement pour améliorer la généralisation.")

# ============================================
# 4. Définition du modèle CNN
# ============================================

class CNNMNIST(nn.Module):
    def __init__(self):
        super(CNNMNIST, self).__init__()
        # Bloc 1 : Conv2D (32 filtres, 3×3, ReLU) → BatchNormalization → MaxPooling2D → Dropout (0.25)
        self.conv1 = nn.Conv2d(1, 32, kernel_size=3, padding=1)
        self.bn1 = nn.BatchNorm2d(32)
        
        # Bloc 2 : Conv2D (64 filtres, 3×3, ReLU) → BatchNormalization → MaxPooling2D → Dropout (0.25)
        self.conv2 = nn.Conv2d(32, 64, kernel_size=3, padding=1)
        self.bn2 = nn.BatchNorm2d(64)
        
        # Bloc 3 (Optionnel) : Conv2D (128 filtres, 3×3, ReLU) → BatchNormalization → MaxPooling2D → Dropout (0.25)
        self.conv3 = nn.Conv2d(64, 128, kernel_size=3, padding=1)
        self.bn3 = nn.BatchNorm2d(128)
        
        self.pool = nn.MaxPool2d(2, 2)
        self.dropout = nn.Dropout(0.25)
        self.fc1 = nn.Linear(128 * 3 * 3, 128)
        self.fc2 = nn.Linear(128, 10)
        self.relu = nn.ReLU()
    
    def forward(self, x):
        x = self.relu(self.bn1(self.conv1(x)))
        x = self.pool(x)
        x = self.dropout(x)
        
        x = self.relu(self.bn2(self.conv2(x)))
        x = self.pool(x)
        x = self.dropout(x)
        
        x = self.relu(self.bn3(self.conv3(x)))
        x = self.pool(x)
        x = self.dropout(x)
        
        x = x.view(-1, 128 * 3 * 3)
        x = self.relu(self.fc1(x))
        x = self.fc2(x)
        return x

model = CNNMNIST()
print(model)

# ============================================
# 5. Compilation du modèle
# ============================================

criterion = nn.CrossEntropyLoss()
optimizer = optim.Adam(model.parameters())

# ============================================
# 6. Entraînement et validation
# ============================================

epochs = 10
train_losses, train_accs, val_accs = [], [], []

for epoch in range(epochs):
    model.train()
    running_loss = 0.0
    correct = 0
    total = 0
    
    for images, labels in train_loader:
        optimizer.zero_grad()
        outputs = model(images)
        loss = criterion(outputs, labels)
        loss.backward()
        optimizer.step()
        
        running_loss += loss.item()
        _, predicted = torch.max(outputs.data, 1)
        total += labels.size(0)
        correct += (predicted == labels).sum().item()
    
    train_losses.append(running_loss / len(train_loader))
    train_accs.append(correct / total)
    
    # Validation
    model.eval()
    correct = 0
    total = 0
    with torch.no_grad():
        for images, labels in val_loader:
            outputs = model(images)
            _, predicted = torch.max(outputs.data, 1)
            total += labels.size(0)
            correct += (predicted == labels).sum().item()
    
    val_accs.append(correct / total)
    print(f"Époque {epoch+1}/{epochs} - Loss: {train_losses[-1]:.4f} - Train Acc: {train_accs[-1]:.4f} - Val Acc: {val_accs[-1]:.4f}")

# ============================================
# 7. Évaluation sur le jeu de test
# ============================================

model.eval()
correct = 0
total = 0
all_preds = []
all_labels = []

with torch.no_grad():
    for images, labels in test_loader:
        outputs = model(images)
        _, predicted = torch.max(outputs.data, 1)
        total += labels.size(0)
        correct += (predicted == labels).sum().item()
        all_preds.extend(predicted.numpy())
        all_labels.extend(labels.numpy())

test_acc = correct / total
print(f"\nPrécision finale sur le test set : {test_acc:.4f}")

# Affichage des courbes loss et accuracy
plt.figure(figsize=(12, 4))

plt.subplot(1, 2, 1)
plt.plot(range(1, epochs+1), train_accs, label='Train Accuracy')
plt.plot(range(1, epochs+1), val_accs, label='Validation Accuracy')
plt.title('Accuracy - MNIST')
plt.xlabel('Époques')
plt.ylabel('Accuracy')
plt.legend()

plt.subplot(1, 2, 2)
plt.plot(range(1, epochs+1), train_losses, label='Train Loss')
plt.title('Loss - MNIST')
plt.xlabel('Époques')
plt.ylabel('Loss')
plt.legend()

plt.tight_layout()
plt.savefig('resultats/mnist_training_curves.png')
plt.close()

# Affichage de quelques images mal classées
all_preds = np.array(all_preds)
all_labels = np.array(all_labels)
misclassified = np.where(all_preds != all_labels)[0]
print(f"\nNombre d'images mal classées : {len(misclassified)}")

plt.figure(figsize=(10, 10))
class_names = [str(i) for i in range(10)]
for i in range(min(9, len(misclassified))):
    idx = misclassified[i]
    plt.subplot(3, 3, i+1)
    plt.imshow(test_images[idx].reshape(28, 28), cmap='gray')
    plt.title(f"Prédit: {all_preds[idx]}, Réel: {all_labels[idx]}")
    plt.axis('off')
plt.suptitle('Images mal classées - MNIST')
plt.savefig('resultats/mnist_misclassified.png')
plt.close()

print("Exercice 2 terminé ! Les graphiques ont été sauvegardés.")

# ============================================
# 8. Expérimentation (facultative)
# ============================================

print("\n=== Expérimentations ===")

# Variante sans Dropout
class CNNMNISTNoDropout(nn.Module):
    def __init__(self):
        super(CNNMNISTNoDropout, self).__init__()
        self.conv1 = nn.Conv2d(1, 32, kernel_size=3, padding=1)
        self.bn1 = nn.BatchNorm2d(32)
        self.conv2 = nn.Conv2d(32, 64, kernel_size=3, padding=1)
        self.bn2 = nn.BatchNorm2d(64)
        self.pool = nn.MaxPool2d(2, 2)
        self.fc1 = nn.Linear(64 * 7 * 7, 128)
        self.fc2 = nn.Linear(128, 10)
        self.relu = nn.ReLU()
    
    def forward(self, x):
        x = self.relu(self.bn1(self.conv1(x)))
        x = self.pool(x)
        x = self.relu(self.bn2(self.conv2(x)))
        x = self.pool(x)
        x = x.view(-1, 64 * 7 * 7)
        x = self.relu(self.fc1(x))
        x = self.fc2(x)
        return x

model_no_dropout = CNNMNISTNoDropout()
optimizer_no_dropout = optim.Adam(model_no_dropout.parameters())

print("\nEntraînement du modèle sans Dropout...")
train_loader_small = DataLoader(TensorDataset(train_images_tensor, train_labels_tensor), batch_size=batch_size, shuffle=True)

for epoch in range(5):
    model_no_dropout.train()
    for images, labels in train_loader_small:
        optimizer_no_dropout.zero_grad()
        outputs = model_no_dropout(images)
        loss = criterion(outputs, labels)
        loss.backward()
        optimizer_no_dropout.step()

model_no_dropout.eval()
correct = 0
total = 0
with torch.no_grad():
    for images, labels in test_loader:
        outputs = model_no_dropout(images)
        _, predicted = torch.max(outputs.data, 1)
        total += labels.size(0)
        correct += (predicted == labels).sum().item()
acc_no_dropout = correct / total
print(f"Précision sans Dropout : {acc_no_dropout:.4f}")

# Variante avec plus de filtres
class CNNMNISTMoreFilters(nn.Module):
    def __init__(self):
        super(CNNMNISTMoreFilters, self).__init__()
        self.conv1 = nn.Conv2d(1, 64, kernel_size=3, padding=1)
        self.bn1 = nn.BatchNorm2d(64)
        self.conv2 = nn.Conv2d(64, 128, kernel_size=3, padding=1)
        self.bn2 = nn.BatchNorm2d(128)
        self.pool = nn.MaxPool2d(2, 2)
        self.dropout = nn.Dropout(0.25)
        self.fc1 = nn.Linear(128 * 7 * 7, 128)
        self.fc2 = nn.Linear(128, 10)
        self.relu = nn.ReLU()
    
    def forward(self, x):
        x = self.relu(self.bn1(self.conv1(x)))
        x = self.pool(x)
        x = self.dropout(x)
        x = self.relu(self.bn2(self.conv2(x)))
        x = self.pool(x)
        x = self.dropout(x)
        x = x.view(-1, 128 * 7 * 7)
        x = self.relu(self.fc1(x))
        x = self.fc2(x)
        return x

model_more_filters = CNNMNISTMoreFilters()
optimizer_more_filters = optim.Adam(model_more_filters.parameters())

print("\nEntraînement du modèle avec plus de filtres...")
for epoch in range(5):
    model_more_filters.train()
    for images, labels in train_loader_small:
        optimizer_more_filters.zero_grad()
        outputs = model_more_filters(images)
        loss = criterion(outputs, labels)
        loss.backward()
        optimizer_more_filters.step()

model_more_filters.eval()
correct = 0
total = 0
with torch.no_grad():
    for images, labels in test_loader:
        outputs = model_more_filters(images)
        _, predicted = torch.max(outputs.data, 1)
        total += labels.size(0)
        correct += (predicted == labels).sum().item()
acc_more_filters = correct / total
print(f"Précision avec plus de filtres : {acc_more_filters:.4f}")

print("\n=== Comparaison des modèles ===")
print(f"Modèle de base (avec Dropout 0.25/0.5) : {test_acc:.4f}")
print(f"Modèle sans Dropout : {acc_no_dropout:.4f}")
print(f"Modèle avec plus de filtres : {acc_more_filters:.4f}")