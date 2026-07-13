# ============================================================
# Exercice 2 : Transfer Learning - Classification Chats vs Chiens
# Objectif : Comparer 4 architectures pré-entraînées (VGG16,
#            MobileNetV2, ResNet50, EfficientNetB0) en figeant
#            les couches de base et en entraînant seulement la
#            tête de classification sur un nouveau problème
#            binaire (classe 0 = chat, classe 1 = chien).
# ============================================================

import torch                      # Bibliothèque principale de deep learning
import torch.nn as nn             # Modules pour les réseaux de neurones
import torch.optim as optim       # Optimiseur Adam
from torch.utils.data import DataLoader, TensorDataset  # Chargement et mise en batch
import torchvision.transforms as transforms  # Prétraitement d'images
from torchvision.models import vgg16_bn, mobilenet_v2, resnet50, efficientnet_b0  # Modèles pré-entraînés
from sklearn.model_selection import train_test_split  # Séparation train/val/test
from sklearn.metrics import precision_score, recall_score, f1_score, roc_auc_score, roc_curve  # Métriques de classification
import matplotlib
matplotlib.use('Agg')             # Backend non-interactif pour sauvegarder les figures
import matplotlib.pyplot as plt   # Tracé des courbes et ROC
import numpy as np                 # Manipulation de tableaux
import os                          # Gestion des chemins

# Répertoire de sauvegarde des modèles et graphiques
RESULT_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'resultats')
os.makedirs(RESULT_DIR, exist_ok=True)

# Taille des images redimensionnées pour les modèles pré-entraînés (224x224)
IMG_SIZE = 224
# Taille des mini-batches
BATCH_SIZE = 32

# ------------------------------------------------------------
# Chargement du dataset (version synthétique de démonstration)
# ------------------------------------------------------------
def load_sample_images(num_per_class=500):
    """
    Génère un dataset synthétique de démonstration si le dataset
    Cats vs Dogs original n'est pas disponible.
    Chaque image est un tenseur aléatoire 3x224x224.
    """
    all_images = []
    all_labels = []
    
    print("Dataset non disponible - utilisation de données synthétiques pour démonstration")
    # Génération de num_per_class images aléatoires pour la classe 0 (chats)
    for i in range(num_per_class):
        img = torch.rand(3, IMG_SIZE, IMG_SIZE)  # Image RGB aléatoire normalisée [0,1]
        all_images.append(img)
        all_labels.append(0)
    # Génération de num_per_class images aléatoires pour la classe 1 (chiens)
    for i in range(num_per_class):
        img = torch.rand(3, IMG_SIZE, IMG_SIZE)
        all_images.append(img)
        all_labels.append(1)
    
    return torch.stack(all_images), torch.FloatTensor(all_labels)

print("Chargement des données cats vs dogs...")
images, labels = load_sample_images(500)  # 500 images par classe
print(f"Dataset chargé: {images.shape[0]} images")

# ------------------------------------------------------------
# Séparation du dataset en train / validation / test
# ------------------------------------------------------------

# Première séparation : 80% train, 20% temporaire (val + test)
X_train, X_temp, y_train, y_temp = train_test_split(
    images.numpy(), labels.numpy(), test_size=0.2, random_state=42
)
# Deuxième séparation : le 20% temporaire est splité en 50% val / 50% test
# Donc : 80% train, 10% val, 10% test
X_val, X_test, y_val, y_test = train_test_split(
    X_temp, y_temp, test_size=0.5, random_state=42
)

# Conversion en tenseurs PyTorch
X_train = torch.FloatTensor(X_train)
X_val   = torch.FloatTensor(X_val)
X_test  = torch.FloatTensor(X_test)
y_train = torch.FloatTensor(y_train)
y_val   = torch.FloatTensor(y_val)
y_test  = torch.FloatTensor(y_test)

# Création du DataLoader d'entraînement (mélangé chaque époque)
train_dataset = TensorDataset(X_train, y_train)
train_loader = DataLoader(train_dataset, batch_size=BATCH_SIZE, shuffle=True)

# ------------------------------------------------------------
# Définition des architectures pré-entraînées à comparer
# ------------------------------------------------------------
architectures = {
    'VGG16': vgg16_bn,
    'MobileNetV2': mobilenet_v2,
    'ResNet50': resnet50,
    'EfficientNetB0': efficientnet_b0
}

# ------------------------------------------------------------
# Construction du modèle de transfer learning
# ------------------------------------------------------------
def build_transfer_model(base_arch_fn, name):
    """
    Construit un modèle de transfer learning pour une classification binaire.
    
    Étapes :
    1. Charger le modèle pré-entraîné avec les poids ImageNet.
    2. Figer (freeze) tous les paramètres de l'extracteur de features.
    3. Remplacer la tête de classification par une nouvelle tête
       adaptée à notre problème binaire (1 sortie avec BCE).
    4. Retourner le modèle et les paramètres entraînables (la tête seulement).
    """
    # Chargement du modèle avec les poids pré-entraînés sur ImageNet
    model = base_arch_fn(weights='DEFAULT')
   
    # Gel de tous les paramètres : on ne mettra à jour que la tête
    for param in model.parameters():
        param.requires_grad = False
    
    # Adaptation de la tête de classification selon l'architecture
    if name == 'EfficientNetB0':
        # EfficientNetB0 a un classifieur de type Sequential, on remplace la dernière couche Linear
        model.classifier[1] = nn.Linear(model.classifier[1].in_features, 1)  # 1 sortie pour binaire
        trainable_params = model.classifier.parameters()  # Seuls ces paramètres seront mis à jour
    elif name == 'MobileNetV2':
        # MobileNetV2 : même structure, classifieur[1] est la couche Linear finale
        model.classifier[1] = nn.Linear(model.classifier[1].in_features, 1)
        trainable_params = model.classifier.parameters()
    elif name == 'VGG16':
        # VGG16 : le classifieur est un Sequential complet (6 couches)
        # On le remplace entièrement par une nouvelle tête
        model.classifier = nn.Sequential(
            nn.Linear(512 * 7 * 7, 256),  # Réduction de dimension après aplatissement
            nn.ReLU(),                      # Activation
            nn.Dropout(0.5),                # Régularisation
            nn.Linear(256, 1)               # Sortie binaire
        )
        trainable_params = model.classifier.parameters()
    else:
        # Cas par défaut pour ResNet50 et autres architectures avec 'fc'
        # ResNet50 utilise une couche 'fc' (fully connected) comme tête
        model.fc = nn.Sequential(
            nn.Linear(2048, 256),   # Réduction depuis 2048 features
            nn.ReLU(),
            nn.Dropout(0.5),
            nn.Linear(256, 1)       # Sortie binaire
        )
        trainable_params = model.fc.parameters()
    
    return model, trainable_params


# ------------------------------------------------------------
# Comparaison des architectures
# ------------------------------------------------------------
results = {}

for name in ['VGG16', 'MobileNetV2', 'ResNet50', 'EfficientNetB0']:
    print(f"\n{'='*50}")
    print(f"Entraînement avec {name}")
    print('='*50)
    
    # Construction du modèle avec transfer learning
    model, trainable_params = build_transfer_model(architectures[name], name)

    # Fonction de perte : BCEWithLogitsLoss combine BCE et Sigmoid pour la stabilité numérique
    criterion = nn.BCEWithLogitsLoss()
    # Optimiseur Adam avec un faible learning rate (adapté au fine-tuning)
    optimizer = optim.Adam(trainable_params, lr=0.0001)
    
    train_losses, train_accs, val_accs = [], [], []
    
    # Entraînement sur 5 époques seulement (tête de classification uniquement)
    for epoch in range(5):
        # ----- Phase d'entraînement -----
        model.train()                   # Active Dropout pour l'entraînement
        running_loss = 0.0
        correct = 0
        total = 0
        
        for images_batch, labels_batch in train_loader:
            optimizer.zero_grad()       # Remet à zéro les gradients
            outputs = model(images_batch).squeeze()  # Propagation avant + suppression de la dimension superflue
            loss = criterion(outputs, labels_batch)   # Calcul de la perte
            loss.backward()             # Rétropropagation des gradients
            optimizer.step()            # Mise à jour des poids (seulement la tête)
            
            running_loss += loss.item()
            # Classification binaire : sigmoid > 0.5 -> classe 1, sinon classe 0
            predicted = (torch.sigmoid(outputs) > 0.5).float()
            total += labels_batch.size(0)
            correct += (predicted == labels_batch).sum().item()
        
        # Moyennes sur l'ensemble d'entraînement
        train_losses.append(running_loss / len(train_loader))
        train_accs.append(correct / total)
        
        # ----- Phase de validation -----
        model.eval()                    # Désactive Dropout
        with torch.no_grad():           # Pas de calcul de gradients
            val_outputs = model(X_val).squeeze()
            val_preds = (torch.sigmoid(val_outputs) > 0.5).float()
            val_acc = (val_preds == y_val).sum().item() / len(y_val)
            val_accs.append(val_acc)
        
        # Affichage de la progression
        print(f"Epoch {epoch+1}/5 - Loss: {train_losses[-1]:.4f} - "
              f"Train Acc: {train_accs[-1]:.4f} - Val Acc: {val_accs[-1]:.4f}")
    
    # Sauvegarde des poids du modèle entraîné
    torch.save(model.state_dict(), os.path.join(RESULT_DIR, f'{name.lower()}_model.pth'))
    
    # Tracé des courbes d'accuracy pour ce modèle
    plt.figure()
    plt.plot(range(1, 6), train_accs, label='Train Accuracy')
    plt.plot(range(1, 6), val_accs, label='Val Accuracy')
    plt.title(f'{name} - Accuracy')
    plt.legend()
    plt.savefig(os.path.join(RESULT_DIR, f'{name.lower()}_accuracy.png'))
    plt.close()


# ------------------------------------------------------------
# Évaluation finale sur le jeu de test et comparaison
# ------------------------------------------------------------
def evaluate_model(model, X_test, y_test, name):
    """
    Évalue un modèle sur le jeu de test et calcule plusieurs métriques.
    Génère également la courbe ROC et sauvegarde le graphique.
    
    Métriques calculées :
    - Accuracy : proportion de prédictions correctes
    - Precision : proportion de vrais positifs parmi les prédictions positives
    - Recall : proportion de vrais positifs détectés parmi tous les positifs réels
    - F1-Score : moyenne harmonique entre précision et recall
    - AUC : aire sous la courbe ROC (capacité de discrimination)
    """
    model.eval()
    with torch.no_grad():
        outputs = model(X_test).squeeze()
        probs = torch.sigmoid(outputs).numpy()      # Probabilités entre 0 et 1
        preds = (probs > 0.5).astype(int)           # Seuil à 0.5 pour la classe
    
    accuracy = np.mean(preds == y_test.numpy())
    precision = precision_score(y_test.numpy(), preds)
    recall = recall_score(y_test.numpy(), preds)
    f1 = f1_score(y_test.numpy(), preds)
    auc = roc_auc_score(y_test.numpy(), probs)
    
    # Calcul des points de la courbe ROC
    fpr, tpr, _ = roc_curve(y_test.numpy(), probs)
    
    # Tracé et sauvegarde de la courbe ROC
    plt.figure()
    plt.plot(fpr, tpr, label=f'ROC Curve (AUC = {auc:.4f})')  # TPR vs FPR
    plt.plot([0,1], [0,1], 'k--')                              # Diagonale de référence (AUC = 0.5)
    plt.xlabel('False Positive Rate')     # Taux de faux positifs
    plt.ylabel('True Positive Rate')      # Taux de vrais positifs (rappel)
    plt.title(f'ROC Curve - {name}')
    plt.legend()
    plt.savefig(os.path.join(RESULT_DIR, f'{name.lower()}_roc.png'))
    plt.close()
    
    return {'accuracy': accuracy, 'precision': precision, 'recall': recall, 'f1': f1, 'auc': auc}


print("\nComparaison des modèles sur le test set:")
print("="*60)

for name in ['VGG16', 'MobileNetV2', 'ResNet50', 'EfficientNetB0']:
    model_path = os.path.join(RESULT_DIR, f'{name.lower()}_model.pth')
    if os.path.exists(model_path):
        # Reconstruire l'architecture (nécessaire avant load_state_dict)
        model, _ = build_transfer_model(architectures[name], name)
        model.load_state_dict(torch.load(model_path, weights_only=True))
        metrics = evaluate_model(model, X_test, y_test, name)
        results[name] = metrics
        print(f"{name}: Acc={metrics['accuracy']:.4f}, "
              f"Precision={metrics['precision']:.4f}, "
              f"Recall={metrics['recall']:.4f}, "
              f"F1={metrics['f1']:.4f}, "
              f"AUC={metrics['auc']:.4f}")

print("\nExercice 2 terminé ! Modèles et graphiques sauvegardés.")
