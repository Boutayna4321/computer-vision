# ============================================================
# Exercice 2 : Transfer Learning - Classification Chats vs Chiens
# Objectif : Comparer 4 architectures pre-entraînées (VGG16,
#            MobileNetV2, ResNet50, EfficientNetB0) en figeant
#            les couches de base et en entraînant seulement la
#            tête de classification sur un nouveau problème
#            binaire (classe 0 = chat, classe 1 = chien).
# ============================================================

import time
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader
import torchvision.transforms as transforms
from torchvision.models import vgg16_bn, mobilenet_v2, resnet50, efficientnet_b0
from sklearn.model_selection import train_test_split
from sklearn.metrics import precision_score, recall_score, f1_score, roc_auc_score, roc_curve, confusion_matrix
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import os
from PIL import Image

# Device
device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
print(f"Device utilisé : {device}")

# Repertoire de sauvegarde
RESULT_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'resultats')
os.makedirs(RESULT_DIR, exist_ok=True)

IMG_SIZE = 224
BATCH_SIZE = 32
EPOCHS = 20
EARLY_STOP_PATIENCE = 5

# ------------------------------------------------------------
# 1. Preparation des donnees
# ------------------------------------------------------------
def prepare_cats_dogs_dataset():
    """
    Charge le dataset Oxford-IIIT Pet depuis le dossier data/
    et le convertit en classification binaire chat vs chien.
    """
    data_dir = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'data')
    images_dir = os.path.join(data_dir, 'oxford-iiit-pet', 'images')

    train_transform = transforms.Compose([
        transforms.Resize((IMG_SIZE, IMG_SIZE)),
        transforms.RandomHorizontalFlip(p=0.5),
        transforms.RandomRotation(15),
        transforms.ColorJitter(brightness=0.2, contrast=0.2, saturation=0.2),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
    ])

    val_test_transform = transforms.Compose([
        transforms.Resize((IMG_SIZE, IMG_SIZE)),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
    ])

    cat_names = {'Abyssinian', 'Bengal', 'Birman', 'Bombay', 'British_Shorthair', 'Egyptian_Mau',
                 'Maine_Coon', 'Persian', 'Ragdoll', 'Russian_Blue', 'Siamese', 'Sphynx'}
    dog_names = {'american_bulldog', 'american_pit_bull_terrier', 'basset_hound', 'beagle',
                 'boxer', 'chihuahua', 'english_cocker_spaniel', 'english_setter',
                 'german_shorthaired', 'great_pyrenees', 'havanese', 'japanese_chin',
                 'keeshond', 'leonberger', 'miniature_pinscher', 'newfoundland',
                 'pomeranian', 'pug', 'saint_bernard', 'samoyed', 'scottish_terrier',
                 'shiba_inu', 'staffordshire_bull_terrier', 'wheaten_terrier',
                 'yorkshire_terrier'}

    all_images = []
    all_labels = []

    for fname in os.listdir(images_dir):
        if not fname.lower().endswith(('.jpg', '.jpeg', '.png')):
            continue
        name = '_'.join(fname.split('_')[:-1])
        if name in cat_names:
            all_images.append(os.path.join(images_dir, fname))
            all_labels.append(0)
        elif name in dog_names:
            all_images.append(os.path.join(images_dir, fname))
            all_labels.append(1)

    print(f"Images filtrees (chats + chiens) : {len(all_images)}")
    nb_chats = sum(1 for l in all_labels if l == 0)
    nb_chiens = sum(1 for l in all_labels if l == 1)
    print(f"  - Chats : {nb_chats}, Chiens : {nb_chiens}")

    train_idx, temp_idx = train_test_split(
        np.arange(len(all_images)), test_size=0.2, random_state=42, stratify=all_labels
    )
    val_idx, test_idx = train_test_split(
        temp_idx, test_size=0.5, random_state=42, stratify=[all_labels[i] for i in temp_idx]
    )

    class PetsDataset(torch.utils.data.Dataset):
        def __init__(self, image_paths, labels, transform=None):
            self.image_paths = image_paths
            self.labels = labels
            self.transform = transform

        def __len__(self):
            return len(self.image_paths)

        def __getitem__(self, idx):
            img = Image.open(self.image_paths[idx]).convert('RGB')
            label = self.labels[idx]
            if self.transform:
                img = self.transform(img)
            return img, label

    train_dataset = PetsDataset([all_images[i] for i in train_idx], [all_labels[i] for i in train_idx], train_transform)
    val_dataset = PetsDataset([all_images[i] for i in val_idx], [all_labels[i] for i in val_idx], val_test_transform)
    test_dataset = PetsDataset([all_images[i] for i in test_idx], [all_labels[i] for i in test_idx], val_test_transform)

    print(f"Dataset charge : {len(train_dataset)} train, {len(val_dataset)} val, {len(test_dataset)} test")

    return train_dataset, val_dataset, test_dataset


# ------------------------------------------------------------
# 2. Architectures pre-entraînées
# ------------------------------------------------------------
architectures = {
    'VGG16': vgg16_bn,
    'MobileNetV2': mobilenet_v2,
    'ResNet50': resnet50,
    'EfficientNetB0': efficientnet_b0
}


def build_transfer_model(base_arch_fn, name):
    model = base_arch_fn(weights='DEFAULT')
    for param in model.parameters():
        param.requires_grad = False

    if name == 'EfficientNetB0':
        model.classifier[1] = nn.Linear(model.classifier[1].in_features, 1)
        trainable_params = model.classifier.parameters()
    elif name == 'MobileNetV2':
        model.classifier[1] = nn.Linear(model.classifier[1].in_features, 1)
        trainable_params = model.classifier.parameters()
    elif name == 'VGG16':
        model.classifier = nn.Sequential(
            nn.Linear(512 * 7 * 7, 256),
            nn.ReLU(),
            nn.Dropout(0.5),
            nn.Linear(256, 1)
        )
        trainable_params = model.classifier.parameters()
    else:
        model.fc = nn.Sequential(
            nn.Linear(2048, 256),
            nn.ReLU(),
            nn.Dropout(0.5),
            nn.Linear(256, 1)
        )
        trainable_params = model.fc.parameters()

    return model.to(device), trainable_params


# ------------------------------------------------------------
# 3. Entraînement avec early stopping + checkpointing
# ------------------------------------------------------------
class EarlyStopping:
    def __init__(self, patience=5, min_delta=0.0, path=None):
        self.patience = patience
        self.min_delta = min_delta
        self.path = path
        self.best_loss = float('inf')
        self.counter = 0
        self.early_stop = False

    def __call__(self, val_loss, model):
        if val_loss < self.best_loss - self.min_delta:
            self.best_loss = val_loss
            self.counter = 0
            if self.path:
                torch.save(model.state_dict(), self.path)
        else:
            self.counter += 1
            if self.counter >= self.patience:
                self.early_stop = True


def train_one_epoch(model, loader, criterion, optimizer):
    model.train()
    running_loss = 0.0
    correct = 0
    total = 0
    for xb, yb in loader:
        xb, yb = xb.to(device), yb.to(device).float()
        optimizer.zero_grad()
        outputs = model(xb).squeeze()
        loss = criterion(outputs, yb)
        loss.backward()
        optimizer.step()

        running_loss += loss.item() * xb.size(0)
        predicted = (torch.sigmoid(outputs) > 0.5).float()
        total += yb.size(0)
        correct += (predicted == yb).sum().item()

    return running_loss / total, correct / total


def validate(model, loader, criterion):
    model.eval()
    running_loss = 0.0
    correct = 0
    total = 0
    with torch.no_grad():
        for xb, yb in loader:
            xb, yb = xb.to(device), yb.to(device).float()
            outputs = model(xb).squeeze()
            loss = criterion(outputs, yb)
            running_loss += loss.item() * xb.size(0)
            predicted = (torch.sigmoid(outputs) > 0.5).float()
            total += yb.size(0)
            correct += (predicted == yb).sum().item()
    return running_loss / total, correct / total


# ------------------------------------------------------------
# 4. Evaluation + sauvegarde echantillons images
# ------------------------------------------------------------
def evaluate_model(model, X_test, y_test, name, test_dataset):
    model.eval()
    with torch.no_grad():
        outputs = model(X_test.to(device)).squeeze().cpu()
        probs = torch.sigmoid(outputs).numpy()
        preds = (probs > 0.5).astype(int)
    y_true = y_test.numpy()

    accuracy = np.mean(preds == y_true)
    precision = precision_score(y_true, preds, zero_division=0)
    recall = recall_score(y_true, preds, zero_division=0)
    f1 = f1_score(y_true, preds, zero_division=0)
    auc = roc_auc_score(y_true, probs)
    fpr, tpr, _ = roc_curve(y_true, probs)

    plt.figure()
    plt.plot(fpr, tpr, label=f'ROC Curve (AUC = {auc:.4f})')
    plt.plot([0, 1], [0, 1], 'k--')
    plt.xlabel('False Positive Rate')
    plt.ylabel('True Positive Rate')
    plt.title(f'ROC Curve - {name}')
    plt.legend()
    plt.savefig(os.path.join(RESULT_DIR, f'{name.lower()}_roc.png'))
    plt.close()

    cm = confusion_matrix(y_true, preds)
    plt.figure(figsize=(6, 5))
    plt.imshow(cm, interpolation='nearest', cmap=plt.cm.Blues)
    plt.title(f'Matrice de Confusion - {name}')
    plt.colorbar()
    classes = ['Chat', 'Chien']
    tick_marks = np.arange(len(classes))
    plt.xticks(tick_marks, classes)
    plt.yticks(tick_marks, classes)
    for i in range(cm.shape[0]):
        for j in range(cm.shape[1]):
            plt.text(j, i, format(cm[i, j], 'd'),
                     ha="center", va="center",
                     color="white" if cm[i, j] > cm.max() / 2 else "black")
    plt.ylabel('Vrai label')
    plt.xlabel('Label predit')
    plt.tight_layout()
    plt.savefig(os.path.join(RESULT_DIR, f'{name.lower()}_confusion_matrix.png'))
    plt.close()

    save_prediction_samples(model, test_dataset, name)

    return {'accuracy': accuracy, 'precision': precision, 'recall': recall, 'f1': f1, 'auc': auc}


def save_prediction_samples(model, dataset, name, num_samples=16):
    model.eval()
    num_samples = min(num_samples, len(dataset))
    indices = np.random.choice(len(dataset), size=num_samples, replace=False)
    images = []
    preds = []
    labels = []

    with torch.no_grad():
        for idx in indices:
            img, label = dataset[idx]
            img_batch = img.unsqueeze(0).to(device)
            output = model(img_batch).squeeze()
            prob = torch.sigmoid(output).item()
            pred = 1 if prob > 0.5 else 0
            images.append(img.cpu())
            preds.append((pred, prob))
            labels.append(label)

    rows = int(np.ceil(num_samples / 4))
    fig, axes = plt.subplots(rows, 4, figsize=(12, 3 * rows))
    if rows == 1:
        axes = axes[np.newaxis, :]
    for i in range(rows * 4):
        ax = axes.flat[i]
        if i < num_samples:
            img = images[i].permute(1, 2, 0).numpy()
            img = img * np.array([0.229, 0.224, 0.225]) + np.array([0.485, 0.456, 0.406])
            img = np.clip(img, 0, 1)
            ax.imshow(img)
            pred_label = 'Chien' if preds[i][0] == 1 else 'Chat'
            true_label = 'Chien' if labels[i] == 1 else 'Chat'
            color = 'green' if preds[i][0] == labels[i] else 'red'
            ax.set_title(f"Pred: {pred_label} ({preds[i][1]:.2f})\nTrue: {true_label}", color=color, fontsize=9)
        ax.axis('off')

    plt.suptitle(f'Echantillons de predictions - {name}', fontsize=14)
    plt.tight_layout()
    plt.savefig(os.path.join(RESULT_DIR, f'{name.lower()}_predictions.png'))
    plt.close()


# ------------------------------------------------------------
# 5. Analyse : feature maps, erreurs, comparaison
# ------------------------------------------------------------
def visualize_feature_maps(model, name, dataset):
    sample_img, _ = dataset[0]
    img_batch = sample_img.unsqueeze(0).to(device)

    activation = {}
    def get_activation(act_name):
        def hook(model, input, output):
            activation[act_name] = output.detach().cpu()
        return hook

    if name == 'VGG16':
        handle = model.features.register_forward_hook(get_activation('features'))
    elif name == 'MobileNetV2':
        handle = model.features.register_forward_hook(get_activation('features'))
    elif name == 'ResNet50':
        handle = model.layer4.register_forward_hook(get_activation('features'))
    elif name == 'EfficientNetB0':
        handle = model.features.register_forward_hook(get_activation('features'))

    model.eval()
    with torch.no_grad():
        model(img_batch)
    handle.remove()

    feats = activation['features'][0]
    num_channels = min(64, feats.shape[0])
    grid_size = int(np.ceil(np.sqrt(num_channels)))
    fig, axes = plt.subplots(grid_size, grid_size, figsize=(12, 12))
    for i in range(grid_size * grid_size):
        ax = axes.flat[i]
        if i < num_channels:
            ax.imshow(feats[i].numpy(), cmap='viridis')
        ax.axis('off')
    plt.suptitle(f'Feature Maps ({num_channels} canaux) - {name}')
    plt.tight_layout()
    plt.savefig(os.path.join(RESULT_DIR, f'{name.lower()}_feature_maps.png'))
    plt.close()


def analyze_errors(model, dataset, name, num_samples=16):
    model.eval()
    all_imgs, all_labels, all_preds, all_probs = [], [], [], []

    with torch.no_grad():
        for idx in range(len(dataset)):
            img, label = dataset[idx]
            output = model(img.unsqueeze(0).to(device)).squeeze()
            prob = torch.sigmoid(output).item()
            pred = 1 if prob > 0.5 else 0
            all_imgs.append(img)
            all_labels.append(label)
            all_preds.append(pred)
            all_probs.append(prob)

    all_labels = np.array(all_labels)
    all_preds = np.array(all_preds)
    error_mask = all_preds != all_labels
    error_indices = np.where(error_mask)[0]

    if len(error_indices) == 0:
        print(f"Aucune erreur trouvee pour {name}")
        fig, ax = plt.subplots(1, 1, figsize=(6, 6))
        ax.text(0.5, 0.5, 'Aucune erreur !\nAccuracy = 100%', ha='center', va='center', fontsize=16)
        ax.axis('off')
        plt.savefig(os.path.join(RESULT_DIR, f'{name.lower()}_errors.png'))
        plt.close()
        return

    errors = []
    for idx in error_indices[:num_samples]:
        errors.append((all_imgs[idx], all_labels[idx], all_preds[idx], all_probs[idx]))

    num_show = min(num_samples, len(errors))
    rows = int(np.ceil(num_show / 4))
    fig, axes = plt.subplots(rows, 4, figsize=(12, 3 * rows))
    if rows == 1:
        axes = axes[np.newaxis, :]
    for i in range(rows * 4):
        ax = axes.flat[i]
        if i < num_show:
            img, label, pred, prob = errors[i]
            img_np = img.permute(1, 2, 0).numpy()
            img_np = img_np * np.array([0.229, 0.224, 0.225]) + np.array([0.485, 0.456, 0.406])
            img_np = np.clip(img_np, 0, 1)
            ax.imshow(img_np)
            true_label = 'Chien' if label == 1 else 'Chat'
            pred_label = 'Chien' if pred == 1 else 'Chat'
            ax.set_title(f"Pred: {pred_label} ({prob:.2f})\nTrue: {true_label}", color='red', fontsize=9)
        ax.axis('off')
    plt.suptitle(f'Erreurs de classification - {name} ({len(error_indices)} erreurs / {len(dataset)} total)')
    plt.tight_layout()
    plt.savefig(os.path.join(RESULT_DIR, f'{name.lower()}_errors.png'))
    plt.close()


def measure_inference_speed(model, X_test, name, num_runs=50):
    model.eval()
    x_sample = X_test[:1].to(device)
    with torch.no_grad():
        for _ in range(10):
            _ = model(x_sample)
    times = []
    with torch.no_grad():
        for _ in range(num_runs):
            t0 = time.time()
            _ = model(x_sample)
            times.append((time.time() - t0) * 1000)
    avg_time = np.mean(times)
    return avg_time


def print_model_size(model, name):
    torch.save(model.state_dict(), os.path.join(RESULT_DIR, 'temp_model.pth'))
    size_mb = os.path.getsize(os.path.join(RESULT_DIR, 'temp_model.pth')) / (1024 * 1024)
    os.remove(os.path.join(RESULT_DIR, 'temp_model.pth'))
    print(f"{name}: Taille modele = {size_mb:.2f} MB")
    return size_mb


# ------------------------------------------------------------
# 6. Pipeline principale
# ------------------------------------------------------------
def main():
    train_dataset, val_dataset, test_dataset = prepare_cats_dogs_dataset()

    train_loader = DataLoader(train_dataset, batch_size=BATCH_SIZE, shuffle=True, num_workers=0)
    val_loader = DataLoader(val_dataset, batch_size=BATCH_SIZE, shuffle=False, num_workers=0)

    results = {}
    trained_models = {}

    for name in ['VGG16', 'MobileNetV2', 'ResNet50', 'EfficientNetB0']:
        print(f"\n{'='*50}")
        print(f"Entrainement avec {name}")
        print('='*50)

        model, trainable_params = build_transfer_model(architectures[name], name)
        criterion = nn.BCEWithLogitsLoss()
        optimizer = optim.Adam(trainable_params, lr=0.0001)

        checkpoint_path = os.path.join(RESULT_DIR, f'{name.lower()}_best_model.pth')
        early_stopping = EarlyStopping(patience=EARLY_STOP_PATIENCE, path=checkpoint_path)

        train_losses, train_accs, val_losses, val_accs = [], [], [], []

        for epoch in range(EPOCHS):
            train_loss, train_acc = train_one_epoch(model, train_loader, criterion, optimizer)
            val_loss, val_acc = validate(model, val_loader, criterion)

            train_losses.append(train_loss)
            train_accs.append(train_acc)
            val_losses.append(val_loss)
            val_accs.append(val_acc)

            print(f"Epoch {epoch+1}/{EPOCHS} - Train Loss: {train_loss:.4f} - Train Acc: {train_acc:.4f} - "
                  f"Val Loss: {val_loss:.4f} - Val Acc: {val_acc:.4f}")

            early_stopping(val_loss, model)
            if early_stopping.early_stop:
                print(f"Early stopping declenche a l'epoch {epoch+1}")
                break

        model.load_state_dict(torch.load(checkpoint_path, weights_only=True))
        torch.save(model.state_dict(), os.path.join(RESULT_DIR, f'{name.lower()}_model.pth'))
        trained_models[name] = model

        plt.figure()
        plt.plot(range(1, len(train_accs) + 1), train_accs, label='Train Accuracy')
        plt.plot(range(1, len(val_accs) + 1), val_accs, label='Val Accuracy')
        plt.title(f'{name} - Accuracy')
        plt.xlabel('Epoch')
        plt.ylabel('Accuracy')
        plt.legend()
        plt.savefig(os.path.join(RESULT_DIR, f'{name.lower()}_accuracy.png'))
        plt.close()

        plt.figure()
        plt.plot(range(1, len(train_losses) + 1), train_losses, label='Train Loss')
        plt.plot(range(1, len(val_losses) + 1), val_losses, label='Val Loss')
        plt.title(f'{name} - Loss')
        plt.xlabel('Epoch')
        plt.ylabel('Loss')
        plt.legend()
        plt.savefig(os.path.join(RESULT_DIR, f'{name.lower()}_loss.png'))
        plt.close()

    print("\nComparaison des modeles sur le test set:")
    print("="*80)

    X_test_list, y_test_list = [], []
    for img, label in test_dataset:
        X_test_list.append(img)
        y_test_list.append(label)
    X_test = torch.stack(X_test_list)
    y_test = torch.FloatTensor(y_test_list)

    for name in ['VGG16', 'MobileNetV2', 'ResNet50', 'EfficientNetB0']:
        if name in trained_models:
            model = trained_models[name]
            metrics = evaluate_model(model, X_test, y_test, name, test_dataset)
            results[name] = metrics
            print(f"{name}: Acc={metrics['accuracy']:.4f}, Precision={metrics['precision']:.4f}, "
                  f"Recall={metrics['recall']:.4f}, F1={metrics['f1']:.4f}, AUC={metrics['auc']:.4f}")

    # --------------------------------------------------------
    # 5. Analyse
    # --------------------------------------------------------
    print("\n" + "="*80)
    print("ANALYSE")
    print("="*80)

    size_results = {}
    speed_results = {}

    for name in ['VGG16', 'MobileNetV2', 'ResNet50', 'EfficientNetB0']:
        if name in trained_models:
            model = trained_models[name]
            model.eval()

            print(f"\n--- {name} ---")
            size_mb = print_model_size(model, name)
            size_results[name] = size_mb

            speed_ms = measure_inference_speed(model, X_test, name)
            speed_results[name] = speed_ms
            print(f"{name}: Temps d'inference moyen = {speed_ms:.2f} ms")

            visualize_feature_maps(model, name, test_dataset)
            print(f"Feature maps sauvegardees : {name.lower()}_feature_maps.png")

            analyze_errors(model, test_dataset, name)
            print(f"Erreurs sauvegardees : {name.lower()}_errors.png")

    print("\n" + "="*80)
    print("Tableau recapitulatif final")
    print("="*80)
    header = f"{'Architecture':<15}{'Accuracy':>10}{'Precision':>10}{'Recall':>10}{'F1':>10}{'AUC':>10}{'Taille(MB)':>12}{'Inf(ms)':>10}"
    print(header)
    print("-"*len(header))
    for name in ['VGG16', 'MobileNetV2', 'ResNet50', 'EfficientNetB0']:
        if name in results:
            m = results[name]
            sz = size_results.get(name, 0)
            sp = speed_results.get(name, 0)
            print(f"{name:<15}{m['accuracy']:>10.4f}{m['precision']:>10.4f}{m['recall']:>10.4f}{m['f1']:>10.4f}{m['auc']:>10.4f}{sz:>12.2f}{sp:>10.2f}")

    print("\nExercice 2 termine ! Tous les resultats sont dans 'resultats/'.")


if __name__ == '__main__':
    main()
