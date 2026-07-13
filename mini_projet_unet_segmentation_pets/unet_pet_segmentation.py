import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, Dataset, random_split
import torchvision
import torchvision.transforms.functional as TF
from PIL import Image
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import os
import sys
import traceback

print('=== U-Net - Segmentation d\'animaux domestiques (Oxford-IIIT Pet) ===', flush=True)

try:
    BASE_DIR = os.path.dirname(os.path.abspath(__file__))
    RESULT_DIR = os.path.join(BASE_DIR, 'resultats')
    os.makedirs(RESULT_DIR, exist_ok=True)

    IMG_SIZE = 96
    BATCH_SIZE = 32
    EPOCHS = 12
    NUM_CLASSES = 2  # 0 = fond, 1 = animal
    MAX_SAMPLES = 1200  # sous-ensemble pour un entraînement CPU raisonnable

    DEVICE = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f'Device: {DEVICE}', flush=True)

    MEAN = (0.485, 0.456, 0.406)
    STD = (0.229, 0.224, 0.225)

    class PetSegDataset(Dataset):
        def __init__(self, root, max_samples=None):
            self.base = torchvision.datasets.OxfordIIITPet(
                root=root, download=True, target_types='segmentation')
            if max_samples is not None and max_samples < len(self.base):
                self.indices = list(range(max_samples))
            else:
                self.indices = list(range(len(self.base)))

        def __len__(self):
            return len(self.indices)

        def __getitem__(self, idx):
            img, mask = self.base[self.indices[idx]]
            img = img.convert('RGB').resize((IMG_SIZE, IMG_SIZE), Image.BILINEAR)
            # Le masque Oxford-IIIT Pet : 1=fond, 2=animal, 3=contour -> binaire (animal ou contour = 1)
            mask = mask.convert('P').resize((IMG_SIZE, IMG_SIZE), Image.NEAREST)
            m = np.array(mask, dtype=np.uint8)
            m = ((m == 2) | (m == 3)).astype(np.uint8)
            img_t = TF.to_tensor(img)
            img_t = TF.normalize(img_t, MEAN, STD)
            return img_t, torch.from_numpy(m).long()

    print('Chargement du dataset Oxford-IIIT Pet...', flush=True)
    full = PetSegDataset(os.path.join(BASE_DIR, 'data'), max_samples=MAX_SAMPLES)
    print(f'Dataset: {len(full)} images (IMG_SIZE={IMG_SIZE})', flush=True)

    n_val = int(0.15 * len(full))
    n_test = int(0.15 * len(full))
    n_train = len(full) - n_val - n_test
    train_ds, val_ds, test_ds = random_split(full, [n_train, n_val, n_test])
    print(f'Train: {n_train} | Val: {n_val} | Test: {n_test}', flush=True)

    train_loader = DataLoader(train_ds, batch_size=BATCH_SIZE, shuffle=True, num_workers=0)
    val_loader = DataLoader(val_ds, batch_size=BATCH_SIZE, shuffle=False, num_workers=0)
    test_loader = DataLoader(test_ds, batch_size=BATCH_SIZE, shuffle=False, num_workers=0)

    class DoubleConv(nn.Module):
        def __init__(self, in_ch, out_ch):
            super().__init__()
            self.conv = nn.Sequential(
                nn.Conv2d(in_ch, out_ch, 3, padding=1),
                nn.BatchNorm2d(out_ch),
                nn.ReLU(inplace=True),
                nn.Conv2d(out_ch, out_ch, 3, padding=1),
                nn.BatchNorm2d(out_ch),
                nn.ReLU(inplace=True))
        def forward(self, x):
            return self.conv(x)

    class UNet(nn.Module):
        def __init__(self, n_classes=NUM_CLASSES):
            super().__init__()
            self.enc1 = DoubleConv(3, 32)
            self.enc2 = DoubleConv(32, 64)
            self.enc3 = DoubleConv(64, 128)
            self.enc4 = DoubleConv(128, 256)
            self.pool = nn.MaxPool2d(2)
            self.up1 = nn.ConvTranspose2d(256, 128, 2, stride=2)
            self.up2 = nn.ConvTranspose2d(128, 64, 2, stride=2)
            self.up3 = nn.ConvTranspose2d(64, 32, 2, stride=2)
            self.dec1 = DoubleConv(256, 128)
            self.dec2 = DoubleConv(128, 64)
            self.dec3 = DoubleConv(64, 32)
            self.final = nn.Conv2d(32, n_classes, 1)
        def forward(self, x):
            e1 = self.enc1(x)
            e2 = self.enc2(self.pool(e1))
            e3 = self.enc3(self.pool(e2))
            e4 = self.enc4(self.pool(e3))
            d1 = self.dec1(torch.cat([self.up1(e4), e3], 1))
            d2 = self.dec2(torch.cat([self.up2(d1), e2], 1))
            d3 = self.dec3(torch.cat([self.up3(d2), e1], 1))
            return self.final(d3)

    model = UNet().to(DEVICE)
    print(f'Parametres U-Net: {sum(p.numel() for p in model.parameters() if p.requires_grad):,}', flush=True)

    criterion = nn.CrossEntropyLoss()
    optimizer = optim.Adam(model.parameters(), lr=1e-4)

    class DiceLoss(nn.Module):
        def __init__(self, smooth=1e-6):
            super().__init__()
            self.smooth = smooth
        def forward(self, pred, target):
            pred = torch.softmax(pred, dim=1)
            target_onehot = torch.zeros_like(pred)
            target_onehot.scatter_(1, target.unsqueeze(1), 1)
            inter = (pred * target_onehot).sum(dim=(2, 3))
            union = pred.sum(dim=(2, 3)) + target_onehot.sum(dim=(2, 3))
            dice = (2. * inter + self.smooth) / (union + self.smooth)
            return 1 - dice.mean()

    def iou_score(pred, target, n_classes=NUM_CLASSES, smooth=1e-6):
        pred = torch.argmax(pred, dim=1)
        ious = []
        for cls in range(n_classes):
            pm = (pred == cls)
            tm = (target == cls)
            inter = (pm & tm).sum().float()
            union = (pm | tm).sum().float()
            ious.append((inter + smooth) / (union + smooth))
        return torch.stack(ious).mean()

    train_losses, val_losses, val_ious = [], [], []

    print('Entrainement...', flush=True)
    for epoch in range(EPOCHS):
        model.train()
        epoch_loss = 0.0
        for xb, yb in train_loader:
            xb, yb = xb.to(DEVICE), yb.to(DEVICE)
            optimizer.zero_grad()
            out = model(xb)
            loss = 0.5 * criterion(out, yb) + 0.5 * DiceLoss()(out, yb)
            loss.backward()
            optimizer.step()
            epoch_loss += loss.item()
        train_losses.append(epoch_loss / len(train_loader))

        model.eval()
        v_loss, v_iou = 0.0, 0.0
        with torch.no_grad():
            for xb, yb in val_loader:
                xb, yb = xb.to(DEVICE), yb.to(DEVICE)
                out = model(xb)
                v_loss += (0.5 * criterion(out, yb) + 0.5 * DiceLoss()(out, yb)).item()
                v_iou += iou_score(out, yb).item()
        val_losses.append(v_loss / len(val_loader))
        val_ious.append(v_iou / len(val_loader))
        print(f'Epoch {epoch+1}/{EPOCHS} - Train Loss: {train_losses[-1]:.4f} - Val Loss: {val_losses[-1]:.4f} - Val IoU: {val_ious[-1]:.4f}', flush=True)

    plt.figure(figsize=(12, 4))
    plt.subplot(1, 2, 1)
    plt.plot(range(1, EPOCHS + 1), train_losses, label='Train Loss')
    plt.plot(range(1, EPOCHS + 1), val_losses, label='Val Loss')
    plt.title('Courbe de perte - U-Net')
    plt.xlabel('Epochs'); plt.ylabel('Loss'); plt.legend()
    plt.subplot(1, 2, 2)
    plt.plot(range(1, EPOCHS + 1), val_ious, label='Val IoU', color='green')
    plt.title('IoU de validation - U-Net')
    plt.xlabel('Epochs'); plt.ylabel('IoU'); plt.legend()
    plt.tight_layout()
    plt.savefig(os.path.join(RESULT_DIR, 'unet_training_curves.png'))
    plt.close()
    print('Saved: unet_training_curves.png', flush=True)

    def visualize_overlay(model, dataset, num_samples=6):
        model.eval()
        indices = np.random.choice(len(dataset), num_samples, replace=False)
        fig, axes = plt.subplots(3, num_samples, figsize=(num_samples * 3, 9))
        with torch.no_grad():
            for i, idx in enumerate(indices):
                img_t, true_mask = dataset[idx]
                img_t = img_t.unsqueeze(0).to(DEVICE)
                pred_mask = torch.argmax(model(img_t), dim=1).squeeze().cpu().numpy()
                img_np = img_t.squeeze().permute(1, 2, 0).cpu().numpy()
                img_np = np.clip(img_np * np.array(STD) + np.array(MEAN), 0, 1)
                overlay = img_np.copy()
                overlay[pred_mask == 1] = [1.0, 0.0, 0.5]  # surbrillance rose du masque
                axes[0, i].imshow(img_np); axes[0, i].set_title('Image'); axes[0, i].axis('off')
                axes[1, i].imshow(true_mask.numpy(), cmap='gray'); axes[1, i].set_title('Vrai masque'); axes[1, i].axis('off')
                axes[2, i].imshow(overlay); axes[2, i].set_title('Prediction (overlay)'); axes[2, i].axis('off')
        plt.tight_layout()
        plt.savefig(os.path.join(RESULT_DIR, 'unet_predictions.png'))
        plt.close()
        print('Saved: unet_predictions.png', flush=True)

    visualize_overlay(model, test_ds)

    torch.save(model.state_dict(), os.path.join(RESULT_DIR, 'unet_model.pth'))
    print('Saved: unet_model.pth', flush=True)

    model.eval()
    t_loss, t_iou = 0.0, 0.0
    with torch.no_grad():
        for xb, yb in test_loader:
            xb, yb = xb.to(DEVICE), yb.to(DEVICE)
            out = model(xb)
            t_loss += (0.5 * criterion(out, yb) + 0.5 * DiceLoss()(out, yb)).item()
            t_iou += iou_score(out, yb).item()
    print(f'\nTest Loss: {t_loss/len(test_loader):.4f} - Test IoU: {t_iou/len(test_loader):.4f}', flush=True)
    print('\nProjet termine ! Resultats dans resultats/', flush=True)

except Exception as e:
    print(f'ERROR: {e}', flush=True)
    traceback.print_exc()
    sys.exit(1)
