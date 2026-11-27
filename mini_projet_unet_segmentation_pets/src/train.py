import os
import sys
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

sys.path.append(os.path.dirname(os.path.abspath(__file__)))
from unet import UNet

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RESULT_DIR = os.path.join(BASE_DIR, 'resultats')
os.makedirs(RESULT_DIR, exist_ok=True)

IMG_SIZE = 96
BATCH_SIZE = 32
EPOCHS = 12
NUM_CLASSES = 2
MAX_SAMPLES = 1200
DEVICE = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
MEAN = (0.485, 0.456, 0.406)
STD = (0.229, 0.224, 0.225)


class PetSegDataset(Dataset):
    def __init__(self, root, max_samples=None, augment=False):
        self.base = torchvision.datasets.OxfordIIITPet(
            root=root, download=True, target_types='segmentation')
        if max_samples is not None and max_samples < len(self.base):
            self.indices = list(range(max_samples))
        else:
            self.indices = list(range(len(self.base)))
        self.augment = augment

    def __len__(self):
        return len(self.indices)

    def _augment(self, img, mask):
        mask = mask.unsqueeze(0)  # (1, H, W): torchvision transforms expect a channel dim
        if torch.rand(1).item() > 0.5:
            img = TF.hflip(img)
            mask = TF.hflip(mask)
        if torch.rand(1).item() > 0.5:
            angle = torch.randint(-15, 16, (1,)).item()
            img = TF.rotate(img, angle)
            mask = TF.rotate(mask, angle)
        return img, mask.squeeze(0)

    def __getitem__(self, idx):
        img, mask = self.base[self.indices[idx]]
        img = img.convert('RGB').resize((IMG_SIZE, IMG_SIZE), Image.BILINEAR)
        mask = mask.convert('P').resize((IMG_SIZE, IMG_SIZE), Image.NEAREST)
        m = np.array(mask, dtype=np.uint8)
        m = ((m == 1) | (m == 3)).astype(np.uint8)
        img_t = TF.to_tensor(img)
        mask_t = torch.from_numpy(m).long()
        if self.augment:
            img_t, mask_t = self._augment(img_t, mask_t)
        img_t = TF.normalize(img_t, MEAN, STD)
        return img_t, mask_t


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
        dice = (2.0 * inter + self.smooth) / (union + self.smooth)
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


def train():
    print(f'Device: {DEVICE}', flush=True)
    full = PetSegDataset(os.path.join(BASE_DIR, 'data'), max_samples=MAX_SAMPLES, augment=True)
    print(f'Dataset: {len(full)} images', flush=True)
    n_val = int(0.15 * len(full))
    n_test = int(0.15 * len(full))
    n_train = len(full) - n_val - n_test
    train_ds, val_ds, test_ds = random_split(full, [n_train, n_val, n_test])
    print(f'Train: {n_train} | Val: {n_val} | Test: {n_test}', flush=True)
    train_loader = DataLoader(train_ds, batch_size=BATCH_SIZE, shuffle=True, num_workers=0)
    val_loader = DataLoader(val_ds, batch_size=BATCH_SIZE, shuffle=False, num_workers=0)
    test_loader = DataLoader(test_ds, batch_size=BATCH_SIZE, shuffle=False, num_workers=0)

    model = UNet(n_classes=NUM_CLASSES).to(DEVICE)
    print(f'Parameters: {sum(p.numel() for p in model.parameters() if p.requires_grad):,}', flush=True)

    criterion = nn.CrossEntropyLoss()
    dice_loss = DiceLoss()
    optimizer = optim.Adam(model.parameters(), lr=1e-4)

    train_losses, val_losses, val_ious = [], [], []

    for epoch in range(EPOCHS):
        model.train()
        epoch_loss = 0.0
        for xb, yb in train_loader:
            xb, yb = xb.to(DEVICE), yb.to(DEVICE)
            optimizer.zero_grad()
            out = model(xb)
            loss = 0.5 * criterion(out, yb) + 0.5 * dice_loss(out, yb)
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
                v_loss += (0.5 * criterion(out, yb) + 0.5 * dice_loss(out, yb)).item()
                v_iou += iou_score(out, yb).item()
        val_losses.append(v_loss / len(val_loader))
        val_ious.append(v_iou / len(val_loader))
        print(f'Epoch {epoch+1}/{EPOCHS} - Train Loss: {train_losses[-1]:.4f} - Val Loss: {val_losses[-1]:.4f} - Val IoU: {val_ious[-1]:.4f}', flush=True)

    plt.figure(figsize=(12, 4))
    plt.subplot(1, 2, 1)
    plt.plot(range(1, EPOCHS + 1), train_losses, label='Train Loss')
    plt.plot(range(1, EPOCHS + 1), val_losses, label='Val Loss')
    plt.title('Loss - U-Net')
    plt.xlabel('Epochs'); plt.ylabel('Loss'); plt.legend()
    plt.subplot(1, 2, 2)
    plt.plot(range(1, EPOCHS + 1), val_ious, label='Val IoU', color='green')
    plt.title('IoU - U-Net')
    plt.xlabel('Epochs'); plt.ylabel('IoU'); plt.legend()
    plt.tight_layout()
    plt.savefig(os.path.join(RESULT_DIR, 'unet_training_curves.png'))
    plt.close()
    print('Saved: unet_training_curves.png', flush=True)

    torch.save(model.state_dict(), os.path.join(RESULT_DIR, 'unet_model.pth'))
    print('Saved: unet_model.pth', flush=True)

    model.eval()
    t_loss, t_iou = 0.0, 0.0
    with torch.no_grad():
        for xb, yb in test_loader:
            xb, yb = xb.to(DEVICE), yb.to(DEVICE)
            out = model(xb)
            t_loss += (0.5 * criterion(out, yb) + 0.5 * dice_loss(out, yb)).item()
            t_iou += iou_score(out, yb).item()
    print(f'\nTest Loss: {t_loss/len(test_loader):.4f} - Test IoU: {t_iou/len(test_loader):.4f}', flush=True)
    print('Done!', flush=True)


if __name__ == '__main__':
    train()
