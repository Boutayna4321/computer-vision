import torch
import torch.nn as nn
import torchvision.transforms.functional as TF
import torchvision.datasets as tvd
from PIL import Image
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import os
import sys

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
RESULT_DIR = os.path.join(BASE_DIR, 'resultats')
os.makedirs(RESULT_DIR, exist_ok=True)

MEAN = (0.485, 0.456, 0.406)
STD = (0.229, 0.224, 0.225)
DEVICE = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
INFER_SIZE = 192  # le U-Net etant entierement convolutionnel, on peut inferer a haute resolution


class DoubleConv(nn.Module):
    def __init__(self, a, b):
        super().__init__()
        self.conv = nn.Sequential(
            nn.Conv2d(a, b, 3, padding=1), nn.BatchNorm2d(b), nn.ReLU(inplace=True),
            nn.Conv2d(b, b, 3, padding=1), nn.BatchNorm2d(b), nn.ReLU(inplace=True))
    def forward(self, x):
        return self.conv(x)


class UNet(nn.Module):
    def __init__(self, n_classes=2):
        super().__init__()
        self.enc1 = DoubleConv(3, 32); self.enc2 = DoubleConv(32, 64)
        self.enc3 = DoubleConv(64, 128); self.enc4 = DoubleConv(128, 256)
        self.pool = nn.MaxPool2d(2)
        self.up1 = nn.ConvTranspose2d(256, 128, 2, stride=2)
        self.up2 = nn.ConvTranspose2d(128, 64, 2, stride=2)
        self.up3 = nn.ConvTranspose2d(64, 32, 2, stride=2)
        self.dec1 = DoubleConv(256, 128); self.dec2 = DoubleConv(128, 64); self.dec3 = DoubleConv(64, 32)
        self.final = nn.Conv2d(32, n_classes, 1)
    def forward(self, x):
        e1 = self.enc1(x); e2 = self.enc2(self.pool(e1)); e3 = self.enc3(self.pool(e2)); e4 = self.enc4(self.pool(e3))
        d1 = self.dec1(torch.cat([self.up1(e4), e3], 1))
        d2 = self.dec2(torch.cat([self.up2(d1), e2], 1))
        d3 = self.dec3(torch.cat([self.up3(d2), e1], 1))
        return self.final(d3)


def load_model(path=None):
    path = path or os.path.join(RESULT_DIR, 'unet_model.pth')
    model = UNet().to(DEVICE)
    model.load_state_dict(torch.load(path, map_location=DEVICE))
    model.eval()
    return model


@torch.no_grad()
def predict(model, img_pil):
    small = img_pil.convert('RGB').resize((INFER_SIZE, INFER_SIZE), Image.BILINEAR)
    t = TF.normalize(TF.to_tensor(small), MEAN, STD).unsqueeze(0).to(DEVICE)
    out = model(t)
    mask_small = torch.argmax(out, 1).squeeze().cpu().numpy().astype(np.uint8)
    mask_full = np.array(Image.fromarray(mask_small).resize(img_pil.size, Image.NEAREST))
    return mask_full


def overlay_image(img_pil, mask, color=(1.0, 0.2, 0.6), alpha=0.5):
    img = np.array(img_pil.convert('RGB')).astype(float) / 255.0
    out = img.copy()
    m = mask == 1
    out[m] = (1 - alpha) * img[m] + alpha * np.array(color)
    return out


def cutout_image(img_pil, mask):
    img = np.array(img_pil.convert('RGB')).astype(float) / 255.0
    out = img.copy()
    out[mask == 0] = 1.0  # fond blanc
    return out


def show_samples(n=6):
    ds = tvd.OxfordIIITPet(root=os.path.join(BASE_DIR, 'data'), download=False, target_types='segmentation')
    model = load_model()
    idxs = np.linspace(0, 200, n, dtype=int)
    fig, axes = plt.subplots(4, n, figsize=(n * 3.2, 13))
    titles = ['Image originale', 'Overlay (masque)', 'Animal isole', 'Masque reel']
    for col, i in enumerate(idxs):
        img, msk = ds[i]
        msk = np.array(msk.convert('P'), dtype=np.uint8)
        true = ((msk == 2) | (msk == 3)).astype(np.uint8)
        pred = predict(model, img)
        ov = overlay_image(img, pred)
        cut = cutout_image(img, pred)
        imgs = [np.array(img.convert('RGB')) / 255.0, ov, cut, true]
        for row, im in enumerate(imgs):
            axes[row, col].imshow(im, cmap='gray' if row == 3 else None, vmin=0, vmax=1)
            axes[row, col].axis('off')
            if col == 0:
                axes[row, 0].set_ylabel(titles[row], fontsize=12, fontweight='bold')
    plt.suptitle('U-Net - Segmentation d\'animaux domestiques (Oxford-IIIT Pet)', fontsize=14, fontweight='bold')
    plt.tight_layout()
    out = os.path.join(RESULT_DIR, 'unet_predictions.png')
    plt.savefig(out, dpi=130)
    plt.close()
    print('Saved:', out)


def run_one(path):
    model = load_model()
    img = Image.open(path)
    mask = predict(model, img)
    fig, axes = plt.subplots(1, 3, figsize=(15, 5))
    axes[0].imshow(np.array(img.convert('RGB'))); axes[0].set_title('Image'); axes[0].axis('off')
    axes[1].imshow(overlay_image(img, mask)); axes[1].set_title('Overlay'); axes[1].axis('off')
    axes[2].imshow(cutout_image(img, mask)); axes[2].set_title('Animal isole'); axes[2].axis('off')
    plt.tight_layout()
    out = os.path.join(RESULT_DIR, 'demo_' + os.path.basename(path))
    plt.savefig(out, dpi=130); plt.close()
    print('Saved:', out)


if __name__ == '__main__':
    if len(sys.argv) > 1:
        run_one(sys.argv[1])
    else:
        show_samples(6)
