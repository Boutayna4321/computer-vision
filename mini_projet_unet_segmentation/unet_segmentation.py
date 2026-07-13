
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, TensorDataset
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import os
import cv2
import sys
import traceback

print('=== Script U-Net Segmentation ===', flush=True)

try:
    BASE_DIR = os.path.dirname(os.path.abspath(__file__))
    RESULT_DIR = os.path.join(BASE_DIR, 'resultats')
    os.makedirs(RESULT_DIR, exist_ok=True)

    IMG_SIZE = 128
    BATCH_SIZE = 16
    EPOCHS = 10
    NUM_CLASSES = 4

    CLASS_NAMES = ['Fond', 'Cercle', 'Rectangle', 'Triangle']
    CLASS_COLORS = [(0, 0, 0), (255, 0, 0), (0, 255, 0), (0, 0, 255)]

    def generate_synthetic_segmentation(num_images=500):
        print(f'Generating {num_images} synthetic images...', flush=True)
        np.random.seed(42)
        images = []
        masks = []
        for i in range(num_images):
            if i % 100 == 0:
                print(f'  Generated {i}/{num_images}...', flush=True)
            img = np.zeros((IMG_SIZE, IMG_SIZE, 3), dtype=np.uint8)
            mask = np.zeros((IMG_SIZE, IMG_SIZE), dtype=np.uint8)
            num_shapes = np.random.randint(3, 7)
            for _ in range(num_shapes):
                shape_type = np.random.randint(1, NUM_CLASSES)
                x = np.random.randint(20, IMG_SIZE - 20)
                y = np.random.randint(20, IMG_SIZE - 20)
                size = np.random.randint(15, 35)
                color = CLASS_COLORS[shape_type]
                if shape_type == 1:
                    cv2.circle(img, (x, y), size, color, -1)
                    cv2.circle(mask, (x, y), size, shape_type, -1)
                elif shape_type == 2:
                    cv2.rectangle(img, (x - size, y - size), (x + size, y + size), color, -1)
                    cv2.rectangle(mask, (x - size, y - size), (x + size, y + size), shape_type, -1)
                elif shape_type == 3:
                    pts = np.array([[x, y - size], [x - size, y + size], [x + size, y + size]], np.int32)
                    cv2.fillPoly(img, [pts], color)
                    cv2.fillPoly(mask, [pts], shape_type)
            images.append(img / 255.0)
            masks.append(mask)
        return np.array(images), np.array(masks)

    print('Generating synthetic segmentation data...', flush=True)
    images, masks = generate_synthetic_segmentation(300)
    print(f'Dataset generated: {images.shape[0]} images, {masks.shape[0]} masks', flush=True)
    print(f'Classes: {CLASS_NAMES}', flush=True)

    images_tensor = torch.FloatTensor(images).permute(0, 3, 1, 2)
    masks_tensor = torch.LongTensor(masks)

    from sklearn.model_selection import train_test_split
    X_train, X_temp, y_train, y_temp = train_test_split(images_tensor, masks_tensor, test_size=0.3, random_state=42)
    X_val, X_test, y_val, y_test = train_test_split(X_temp, y_temp, test_size=0.5, random_state=42)

    print(f'Train: {X_train.shape[0]}, Val: {X_val.shape[0]}, Test: {X_test.shape[0]}', flush=True)

    train_dataset = TensorDataset(X_train, y_train)
    val_dataset = TensorDataset(X_val, y_val)
    test_dataset = TensorDataset(X_test, y_test)

    train_loader = DataLoader(train_dataset, batch_size=BATCH_SIZE, shuffle=True)
    val_loader = DataLoader(val_dataset, batch_size=BATCH_SIZE, shuffle=False)
    test_loader = DataLoader(test_dataset, batch_size=BATCH_SIZE, shuffle=False)

    class DoubleConv(nn.Module):
        def __init__(self, in_ch, out_ch):
            super().__init__()
            self.conv = nn.Sequential(
                nn.Conv2d(in_ch, out_ch, 3, padding=1),
                nn.BatchNorm2d(out_ch),
                nn.ReLU(inplace=True),
                nn.Conv2d(out_ch, out_ch, 3, padding=1),
                nn.BatchNorm2d(out_ch),
                nn.ReLU(inplace=True)
            )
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

    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f'Using device: {device}', flush=True)
    model = UNet().to(device)
    print(f'U-Net created. Parameters: {sum(p.numel() for p in model.parameters() if p.requires_grad):,}', flush=True)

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
            intersection = (pred * target_onehot).sum(dim=(2, 3))
            union = pred.sum(dim=(2, 3)) + target_onehot.sum(dim=(2, 3))
            dice = (2. * intersection + self.smooth) / (union + self.smooth)
            return 1 - dice.mean()

    train_losses, val_losses, val_ious = [], [], []

    def iou_score(pred, target, n_classes=NUM_CLASSES, smooth=1e-6):
        pred = torch.argmax(pred, dim=1)
        ious = []
        for cls in range(n_classes):
            pred_mask = (pred == cls)
            target_mask = (target == cls)
            intersection = (pred_mask & target_mask).sum().float()
            union = (pred_mask | target_mask).sum().float()
            ious.append((intersection + smooth) / (union + smooth))
        return torch.stack(ious).mean()

    print('Starting training...', flush=True)
    for epoch in range(EPOCHS):
        print(f'Epoch {epoch+1}/{EPOCHS} - training...', flush=True)
        model.train()
        epoch_loss = 0.0
        batch_count = 0
        for images_batch, masks_batch in train_loader:
            batch_count += 1
            images_batch = images_batch.to(device)
            masks_batch = masks_batch.to(device)
            optimizer.zero_grad()
            outputs = model(images_batch)
            loss = 0.5 * criterion(outputs, masks_batch) + 0.5 * DiceLoss()(outputs, masks_batch)
            loss.backward()
            optimizer.step()
            epoch_loss += loss.item()
            if batch_count % 10 == 0:
                print(f'  Batch {batch_count}/{len(train_loader)} - loss: {loss.item():.4f}', flush=True)
        train_losses.append(epoch_loss / len(train_loader))
        print(f'  Train loss: {train_losses[-1]:.4f}', flush=True)
        
        model.eval()
        val_loss = 0.0
        val_iou = 0.0
        with torch.no_grad():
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

    def visualize_predictions(model, dataset, num_samples=6):
        print('Generating prediction visualizations...', flush=True)
        model.eval()
        indices = np.random.choice(len(dataset), num_samples, replace=False)
        fig, axes = plt.subplots(3, num_samples, figsize=(num_samples*3, 9))
        with torch.no_grad():
            for i, idx in enumerate(indices):
                img, true_mask = dataset[idx]
                img_tensor = img.unsqueeze(0).to(device)
                pred_mask = torch.argmax(model(img_tensor), dim=1).squeeze().cpu().numpy()
                img_np = img.permute(1, 2, 0).numpy()
                axes[0, i].imshow(img_np)
                axes[0, i].set_title('Image')
                axes[0, i].axis('off')
                axes[1, i].imshow(true_mask.numpy(), cmap='tab10', vmin=0, vmax=NUM_CLASSES-1)
                axes[1, i].set_title('Vrai masque')
                axes[1, i].axis('off')
                axes[2, i].imshow(pred_mask, cmap='tab10', vmin=0, vmax=NUM_CLASSES-1)
                axes[2, i].set_title('Prédiction')
                axes[2, i].axis('off')
        plt.tight_layout()
        plt.savefig(os.path.join(RESULT_DIR, 'unet_predictions.png'))
        plt.close()
        print(f'Saved: unet_predictions.png', flush=True)

    visualize_predictions(model, test_dataset)

    torch.save(model.state_dict(), os.path.join(RESULT_DIR, 'unet_model.pth'))
    print(f'Saved: unet_model.pth', flush=True)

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
