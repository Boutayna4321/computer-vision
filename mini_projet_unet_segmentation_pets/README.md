# U-Net Pet Segmentation

> Semantic segmentation of cats and dogs using U-Net, trained on the Oxford-IIIT Pet dataset. Mean IoU 0.74 on the test set, trained on CPU.

---

## What is this project?

This project implements **semantic image segmentation** using the **U-Net architecture**. Instead of just classifying an image as "cat" or "dog", the model outputs a **pixel-level mask** that isolates the silhouette of the animal from the background.

The result is visual and immediately understandable — perfect for demonstrating computer vision skills.

---

## Tech Stack

- **Framework**: PyTorch 2.0+
- **Model**: U-Net (encoder-decoder with skip connections)
- **Dataset**: Oxford-IIIT Pet (~7,000 real photos with segmentation masks)
- **Loss**: CrossEntropy + Dice Loss (50/50 combination)
- **Metric**: IoU (Intersection over Union)
- **Demo**: Gradio (interactive web interface)
- **Containerization**: Docker, Docker Compose

---

## Model Architecture

U-Net has a "U" shape with two parts connected by "skip connections":

```
IMAGE (3, 96, 96)
   │  enc1 (32)
   ▼  pool
   │  enc2 (64)
   ▼  pool
   │  enc3 (128)
   ▼  pool
   │  enc4 (256)            ← "the brain": understands global shape
   │  upsample ──────────┐
   ▼  dec1 (128) ◄────────┤  (skip: fine details are reinjected)
   ▼  dec2 (64)  ◄────────┤
   ▼  dec3 (32)  ◄────────┘
   ▼  conv 1×1
MASK (2 classes: background / animal)
```

- **Encoder (left, shrinking)**: Extracts increasingly abstract features (edges → textures → global shape)
- **Decoder (right, expanding)**: Reconstructs the mask at original resolution
- **Skip connections**: Fine details from the encoder are copied to the decoder → the final contour stays **precise**

---

## Results

| Metric | Value |
|--------|-------|
| Validation IoU (last epoch) | **0.756** |
| Test IoU (mean over animal and background) | **0.740** |
| Epochs | 12 |
| Dataset size | 1,200 images |
| Resolution | 96×96 |
| Device | CPU |
| Parameters | ~1.9M |

---

## Project Structure

```
mini_projet_unet_segmentation_pets/
├── src/
│   ├── unet.py              # U-Net model definition
│   ├── train.py             # Training script (with data augmentation)
│   ├── inference.py         # Inference on custom images
│   └── demo.py              # Gradio interactive demo
├── data/                    # Dataset cache (Oxford-IIIT Pet)
├── resultats/               # Generated images & model weights
├── requirements.txt
├── Dockerfile
├── docker-compose.yml
├── .dockerignore
├── README.md
└── EXPLICATION.md           # Oral presentation notes
```

---

## Getting Started

### Prerequisites

- Python 3.11+
- (Optional) Docker & Docker Compose

### Local Setup

```bash
# Install dependencies
pip install -r requirements.txt

# Train the model (downloads dataset automatically, ~800 MB)
python -m src.train

# Generate prediction visualizations
python -m src.inference

# Run interactive demo (opens http://127.0.0.1:7860)
python -m src.demo

```

### Docker Setup

```bash
# Build and run the Gradio demo
docker compose up --build

# Open http://localhost:7860
```

The demo allows you to:
- Upload any photo of a cat or dog
- See the **pink overlay mask** in real-time
- See the **isolated animal on white background**
- Use your webcam for live segmentation

---

## Key Technical Decisions

### 1. Loss Function: CrossEntropy + Dice Loss
- **CrossEntropy**: Compares each pixel to the ground truth
- **Dice Loss**: Measures the overlap between predicted and true masks (better for imbalanced classes where the animal occupies few pixels)
- **Combination (50/50)**: Leverages the strengths of both

### 2. Data Augmentation
- Random horizontal flip
- Random rotation (±15°)
- Helps the model generalize to different poses and orientations

### 3. Resolution Trade-off
- 96×96 resolution keeps training fast on CPU (about 12 min for 12 epochs on an 8-core laptop)
- Inference runs at the same 96×96 size: predicting at a larger size than the training size gave noticeably worse masks

---

## What I Learned

1. **Skip connections are crucial**: Without them, the decoder would lose fine spatial details
2. **Dice Loss solves class imbalance**: The animal often occupies <20% of pixels, and Dice Loss handles this better than pure CrossEntropy
3. **Gradio is perfect for demos**: Minimal code, maximum visual impact for LinkedIn/presentations

---

## Next Steps

- [ ] Try U-Net++ or Attention U-Net for better results
- [ ] Add Test Time Augmentation (TTA) for higher IoU
- [ ] Deploy on Hugging Face Spaces for a permanent public demo
- [ ] Train on higher resolution (256×256) with a GPU
- [ ] Add Grad-CAM to visualize what the model "looks at"

