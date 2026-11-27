# Computer Vision — from pixels to segmentation

Coursework and mini-projects from the Computer Vision module of my Master's in Software Engineering and Artificial Intelligence (ENSA Fès, 2025-2026).

The repository follows the course from classical image processing to deep learning: preprocessing, hand-crafted features, classical classifiers, CNNs, transfer learning and semantic segmentation.

![U-Net segmentation on Oxford-IIIT Pet](mini_projet_unet_segmentation_pets/resultats/unet_predictions.png)

## Contents

| Folder | Topic | Tools |
|---|---|---|
| [`tp1/vision_project`](tp1/vision_project) | Preprocessing, edges (Canny), histograms, ORB keypoints, Fourier transform, Gabor filters, binary classification with k-NN, SVM and softmax | OpenCV, NumPy, scikit-learn |
| [`tp2`](tp2) | CNN classification on MNIST and Fashion-MNIST | PyTorch |
| [`tp2 part 2`](tp2%20part%202) | VGG-like CNN on CIFAR-10; transfer learning on cats vs dogs (VGG16, MobileNetV2, ResNet50, EfficientNetB0) | TensorFlow / Keras |
| [`mini_projet_unet_segmentation`](mini_projet_unet_segmentation) | U-Net on a synthetic shapes dataset (multi-class segmentation) | PyTorch |
| [`mini_projet_unet_segmentation_pets`](mini_projet_unet_segmentation_pets) | U-Net segmentation of cats and dogs on Oxford-IIIT Pet, with a Gradio demo and Docker | PyTorch, Gradio, Docker |

Each folder has its own README with the exercise, how to run it and the results. Datasets are not committed: the scripts download them on first run.

## Highlights

- **Segmentation (U-Net, Oxford-IIIT Pet):** encoder-decoder with skip connections, CrossEntropy + Dice loss, trained on CPU. See [its README](mini_projet_unet_segmentation_pets/README.md) for metrics and the demo.
- **Transfer learning:** four pretrained backbones compared on the same task, with accuracy and ROC curves in `tp2 part 2/Exercice_2_TransferLearning_CatsDogs/resultats`.
- **Classical vs learned features:** TP1 builds features by hand (edges, ORB, Fourier, Gabor); TP2 lets the CNN learn them.

## Author

Boutayna Metarfi — [LinkedIn](https://www.linkedin.com/in/boutayna-metarfi-35266622b/) · [GitHub](https://github.com/Boutayna4321)
