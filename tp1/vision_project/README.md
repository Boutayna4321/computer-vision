# Rapport TP - Vision par Ordinateur
**Ensa-ILIA - Filière DLA - Semestre 3 - Année 2025-2026**

## Structure

```
vision_project/
├── Rapport_TP_Vision.html          # Rapport complet (ouvrir dans navigateur)
├── README.md                        # Ce fichier
├── image.jpg                        # Image source utilisée pour les tests
├── TP1.pdf                          # Énoncé du TP
│
├── Exercice_1_Pretraitement/
├── Exercice_2_Test_Image/
├── Exercice_3_Analyse_Image/
├── Exercice_4_Representation/
└── Exercice_5_Classification_Binaire/
```

## Pour le professeur

Ouvrir le fichier **`Rapport_TP_Vision.html`** dans un navigateur web pour consulter le rapport complet avec toutes les images, codes sources et résultats.

## Résumé des exercices

| Ex | Sujet | Outils |
|----|-------|--------|
| 1 | Prétraitement | cv2 imread, cvtColor, GaussianBlur, resize |
| 2 | Test Image | cv2 cvtColor BGR2GRAY |
| 3 | Analyse Image | Canny, calcHist, plt.hist |
| 4 | Représentations | ORB, FFT, Gabor, Canny |
| 5 | Classification | K-NN, SVM, Softmax (scikit-learn) |

## Installation des dépendances

```bash
pip install opencv-python numpy scikit-learn matplotlib
```
