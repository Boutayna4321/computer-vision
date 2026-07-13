# Exercice 3 - Analyse d'image

## Objectif
Comprendre les propriétés d'une image à travers différentes transformations.

## Travail demandé
1. Charger une image
2. Convertir en niveaux de gris
3. Afficher : histogramme, contours
4. Appliquer un filtre (Gaussien)

### Questions du TP
1. Pourquoi on convertit en niveaux de gris ?
2. Quel est l'effet du filtre Gaussian ?
3. Que représentent les contours ?
4. Que montre l'histogramme ?

## Méthodologie
- **Gris** : `cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)`
- **Filtrage** : `cv2.GaussianBlur(gray, (5, 5), 0)`
- **Contours** : `cv2.Canny(blur, 100, 200)`
- **Histogramme** : `plt.hist(gray.ravel(), 256, [0, 256])`

## Résultats
- `resultats/analyse_complete.jpg` - Vue d'ensemble (originale, gris, flou, contours)
- `resultats/contours.jpg` - Détection de contours Canny
- `resultats/histogramme.jpg` - Histogramme des niveaux de gris

## Exécution
```bash
python analyse_image.py image.jpg
```
