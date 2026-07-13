# Exercice 4 - Représentation et description d'images

## Objectif
Extraire différentes représentations d'une image : contours, histogramme, points d'intérêt, analyse fréquentielle.

## Travail demandé
1. Charger une image couleur
2. Convertir en niveaux de gris
3. Détecter les contours
4. Calculer l'histogramme
5. Détecter des points clés locaux (ORB)
6. Appliquer Fourier et filtrage Gabor
7. Sauvegarder les résultats

## Méthodologie
- **Contours Canny** : `cv2.Canny(gray, 100, 200)`
- **Histogramme** : `cv2.calcHist([gray], [0], None, [256], [0, 256])`
- **ORB** : `cv2.ORB_create()` + `cv2.drawKeypoints(gray, kp, None, color=(0,255,0))`
- **Fourier** : `np.fft.fft2(gray)` → magnitude spectrale
- **Gabor** : `cv2.getGaborKernel((21,21), 8.0, np.pi/4, 10.0, 0.5, 0)` + `cv2.filter2D`

## Résultats
- `resultats/contours.jpg` - Contours Canny
- `resultats/histogramme.jpg` - Histogramme
- `resultats/orb_keypoints.jpg` - Points d'intérêt ORB
- `resultats/fourier_magnitude.jpg` - Magnitude spectrale (Fourier)
- `resultats/gabor_filter.jpg` - Filtre de Gabor appliqué

## Exécution
```bash
python representation.py image.jpg
```
