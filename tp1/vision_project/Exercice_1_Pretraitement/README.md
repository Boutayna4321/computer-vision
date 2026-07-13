# Exercice 1 - Acquisition et prétraitement

## Objectif
Capturer ou charger une image, appliquer un prétraitement et sauvegarder le résultat.

## Travail demandé
1. Charger une image (depuis la webcam ou un fichier)
2. Convertir en niveaux de gris
3. Appliquer un filtre (Gaussien ou Médian)
4. Redimensionner l'image en 320 × 240
5. Sauvegarder l'image prétraitée

## Méthodologie
- **Chargement** : Mode `webcam` (capture directe avec `cv2.VideoCapture(0)`) ou `image` (chemin fichier via `cv2.imread`)
- **Conversion en gris** : `cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)`
- **Filtrage** : Flou gaussien `cv2.GaussianBlur(gray, (5, 5), 0)`
- **Redimensionnement** : `cv2.resize(blur, (320, 240))`
- **Sauvegarde** : `cv2.imwrite('resultats/image_pretraitee.jpg', resized)`

## Résultats
- `resultats/image_pretraitee.jpg` - Image prétraitée (320×240)

## Exécution
```bash
python pretraitement.py image.jpg
```
