# Exercice 2 - Test Image (Chargement et conversion)

## Objectif
Charger une image couleur, la convertir en niveaux de gris et sauvegarder le résultat.

## Travail demandé
1. **Charger une image** : `cv2.imread('image.jpg')`
2. **Convertir en gris** : `cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)`
3. **Afficher** : Fenêtre image originale + fenêtre image grise
4. **Sauvegarder** : `cv2.imwrite('gray.jpg', gray)`

## Résultats
- `resultats/gray.jpg` - Image en niveaux de gris

## Exécution
```bash
python test_image.py image.jpg
```
