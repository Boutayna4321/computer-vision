import cv2
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import sys

image_path = sys.argv[1] if len(sys.argv) > 1 else 'image.jpg'
img = cv2.imread(image_path)
if img is None:
    print("Erreur : image non trouvee")
    sys.exit(1)

gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
blur = cv2.GaussianBlur(gray, (5, 5), 0)
edges = cv2.Canny(blur, 100, 200)

fig, axes = plt.subplots(2, 2, figsize=(10, 10))
axes[0, 0].imshow(cv2.cvtColor(img, cv2.COLOR_BGR2RGB))
axes[0, 0].set_title('Originale')
axes[0, 0].axis('off')

axes[0, 1].imshow(gray, cmap='gray')
axes[0, 1].set_title('Gris')
axes[0, 1].axis('off')

axes[1, 0].imshow(blur, cmap='gray')
axes[1, 0].set_title('Flou Gaussien')
axes[1, 0].axis('off')

axes[1, 1].imshow(edges, cmap='gray')
axes[1, 1].set_title('Contours Canny')
axes[1, 1].axis('off')

plt.tight_layout()
plt.savefig('resultats/analyse_complete.jpg', dpi=150)
plt.close()

plt.hist(gray.ravel(), 256, [0, 256])
plt.title("Histogramme des niveaux de gris")
plt.xlabel("Niveau de gris")
plt.ylabel("Frequence")
plt.savefig('resultats/histogramme.jpg', dpi=150)
plt.close()

cv2.imwrite('resultats/contours.jpg', edges)
print("Analyse image terminee : contours.jpg, histogramme.jpg, analyse_complete.jpg")
