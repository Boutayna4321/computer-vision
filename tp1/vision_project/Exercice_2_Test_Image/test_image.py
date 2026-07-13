import cv2
import sys

image_path = sys.argv[1] if len(sys.argv) > 1 else 'image.jpg'
img = cv2.imread(image_path)
if img is None:
    print("Erreur : image non trouvee")
    sys.exit(1)

gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
cv2.imwrite('resultats/gray.jpg', gray)
print("Test image termine : gray.jpg")
