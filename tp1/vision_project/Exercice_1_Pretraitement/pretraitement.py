import cv2
import sys

image_path = sys.argv[1] if len(sys.argv) > 1 else 'image.jpg'
img = cv2.imread(image_path)
if img is None:
    print("Erreur : image non trouvee")
    sys.exit(1)

gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
blur = cv2.GaussianBlur(gray, (5, 5), 0)
resized = cv2.resize(blur, (320, 240))
cv2.imwrite('resultats/image_pretraitee.jpg', resized)
print("Pretraitement termine : image_pretraitee.jpg (320x240)")
