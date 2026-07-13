import cv2
import numpy as np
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
edges = cv2.Canny(gray, 100, 200)

hist = cv2.calcHist([gray], [0], None, [256], [0, 256])
plt.figure(figsize=(8, 4))
plt.plot(hist)
plt.title("Histogramme")
plt.xlabel("Niveau de gris")
plt.ylabel("Nombre de pixels")
plt.savefig('resultats/histogramme.jpg', dpi=150)
plt.close()

orb = cv2.ORB_create()
kp = orb.detect(gray, None)
kp_img = cv2.drawKeypoints(gray, kp, None, color=(0, 255, 0), flags=0)

f = np.fft.fft2(gray)
fshift = np.fft.fftshift(f)
magnitude = 20 * np.log(np.abs(fshift) + 1)
magnitude = cv2.normalize(magnitude, None, 0, 255, cv2.NORM_MINMAX, dtype=cv2.CV_8U)

kernel = cv2.getGaborKernel((21, 21), 8.0, np.pi/4, 10.0, 0.5, 0, ktype=cv2.CV_32F)
gabor = cv2.filter2D(gray, cv2.CV_8UC3, kernel)

cv2.imwrite('resultats/contours.jpg', edges)
cv2.imwrite('resultats/orb_keypoints.jpg', kp_img)
cv2.imwrite('resultats/fourier_magnitude.jpg', magnitude)
cv2.imwrite('resultats/gabor_filter.jpg', gabor)
print("Representation terminee")
