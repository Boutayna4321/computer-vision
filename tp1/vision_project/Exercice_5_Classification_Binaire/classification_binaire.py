import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from sklearn.datasets import load_breast_cancer
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.neighbors import KNeighborsClassifier
from sklearn.svm import SVC
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, ConfusionMatrixDisplay

data = load_breast_cancer()
X = data.data
y = data.target

print("Taille du dataset :", X.shape)
print("Classes :", np.unique(y))

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

scaler = StandardScaler()
X_train = scaler.fit_transform(X_train)
X_test = scaler.transform(X_test)

knn = KNeighborsClassifier(n_neighbors=5)
knn.fit(X_train, y_train)
y_pred_knn = knn.predict(X_test)
print("Precision K-NN :", accuracy_score(y_test, y_pred_knn))

svm = SVC(kernel='linear')
svm.fit(X_train, y_train)
y_pred_svm = svm.predict(X_test)
print("Precision SVM :", accuracy_score(y_test, y_pred_svm))

softmax = LogisticRegression(max_iter=1000)
softmax.fit(X_train, y_train)
y_pred_softmax = softmax.predict(X_test)
print("Precision Softmax :", accuracy_score(y_test, y_pred_softmax))

disp = ConfusionMatrixDisplay.from_predictions(y_test, y_pred_knn)
disp.plot()
plt.title("Matrice de confusion K-NN")
plt.savefig('resultats/knn_confusion.png', dpi=150, bbox_inches='tight')
plt.close()

disp = ConfusionMatrixDisplay.from_predictions(y_test, y_pred_svm)
disp.plot()
plt.title("Matrice de confusion SVM")
plt.savefig('resultats/svm_confusion.png', dpi=150, bbox_inches='tight')
plt.close()

disp = ConfusionMatrixDisplay.from_predictions(y_test, y_pred_softmax)
disp.plot()
plt.title("Matrice de confusion Softmax")
plt.savefig('resultats/softmax_confusion.png', dpi=150, bbox_inches='tight')
plt.close()

print("Classification terminee")
