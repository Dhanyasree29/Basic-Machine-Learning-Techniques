import numpy as np
from sklearn.svm import SVC

X = np.array([[1, 30], [2, 40], [3, 50], [6, 70], [7, 80], [8, 90]])
y = np.array([0, 0, 0, 1, 1, 1])

model = SVC()
model.fit(X, y)

print("Prediction for [4, 55]:", model.predict([[4, 55]]))
print("Prediction for [7, 75]:", model.predict([[7, 75]]))
