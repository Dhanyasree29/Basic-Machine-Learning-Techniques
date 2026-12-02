import numpy as np
from sklearn.neighbors import KNeighborsClassifier

# X = [Height, Weight], y = Male (0) / Female (1)
X = np.array([[170, 70], [180, 80], [160, 55], [155, 50], [175, 75]])
y = np.array([0, 0, 1, 1, 0])

model = KNeighborsClassifier(n_neighbors=3)
model.fit(X, y)

print("Prediction for [165, 60]:", model.predict([[165, 60]]))
