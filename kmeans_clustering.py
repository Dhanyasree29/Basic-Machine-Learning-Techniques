import numpy as np
from sklearn.cluster import KMeans

X = np.array([[20, 30], [21, 35], [40, 80], [42, 85], [60, 20], [62, 25]])

model = KMeans(n_clusters=3)
model.fit(X)

print("Cluster Labels:", model.labels_)
print("Prediction for [45, 80]:", model.predict([[45, 80]]))
