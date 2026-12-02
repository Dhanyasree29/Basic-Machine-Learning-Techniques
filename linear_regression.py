import numpy as np
from sklearn.linear_model import LinearRegression
import matplotlib.pyplot as plt

X = np.array([[1],[2],[3],[4],[5]])
y = np.array([2,4,6,8,10])

model = LinearRegression()
model.fit(X, y)
print("Prediction for 6:", model.predict([[6]]))
plt.scatter(X, y)
plt.plot(X, model.predict(X), color='red')
plt.show()
