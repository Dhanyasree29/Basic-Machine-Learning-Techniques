# Multivariate Linear Regression
import numpy as np
from sklearn.linear_model import LinearRegression

# X = [Hours studied, Previous marks]
X = np.array([[2, 50], [4, 60], [6, 70], [8, 80], [10, 90]])
y = np.array([55, 65, 75, 85, 95])

model = LinearRegression()
model.fit(X, y)

print("Prediction for [5, 65]:", model.predict([[5, 65]]))
