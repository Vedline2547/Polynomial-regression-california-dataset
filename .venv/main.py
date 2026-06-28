import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.datasets import fetch_california_housing
from sklearn.preprocessing import PolynomialFeatures
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_squared_error
# Load California Housing Dataset
data = fetch_california_housing(as_frame=True)
df = data.frame
# Select feature(Median Income) and target (Median House Value)
X = df[["MedInc"]]
y = df[["MedHouseVal"]]
# Transform features to polynomial features
poly = PolynomialFeatures(degree=2,include_bias=True)
X_poly = poly.fit_transform(X)
# Fit Polynomial regression model
model = LinearRegression()
model.fit(X_poly,y)
# Make predictions
y_pred = model.predict(X_poly)
# Plot Actual vs Predicted Values
plt.figure(figsize=(10,6))
plt.scatter(X,y,color="blue",label="Actual Data",alpha=0.5)
plt.scatter(X,y_pred,color="red",label="Predicted Curve",alpha=0.5)
plt.title("Polynomial Regression")
plt.xlabel("Median income in California")
plt.ylabel("Median House Value in California")
plt.legend()
plt.show()
# Evaluate the model
mse = mean_squared_error(y_pred,y)
print("Mean Squared Error: ",mse)

