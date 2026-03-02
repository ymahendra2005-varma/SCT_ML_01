# Import required libraries
import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
import matplotlib.pyplot as plt
from io import StringIO

# Create CSV data inside the code
csv_data = """square_footage,bedrooms,bathrooms,price
1500,3,2,300000
1800,4,3,400000
1200,2,1,200000
2000,4,3,450000
1700,3,2,350000
1600,3,2,320000
2200,5,4,500000
1400,2,2,280000
1900,4,3,420000
2100,4,3,480000
"""

# Read CSV data into pandas dataframe
data = pd.read_csv(StringIO(csv_data))

# Display dataset
print("Dataset:")
print(data)

# Select features (independent variables)
X = data[['square_footage', 'bedrooms', 'bathrooms']]

# Select target (dependent variable)
y = data['price']

# Split into training and testing sets
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

# Create Linear Regression model
model = LinearRegression()

# Train model
model.fit(X_train, y_train)

# Make predictions
y_pred = model.predict(X_test)

# Print coefficients
print("\nModel Coefficients:")
print("Square Footage:", model.coef_[0])
print("Bedrooms:", model.coef_[1])
print("Bathrooms:", model.coef_[2])

print("\nIntercept:", model.intercept_)

# Model evaluation
print("\nEvaluation:")
print("Mean Absolute Error:", mean_absolute_error(y_test, y_pred))
print("Mean Squared Error:", mean_squared_error(y_test, y_pred))
print("R2 Score:", r2_score(y_test, y_pred))

# Predict price for new house
new_house = [[2000, 3, 2]]
predicted_price = model.predict(new_house)

print("\nPredicted price for house (2000 sq ft, 3 bed, 2 bath):", predicted_price[0])

# Plot graph
plt.scatter(y_test, y_pred)
plt.xlabel("Actual Price")
plt.ylabel("Predicted Price")
plt.title("Actual vs Predicted House Price")
plt.show()