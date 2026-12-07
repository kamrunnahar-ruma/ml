
import pandas as pd
import matplotlib.pyplot as plt

from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

# Create sample dataset
data = {
    'Experience': [1, 2, 3, 4, 5, 6, 7, 8, 9, 10],
    'Salary': [25000, 30000, 35000, 40000, 45000,
               50000, 55000, 60000, 65000, 70000]
}

df = pd.DataFrame(data)

print("Salary Dataset:")
print(df)

# Separate features and target
X = df[['Experience']]
y = df['Salary']

# Split dataset
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

# Create and train model
model = LinearRegression()
model.fit(X_train, y_train)

# Predict salary
y_pred = model.predict(X_test)

print("\nActual vs Predicted Salary:")
print(pd.DataFrame({
    'Actual Salary': y_test.values,
    'Predicted Salary': y_pred.round(2)
}))

# Evaluate model
print("\nMean Absolute Error:", mean_absolute_error(y_test, y_pred))
print("Mean Squared Error:", mean_squared_error(y_test, y_pred))
print("R2 Score:", r2_score(y_test, y_pred))

# Predict salary for new experience
new_experience = pd.DataFrame({'Experience': [6]})
predicted_salary = model.predict(new_experience)

print("\nPredicted Salary for 6 Years Experience:",
      round(predicted_salary[0], 2))

# Visualize regression line
plt.scatter(X, y, color='blue', label='Actual Data')
plt.plot(X, model.predict(X), color='red', label='Regression Line')
plt.xlabel('Years of Experience')
plt.ylabel('Salary')
plt.title('Salary Prediction Using Linear Regression')
plt.legend()
plt.show()
