
import csv
import pandas as pd
import matplotlib.pyplot as plt

from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

# ==========================================
# PROBLEM 1: CREATE EMPLOYEE SALARY DATASET
# ==========================================

data = [
    [101, 1, "Bachelor's", 5, 40, 25000],
    [102, 2, "Bachelor's", 6, 42, 30000],
    [103, 3, "Master's", 7, 40, 38000],
    [104, 4, "Bachelor's", 6, 45, 40000],
    [105, 5, "Master's", 8, 40, 48000],
    [106, 6, "Bachelor's", 7, 42, 50000],
    [107, 7, "Master's", 8, 40, 58000],
    [108, 8, "PhD", 9, 38, 70000],
    [109, 9, "Master's", 8, 45, 68000],
    [110, 10, "Bachelor's", 7, 40, 65000],
    [111, 2, "Master's", 8, 40, 35000],
    [112, 3, "Bachelor's", 5, 42, 32000],
    [113, 4, "PhD", 9, 38, 52000],
    [114, 5, "Bachelor's", 6, 45, 43000],
    [115, 6, "Master's", 9, 40, 55000],
    [116, 7, "Bachelor's", 7, 42, 54000],
    [117, 8, "Master's", 8, 40, 62000],
    [118, 9, "PhD", 10, 38, 78000],
    [119, 10, "Master's", 9, 45, 75000],
    [120, 1, "Bachelor's", 4, 40, 23000]
]

columns = [
    "Employee_ID",
    "Experience",
    "Education_Level",
    "Technical_Skills",
    "Working_Hours",
    "Monthly_Salary"
]

# Create CSV file using csv module
with open("employee_salary.csv", "w", newline="") as file:
    writer = csv.writer(file)
    writer.writerow(columns)
    writer.writerows(data)

print("CSV file created successfully!")

# Read dataset using Pandas
df = pd.read_csv("employee_salary.csv")

# Display dataset
print("\nEmployee Dataset:")
print(df)

# Display structure and dimensions
print("\nDataset Information:")
df.info()

print("\nDataset Dimensions:")
print(df.shape)

# Summary statistics
print("\nSummary Statistics:")
print(df.describe())

# Minimum and maximum salary
print("\nMinimum Salary:", df["Monthly_Salary"].min())
print("Maximum Salary:", df["Monthly_Salary"].max())

# Average experience
print("Average Experience:",
      df["Experience"].mean())


# ==========================================
# PROBLEM 2: SIMPLE LINEAR REGRESSION
# ==========================================

# Independent and dependent variables
X = df[["Experience"]]
y = df["Monthly_Salary"]

print("\nIndependent Variable: Experience")
print("Dependent Variable: Monthly_Salary")

# Calculate correlation
correlation = df["Experience"].corr(
    df["Monthly_Salary"]
)

print("\nCorrelation:", correlation)

# Visualize relationship using scatter plot
plt.figure(figsize=(8, 5))
plt.scatter(
    df["Experience"],
    df["Monthly_Salary"],
    color="blue"
)

plt.xlabel("Years of Experience")
plt.ylabel("Monthly Salary (TK)")
plt.title("Experience vs Monthly Salary")
plt.grid()
plt.show()

# Apply Simple Linear Regression
simple_model = LinearRegression()
simple_model.fit(X, y)

# Regression equation
slope = simple_model.coef_[0]
intercept = simple_model.intercept_

print("\nSimple Linear Regression Equation:")
print(f"Salary = {slope:.2f} * Experience + {intercept:.2f}")

print("Slope:", slope)
print("Intercept:", intercept)

# Predict salary for 5 years of experience
predicted_salary = simple_model.predict(
    pd.DataFrame({"Experience": [5]})
)

print("\nPredicted Salary for 5 Years Experience:",
      predicted_salary[0], "TK")


# ==========================================
# PROBLEM 3: MULTIPLE LINEAR REGRESSION
# ==========================================

# Convert categorical data into numerical values
df["Education_Level"] = df["Education_Level"].map({
    "Bachelor's": 1,
    "Master's": 2,
    "PhD": 3
})

print("\nAfter Encoding Education Level:")
print(df[["Education_Level"]].head())

# Select input features and target
X = df[
    ["Experience", "Education_Level", "Technical_Skills"]
]

y = df["Monthly_Salary"]

# Split dataset into 80% training and 20% testing
X_train, X_test, y_train, y_test = train_test_split(
    X, y,
    test_size=0.2,
    random_state=42
)

print("\nTraining Data Size:", X_train.shape)
print("Testing Data Size:", X_test.shape)

# Train Multiple Linear Regression model
multiple_model = LinearRegression()
multiple_model.fit(X_train, y_train)

# Predict employee salaries
y_pred = multiple_model.predict(X_test)

print("\nPredicted Salaries:")
print(y_pred)

# Evaluate Multiple Linear Regression
mae = mean_absolute_error(y_test, y_pred)
mse = mean_squared_error(y_test, y_pred)
r2 = r2_score(y_test, y_pred)

print("\nMultiple Linear Regression Evaluation:")
print("Mean Absolute Error (MAE):", mae)
print("Mean Squared Error (MSE):", mse)
print("R2 Score:", r2)

# Display regression coefficients
print("\nMultiple Regression Equation:")

print(
    f"Salary = {multiple_model.intercept_:.2f} "
    f"+ ({multiple_model.coef_[0]:.2f} * Experience) "
    f"+ ({multiple_model.coef_[1]:.2f} * Education) "
    f"+ ({multiple_model.coef_[2]:.2f} * Skills)"
)


# ==========================================
# COMPARE BOTH REGRESSION MODELS
# ==========================================

# Use the same train-test split for fair comparison
X_simple = df[["Experience"]]

Xs_train, Xs_test, ys_train, ys_test = train_test_split(
    X_simple, y,
    test_size=0.2,
    random_state=42
)

# Train Simple Linear Regression on training data
comparison_model = LinearRegression()
comparison_model.fit(Xs_train, ys_train)

simple_predictions = comparison_model.predict(Xs_test)

# Evaluate Simple Linear Regression
simple_mae = mean_absolute_error(
    ys_test, simple_predictions
)

simple_mse = mean_squared_error(
    ys_test, simple_predictions
)

simple_r2 = r2_score(
    ys_test, simple_predictions
)

# Display comparison
print("\n========== MODEL COMPARISON ==========")

print("\nSimple Linear Regression:")
print("MAE:", simple_mae)
print("MSE:", simple_mse)
print("R2 Score:", simple_r2)

print("\nMultiple Linear Regression:")
print("MAE:", mae)
print("MSE:", mse)
print("R2 Score:", r2)

# Determine the better model
if r2 > simple_r2:
    print("\nMultiple Linear Regression performs better.")
else:
    print("\nSimple Linear Regression performs better.")
