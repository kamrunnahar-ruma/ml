
import pandas as pd
import matplotlib.pyplot as plt

from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_squared_error, r2_score

data = {
    "Study_Hours": [2, 3, 4, 5, 6, 7, 8, 9, 10, 11],
    "Attendance": [50, 55, 60, 65, 70, 75, 80, 85, 90, 95],
    "Assignment_Marks": [40, 45, 50, 55, 60, 65, 70, 75, 80, 85],
    "Exam_Marks": [35, 40, 45, 50, 55, 65, 70, 75, 85, 90]
}

df = pd.DataFrame(data)

print("Student Dataset:")
print(df)


X = df[["Study_Hours", "Attendance", "Assignment_Marks"]]
y = df["Exam_Marks"]


X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.20,
    random_state=42
)


model = LinearRegression()

model.fit(X_train, y_train)



y_pred = model.predict(X_test)

print("\nActual Exam Marks:")
print(y_test.values)

print("\nPredicted Exam Marks:")
print(y_pred)


mse = mean_squared_error(y_test, y_pred)
r2 = r2_score(y_test, y_pred)

print("\nModel Evaluation:")
print("Mean Squared Error:", mse)
print("R2 Score:", r2)

print("\nRegression Coefficients:")
for feature, coefficient in zip(X.columns, model.coef_):
    print(feature, ":", coefficient)

print("Intercept:", model.intercept_)


new_student = pd.DataFrame({
    "Study_Hours": [6],
    "Attendance": [80],
    "Assignment_Marks": [75]
})

predicted_marks = model.predict(new_student)

print("\nNew Student Information:")
print(new_student)

print("\nPredicted Exam Marks:", predicted_marks[0])


plt.figure(figsize=(8, 5))

plt.scatter(
    y_test,
    y_pred,
    color="blue",
    label="Predicted Marks"
)

plt.plot(
    [y.min(), y.max()],
    [y.min(), y.max()],
    color="red",
    label="Perfect Prediction Line"
)

plt.xlabel("Actual Exam Marks")
plt.ylabel("Predicted Exam Marks")
plt.title("Multiple Linear Regression")

plt.legend()
plt.grid(True)
plt.tight_layout()
plt.show()

print("\nMultiple Linear Regression Completed!")