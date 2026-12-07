
import pandas as pd
import matplotlib.pyplot as plt

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.metrics import accuracy_score, confusion_matrix, classification_report

# Create sample dataset
data = {
    'Study_Hours': [1, 2, 3, 4, 5, 6, 7, 8, 9, 10,
                    2, 3, 4, 5, 6, 7, 8, 9, 1, 10],
    'Attendance': [30, 40, 45, 50, 60, 65, 70, 80, 90, 95,
                   35, 45, 55, 60, 70, 75, 85, 95, 25, 98],
    'Assignment_Marks': [20, 25, 30, 35, 45, 50, 60, 70, 85, 95,
                         22, 30, 38, 48, 55, 65, 75, 88, 15, 98],
    'Result': [0, 0, 0, 0, 1, 1, 1, 1, 1, 1,
               0, 0, 0, 1, 1, 1, 1, 1, 0, 1]
}

df = pd.DataFrame(data)

print("Student Dataset:")
print(df)

# Separate features and target
X = df.drop('Result', axis=1)
y = df['Result']

# Split dataset
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.25, random_state=42, stratify=y
)

# Create Logistic Regression pipeline
model = Pipeline([
    ('scaler', StandardScaler()),
    ('classifier', LogisticRegression())
])

# Train model
model.fit(X_train, y_train)

# Make predictions
y_pred = model.predict(X_test)

# Evaluate model
print("\nAccuracy:", accuracy_score(y_test, y_pred))

print("\nConfusion Matrix:")
print(confusion_matrix(y_test, y_pred))

print("\nClassification Report:")
print(classification_report(y_test, y_pred, zero_division=0))

# Predict a new student's result
new_student = pd.DataFrame({
    'Study_Hours': [6],
    'Attendance': [75],
    'Assignment_Marks': [65]
})

prediction = model.predict(new_student)

print("\nNew Student Prediction:")
if prediction[0] == 1:
    print("Pass")
else:
    print("Fail")

# Visualize confusion matrix
cm = confusion_matrix(y_test, y_pred)

plt.figure(figsize=(5, 4))
plt.imshow(cm, cmap='Blues')
plt.title('Pass/Fail Prediction')
plt.xlabel('Predicted Result')
plt.ylabel('Actual Result')
plt.xticks([0, 1], ['Fail', 'Pass'])
plt.yticks([0, 1], ['Fail', 'Pass'])

for i in range(2):
    for j in range(2):
        plt.text(j, i, cm[i, j], ha='center', va='center')

plt.tight_layout()
plt.show()
