
import pandas as pd
import matplotlib.pyplot as plt

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.metrics import accuracy_score, confusion_matrix, classification_report

# Create sample dataset
data = {
    'Age': [25, 30, 35, 40, 45, 50, 55, 60, 65, 70,
            28, 38, 48, 58, 68, 32, 42, 52, 62, 72],
    'Cholesterol': [180, 190, 200, 210, 220, 230, 240, 250, 260, 270,
                    185, 195, 215, 235, 255, 188, 205, 225, 245, 275],
    'Blood_Pressure': [110, 115, 120, 125, 130, 135, 140, 145, 150, 155,
                       112, 118, 128, 138, 148, 116, 122, 132, 142, 158],
    'Max_Heart_Rate': [190, 185, 180, 175, 170, 165, 160, 155, 150, 145,
                       188, 178, 168, 158, 148, 184, 174, 164, 154, 140],
    'Heart_Disease': [0, 0, 0, 0, 0, 1, 1, 1, 1, 1,
                      0, 0, 0, 1, 1, 0, 0, 1, 1, 1]
}

df = pd.DataFrame(data)

print("Heart Disease Dataset:")
print(df)

# Separate features and target
X = df.drop('Heart_Disease', axis=1)
y = df['Heart_Disease']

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

# Predict results
y_pred = model.predict(X_test)

# Evaluate model
print("\nAccuracy:", accuracy_score(y_test, y_pred))
print("\nConfusion Matrix:")
print(confusion_matrix(y_test, y_pred))

print("\nClassification Report:")
print(classification_report(y_test, y_pred, zero_division=0))

# Predict for a new patient
new_patient = pd.DataFrame({
    'Age': [55],
    'Cholesterol': [240],
    'Blood_Pressure': [140],
    'Max_Heart_Rate': [160]
})

prediction = model.predict(new_patient)

print("\nNew Patient Prediction:")
if prediction[0] == 1:
    print("Heart Disease Detected")
else:
    print("No Heart Disease Detected")

# Plot confusion matrix
cm = confusion_matrix(y_test, y_pred)

plt.figure(figsize=(5, 4))
plt.imshow(cm, cmap='Blues')
plt.title('Heart Disease Prediction')
plt.xlabel('Predicted')
plt.ylabel('Actual')
plt.xticks([0, 1], ['No Disease', 'Disease'])
plt.yticks([0, 1], ['No Disease', 'Disease'])

for i in range(2):
    for j in range(2):
        plt.text(j, i, cm[i, j], ha='center', va='center')

plt.tight_layout()
plt.show()
