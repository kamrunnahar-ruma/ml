import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
from sklearn.metrics import accuracy_score, classification_report

# Create dataset
data = {
    'Study_Hours': [2, 3, 4, 5, 6, 7, 8, 1, 2, 4,
                    5, 6, 7, 8, 9, 3, 4, 6, 7, 9],
    'Attendance': [50, 55, 60, 65, 70, 75, 80, 45, 50, 60,
                   65, 70, 75, 85, 90, 55, 60, 70, 80, 95],
    'Result': [0, 0, 0, 1, 1, 1, 1, 0, 0, 0,
               1, 1, 1, 1, 1, 0, 0, 1, 1, 1]
}

df = pd.DataFrame(data)

# Separate features and target
X = df[['Study_Hours', 'Attendance']]
y = df['Result']

# Split dataset into training and testing sets
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)

# Create and train model
model = make_pipeline(
    StandardScaler(),
    LogisticRegression()
)

model.fit(X_train, y_train)

# Make predictions
y_pred = model.predict(X_test)

# Evaluate model
print("Training Samples:", len(X_train))
print("Testing Samples:", len(X_test))
print("Accuracy:", accuracy_score(y_test, y_pred))
print("\nClassification Report:")
print(classification_report(y_test, y_pred, zero_division=0))