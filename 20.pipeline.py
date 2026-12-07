
import pandas as pd
import matplotlib.pyplot as plt

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score

from sklearn.linear_model import LogisticRegression
from sklearn.neighbors import KNeighborsClassifier
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.svm import SVC

# Create sample dataset
data = {
    'Study_Hours': [2, 3, 4, 5, 6, 7, 8, 9, 1, 3,
                    5, 6, 7, 8, 9, 2, 4, 6, 8, 10],
    'Attendance': [50, 55, 60, 65, 70, 75, 80, 90, 40, 55,
                   65, 70, 80, 85, 95, 45, 60, 75, 90, 98],
    'Assignment_Marks': [40, 45, 50, 55, 65, 70, 75, 85, 30, 42,
                         55, 65, 72, 80, 90, 35, 48, 68, 82, 95],
    'Previous_Marks': [35, 40, 45, 50, 60, 65, 70, 80, 25, 38,
                       52, 62, 70, 78, 88, 30, 45, 65, 80, 95],
    'Result': [0, 0, 0, 0, 1, 1, 1, 1, 0, 0,
              0, 1, 1, 1, 1, 0, 0, 1, 1, 1]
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

# Define machine learning models
models = {
    'Logistic Regression': LogisticRegression(),
    'KNN': KNeighborsClassifier(n_neighbors=3),
    'Decision Tree': DecisionTreeClassifier(random_state=42),
    'Random Forest': RandomForestClassifier(n_estimators=100, random_state=42),
    'SVM': SVC(kernel='linear')
}

results = []

# Train and evaluate models
for name, model in models.items():

    pipeline = Pipeline([
        ('scaler', StandardScaler()),
        ('classifier', model)
    ])

    pipeline.fit(X_train, y_train)
    y_pred = pipeline.predict(X_test)

    results.append({
        'Model': name,
        'Accuracy': accuracy_score(y_test, y_pred),
        'Precision': precision_score(y_test, y_pred, zero_division=0),
        'Recall': recall_score(y_test, y_pred, zero_division=0),
        'F1-Score': f1_score(y_test, y_pred, zero_division=0)
    })

# Display comparison
results_df = pd.DataFrame(results)

print("\nModel Performance Comparison:")
print(results_df.round(3).to_string(index=False))

# Find best model
best_model = results_df.loc[results_df['Accuracy'].idxmax()]

print("\nBest Performing Model:")
print(best_model)

# Visualize model accuracy
plt.figure(figsize=(9, 5))
plt.bar(results_df['Model'], results_df['Accuracy'])
plt.title('Comparison of Machine Learning Models')
plt.xlabel('Machine Learning Models')
plt.ylabel('Accuracy')
plt.ylim(0, 1.1)
plt.xticks(rotation=20)
plt.tight_layout()
plt.show()
