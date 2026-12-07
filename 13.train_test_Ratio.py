import pandas as pd
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
from sklearn.metrics import accuracy_score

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

X = df[['Study_Hours', 'Attendance']]
y = df['Result']

# Different train-test split ratios
ratios = [0.2, 0.3, 0.4]
accuracies = []

for test_size in ratios:
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=test_size, random_state=42, stratify=y
    )

    model = make_pipeline(
        StandardScaler(),
        LogisticRegression()
    )

    model.fit(X_train, y_train)
    y_pred = model.predict(X_test)

    accuracy = accuracy_score(y_test, y_pred)
    accuracies.append(accuracy)

    print(f"Train-Test Ratio: {int((1-test_size)*100)}:{int(test_size*100)}")
    print(f"Accuracy: {accuracy:.2f}\n")

# Plot results
labels = ['80:20', '70:30', '60:40']

plt.bar(labels, accuracies)
plt.xlabel('Train-Test Split Ratio')
plt.ylabel('Accuracy')
plt.title('Impact of Train-Test Split Ratios')
plt.ylim(0, 1.1)
plt.show()