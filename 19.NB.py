
import pandas as pd
import matplotlib.pyplot as plt

from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import CountVectorizer
from sklearn.naive_bayes import MultinomialNB
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix

# Create sample email dataset
data = {
    'Email': [
        'Win a free prize now',
        'Claim your free gift',
        'Congratulations you won money',
        'Get free cash today',
        'Limited offer buy now',
        'You have won a lottery',
        'Meeting scheduled for tomorrow',
        'Please submit your assignment',
        'Project discussion is tomorrow',
        'Can we meet today',
        'Please check your email',
        'The class starts at 10 am',
        'Your exam result is published',
        'Send me the project report',
        'Free entry in the competition',
        'Win cash rewards now'
    ],
    'Label': [
        'Spam', 'Spam', 'Spam', 'Spam', 'Spam', 'Spam',
        'Ham', 'Ham', 'Ham', 'Ham', 'Ham', 'Ham',
        'Ham', 'Ham', 'Spam', 'Spam'
    ]
}

df = pd.DataFrame(data)

print("Email Dataset:")
print(df)

# Convert text into numerical features
vectorizer = CountVectorizer()
X = vectorizer.fit_transform(df['Email'])
y = df['Label']

# Split dataset
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.25, random_state=42, stratify=y
)

# Train Naive Bayes model
model = MultinomialNB()
model.fit(X_train, y_train)

# Predict test emails
y_pred = model.predict(X_test)

# Evaluate model
print("\nAccuracy:", accuracy_score(y_test, y_pred))
print("\nClassification Report:")
print(classification_report(y_test, y_pred, zero_division=0))

# Confusion Matrix
cm = confusion_matrix(y_test, y_pred, labels=['Ham', 'Spam'])

plt.figure(figsize=(5, 4))
plt.imshow(cm, cmap='Blues')
plt.title('Email Spam Detection')
plt.xlabel('Predicted Label')
plt.ylabel('Actual Label')
plt.xticks([0, 1], ['Ham', 'Spam'])
plt.yticks([0, 1], ['Ham', 'Spam'])

for i in range(2):
    for j in range(2):
        plt.text(j, i, cm[i, j], ha='center', va='center')

plt.tight_layout()
plt.show()

# Test a new email
new_email = ["Congratulations! You won free cash"]
new_email_vector = vectorizer.transform(new_email)

prediction = model.predict(new_email_vector)

print("\nNew Email:", new_email[0])
print("Prediction:", prediction[0])
