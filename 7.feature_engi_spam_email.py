import pandas as pd
from sklearn.feature_extraction.text import CountVectorizer, TfidfVectorizer

# Create SMS Dataset
data = {
    'Message': [
        'Congratulations! You have won a free prize',
        'Hey, how are you?',
        'Claim your free cash reward now',
        'Are you coming to class today?',
        'Win a free ticket by clicking this link'
    ],
    'Label': ['Spam', 'Ham', 'Spam', 'Ham', 'Spam']
}

df = pd.DataFrame(data)

# Display Dataset
print("Original SMS Dataset:")
print(df)

# 1. Bag of Words Feature Extraction
print("\n===== Bag of Words =====")
count_vectorizer = CountVectorizer()
bow_features = count_vectorizer.fit_transform(df['Message'])

bow_df = pd.DataFrame(
    bow_features.toarray(),
    columns=count_vectorizer.get_feature_names_out()
)

print("Vocabulary:")
print(count_vectorizer.get_feature_names_out())
print("\nBag of Words Features:")
print(bow_df)

# 2. TF-IDF Feature Extraction
print("\n===== TF-IDF =====")
tfidf_vectorizer = TfidfVectorizer()
tfidf_features = tfidf_vectorizer.fit_transform(df['Message'])

tfidf_df = pd.DataFrame(
    tfidf_features.toarray(),
    columns=tfidf_vectorizer.get_feature_names_out()
)

print("TF-IDF Features:")
print(tfidf_df.round(2))

# 3. Display Labels
print("\nSMS Labels:")
print(df['Label'])

# Save Feature Data
bow_df['Label'] = df['Label']
bow_df.to_csv('sms_spam_features.csv', index=False)

print("\nFeature dataset saved successfully!")