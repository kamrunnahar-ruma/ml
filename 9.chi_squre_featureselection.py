import pandas as pd
from sklearn.feature_selection import SelectKBest, chi2
from sklearn.preprocessing import MinMaxScaler

# Create sample dataset
data = {
    'Study_Hours': [2, 3, 4, 5, 6, 7, 8, 9],
    'Attendance': [50, 55, 60, 65, 70, 75, 80, 90],
    'Assignment_Marks': [40, 45, 50, 55, 65, 70, 75, 85],
    'Sleep_Hours': [8, 7, 6, 8, 5, 6, 7, 5],
    'Result': [0, 0, 0, 0, 1, 1, 1, 1]
}

df = pd.DataFrame(data)

# Separate features and target
X = df.drop('Result', axis=1)
y = df['Result']

# Scale features to non-negative values
scaler = MinMaxScaler()
X_scaled = scaler.fit_transform(X)

# Apply Chi-Square feature selection
selector = SelectKBest(score_func=chi2, k=3)
X_selected = selector.fit_transform(X_scaled, y)

# Display feature scores
scores = pd.DataFrame({
    'Feature': X.columns,
    'Chi2 Score': selector.scores_,
    'P-Value': selector.pvalues_
})

scores = scores.sort_values(by='Chi2 Score', ascending=False)

print("Chi-Square Feature Scores:")
print(scores)

# Display selected features
selected_features = X.columns[selector.get_support()]

print("\nSelected Features:")
print(list(selected_features))

# Create selected dataset
selected_df = df[list(selected_features) + ['Result']]

print("\nDataset After Feature Selection:")
print(selected_df)

# Save selected dataset
selected_df.to_csv('chi_square_selected_features.csv', index=False)

print("\nSelected features saved successfully!")