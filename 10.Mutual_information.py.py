import pandas as pd
import matplotlib.pyplot as plt
from sklearn.feature_selection import mutual_info_classif

# Create dataset
data = {
    'Study_Hours': [2, 3, 4, 5, 6, 7, 8, 1, 2, 4,
                    5, 6, 7, 8, 9, 3, 4, 6, 7, 9],
    'Attendance': [50, 55, 60, 65, 70, 75, 80, 45, 50, 60,
                   65, 70, 75, 85, 90, 55, 60, 70, 80, 95],
    'Assignment_Marks': [40, 45, 50, 60, 65, 75, 80, 35, 42, 48,
                         62, 68, 78, 85, 90, 45, 52, 70, 82, 95],
    'Result': [0, 0, 0, 1, 1, 1, 1, 0, 0, 0,
               1, 1, 1, 1, 1, 0, 0, 1, 1, 1]
}

df = pd.DataFrame(data)

# Separate features and target
X = df.drop('Result', axis=1)
y = df['Result']

# Calculate Mutual Information
mi_scores = mutual_info_classif(X, y, random_state=42)

# Display scores
mi_df = pd.DataFrame({
    'Feature': X.columns,
    'MI_Score': mi_scores
}).sort_values(by='MI_Score', ascending=False)

print("Mutual Information Scores:")
print(mi_df)

# Plot feature importance
plt.bar(mi_df['Feature'], mi_df['MI_Score'])
plt.xlabel('Features')
plt.ylabel('Mutual Information Score')
plt.title('Feature-Target Relationships')
plt.xticks(rotation=20)
plt.tight_layout()
plt.show()