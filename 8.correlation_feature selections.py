import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

# Create Dataset
data = {
    'Study_Hours': [2, 3, 4, 5, 6, 7, 8, 9],
    'Attendance': [50, 55, 60, 65, 70, 75, 80, 90],
    'Assignment_Marks': [40, 45, 50, 55, 65, 70, 75, 85],
    'Sleep_Hours': [8, 7, 6, 8, 5, 6, 7, 5],
    'Final_Marks': [45, 50, 55, 60, 68, 75, 80, 90]
}

df = pd.DataFrame(data)

# Display Dataset
print("Original Dataset:")
print(df)

# Calculate Correlation Matrix
correlation_matrix = df.corr()

print("\nCorrelation Matrix:")
print(correlation_matrix)

# Select Features Based on Correlation
target = 'Final_Marks'
correlation = correlation_matrix[target].drop(target)

selected_features = correlation[abs(correlation) >= 0.7]

print("\nSelected Features:")
print(selected_features)

# Display Selected Feature Dataset
selected_df = df[selected_features.index.tolist() + [target]]

print("\nDataset After Feature Selection:")
print(selected_df)

# Visualize Correlation Matrix
plt.figure(figsize=(8, 6))
plt.imshow(correlation_matrix, cmap='coolwarm', interpolation='nearest')
plt.colorbar()

plt.xticks(range(len(df.columns)), df.columns, rotation=45)
plt.yticks(range(len(df.columns)), df.columns)

plt.title("Correlation Matrix Heatmap")
plt.tight_layout()
plt.show()

# Save Selected Features
selected_df.to_csv('selected_features.csv', index=False)

print("\nSelected features saved successfully!")