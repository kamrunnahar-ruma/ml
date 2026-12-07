import pandas as pd
from sklearn.preprocessing import MinMaxScaler

# Create dataset
data = {
    'Age': [18, 20, 22, 25, 30],
    'Salary': [15000, 20000, 25000, 40000, 60000],
    'Marks': [60, 70, 75, 85, 95]
}

df = pd.DataFrame(data)

print("Original Data:")
print(df)

# Apply Min-Max Normalization
scaler = MinMaxScaler()
scaled_data = scaler.fit_transform(df)

# Create normalized DataFrame
normalized_df = pd.DataFrame(
    scaled_data, columns=df.columns
)

print("\nNormalized Data:")
print(normalized_df)