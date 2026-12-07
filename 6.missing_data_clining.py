import pandas as pd
import numpy as np
data = {
    "Name": ["Rahim", "Karim", "Nila", "Mim", "Sakib"],
    "Age": [22, 23, np.nan, 22, 24],
    "Study_Hours": [3, np.nan, 6, 2, 7],
    "Marks": [60, 75, np.nan, 50, 90]
}

df = pd.DataFrame(data)

print("Original Dataset:")
print(df)

print("\nMissing Values:")
print(df.isnull().sum())

print("\nTotal Missing Values:")
print(df.isnull().sum().sum())

# Fill Age with Mean
df["Age"] = df["Age"].fillna(df["Age"].mean())

# Fill Study_Hours with Median
df["Study_Hours"] = df["Study_Hours"].fillna(
    df["Study_Hours"].median()
)

# Fill Marks with Mean
df["Marks"] = df["Marks"].fillna(df["Marks"].mean())

print("\nDataset After Filling Missing Values:")
print(df)

df = df.drop_duplicates()

print("\nDataset After Removing Duplicates:")
print(df)

print("\nMissing Values After Cleaning:")
print(df.isnull().sum())

df.to_csv("cleaned_students.csv", index=False)

print("\nCleaned Dataset Saved Successfully!")