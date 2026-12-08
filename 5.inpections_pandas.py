import pandas as pd

# --------------------------------
# Part 1: Create a Dataset
# --------------------------------

data = {
    "Name": ["Rahim", "Karim", "Nila", "Mim", "Sakib"],
    "Age": [22, 23, 21, 22, 24],
    "Department": ["CSE", "EEE", "CSE", "BBA", "CSE"],
    "Study_Hours": [3, 5, 6, 2, 7],
    "Marks": [60, 75, 85, 50, 90]
}

df = pd.DataFrame(data)

# --------------------------------
# Part 2: Display Dataset
# --------------------------------

print("Complete Dataset:")
print(df)

# --------------------------------
# Part 3: Inspect Dataset
# --------------------------------

print("\nFirst Five Rows:")
print(df.head())

print("\nLast Five Rows:")
print(df.tail())

print("\nDataset Shape:")
print(df.shape)

print("\nColumn Names:")
print(df.columns)

print("\nDataset Information:")
df.info()

print("\nStatistical Summary:")
print(df.describe())

print("\nData Types:")
print(df.dtypes)

# --------------------------------
# Part 4: Check Missing Values
# --------------------------------

print("\nMissing Values:")
print(df.isnull().sum())

# --------------------------------
# Part 5: Check Duplicate Values
# --------------------------------

print("\nDuplicate Rows:")
print(df.duplicated().sum())

# --------------------------------
# Part 6: Unique Values
# --------------------------------

print("\nUnique Departments:")
print(df["Department"].unique())

print("\nDepartment Value Counts:")
print(df["Department"].value_counts())

print("\nDataset Inspection Completed!")
