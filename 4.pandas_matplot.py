import pandas as pd
import matplotlib.pyplot as plt

# Read CSV file
df = pd.read_csv('students.csv')

# Display Dataset
print("Student Dataset:")
print(df)

# Pandas Operations
print("\n===== Pandas Library =====")

print("\nFirst 5 Rows:")
print(df.head())

print("\nDataset Information:")
print(df.info())

print("\nStatistical Summary:")
print(df.describe())

print("\nAverage CGPA:", df['CGPA'].mean())
print("Maximum CGPA:", df['CGPA'].max())
print("Minimum CGPA:", df['CGPA'].min())

# Matplotlib Operations
print("\n===== Matplotlib Library =====")

# Bar Chart
plt.figure(figsize=(8, 5))
plt.bar(df['Name'], df['CGPA'])
plt.xlabel('Student Name')
plt.ylabel('CGPA')
plt.title('Student CGPA Comparison')
plt.xticks(rotation=45)
plt.tight_layout()
plt.show()

# Histogram
plt.figure(figsize=(8, 5))
plt.hist(df['CGPA'], bins=5, edgecolor='black')
plt.xlabel('CGPA')
plt.ylabel('Frequency')
plt.title('Distribution of Student CGPA')
plt.tight_layout()
plt.show()

# Scatter Plot
plt.figure(figsize=(8, 5))
plt.scatter(df['ID'], df['CGPA'])
plt.xlabel('Student ID')
plt.ylabel('CGPA')
plt.title('Student Performance Analysis')
plt.tight_layout()
plt.show()