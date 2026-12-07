import csv
import pandas as pd

# Using CSV module
data = [
    ['ID', 'Name', 'Department', 'CGPA'],
    [101, 'Rahim', 'CSE', 3.75],
    [102, 'Karim', 'EEE', 3.60],
    [103, 'Nusrat', 'CSE', 3.90]
]

with open('students.csv', 'w', newline='') as file:
    writer = csv.writer(file)
    writer.writerows(data)

print("CSV file created successfully using CSV module!")

# Using Pandas module
data = {
    'ID': [101, 102, 103],
    'Name': ['Rahim', 'Karim', 'Nusrat'],
    'Department': ['CSE', 'EEE', 'CSE'],
    'CGPA': [3.75, 3.60, 3.90]
}

df = pd.DataFrame(data)
df.to_csv('students_pandas.csv', index=False)

print("CSV file created successfully using Pandas!")