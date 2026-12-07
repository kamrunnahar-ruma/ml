import statistics
# Read CSV file 
#df = pd.read_csv('students.csv')

# Select numerical column
#data = df['CGPA'].dropna().tolist()
# Dataset
data = [10, 20, 20, 30, 40, 50, 60]

# Measures of Central Tendency
mean_value = statistics.mean(data)
median_value = statistics.median(data)
mode_value = statistics.mode(data)

# Measures of Dispersion
variance_value = statistics.variance(data)
std_deviation = statistics.stdev(data)

# Display Results
print("Dataset:", data)

print("\nMeasures of Central Tendency:")
print("Mean:", mean_value)
print("Median:", median_value)
print("Mode:", mode_value)

print("\nMeasures of Dispersion:")
print("Variance:", variance_value)
print("Standard Deviation:", std_deviation)