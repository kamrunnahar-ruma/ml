import statistics
import math
import numpy as np
from scipy import stats

# --------------------------------
# Part 1: Statistics Library
# --------------------------------
# 3. NumPy Library
#arr = np.array(data)
data = [10, 20, 20, 30, 40, 50, 60]

print("STATISTICS LIBRARY")
print("Mean:", statistics.mean(data))
print("Median:", statistics.median(data))
print("Mode:", statistics.mode(data))
print("Variance:", statistics.variance(data))
print("Standard Deviation:", statistics.stdev(data))


# --------------------------------
# Part 2: Math Library
# --------------------------------

print("\nMATH LIBRARY")
print("Square Root of 25:", math.sqrt(25))
print("Power of 2^3:", math.pow(2, 3))
print("Factorial of 5:", math.factorial(5))
print("Value of Pi:", math.pi)
print("Ceiling of 4.3:", math.ceil(4.3))
print("Floor of 4.8:", math.floor(4.8))


# --------------------------------
# Part 3: NumPy Library
# --------------------------------

print("\nNUMPY LIBRARY")

arr = np.array([10, 20, 30, 40, 50])

print("Array:", arr)
print("Mean:", np.mean(arr))
print("Median:", np.median(arr))
print("Sum:", np.sum(arr))
print("Maximum:", np.max(arr))
print("Minimum:", np.min(arr))
print("Standard Deviation:", np.std(arr))


# --------------------------------
# Part 4: SciPy Library
# --------------------------------

print("\nSCIPY LIBRARY")

scipy_data = np.array([10, 20, 20, 30, 40, 50, 60])

print("Mean:", stats.tmean(scipy_data))
print("Mode:", stats.mode(scipy_data, keepdims=False))
print("Variance:", stats.tvar(scipy_data))
print("Standard Deviation:", stats.tstd(scipy_data))
print("Z-score:", stats.zscore(scipy_data))

print("\nAll libraries executed successfully!")