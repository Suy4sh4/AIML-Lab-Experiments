# Program to demonstrate basic Python libraries
# AIML Practical 5

import math
import numpy as np
import pandas as pd
import scipy
from scipy import stats
import matplotlib.pyplot as plt
import seaborn as sns

print("math - sqrt(144):", math.sqrt(144), "factorial(5):", math.factorial(5))

arr = np.array([1, 2, 3, 4, 5])
print("numpy - array:", arr, "mean:", arr.mean(), "std:", round(arr.std(), 2))

print("scipy version:", scipy.__version__)
print("scipy - normal mean:", stats.norm.mean())

df = pd.DataFrame({
    "student": ["Asha", "Ravi", "Meera", "Neel", "Ira", "Kabir"],
    "subject": ["Math", "Math", "Sci", "Sci", "Math", "Sci"],
    "marks": [82, 74, 91, 68, 88, 79]
})
print("\nPandas DataFrame:")
print(df.to_string(index=False))
print("\nAverage marks by subject:")
print(df.groupby("subject")["marks"].mean())

sns.barplot(data=df, x="student", y="marks")
plt.title("Marks by student")
plt.xticks(rotation=45)
plt.show()
