# Program to demonstrate basic Python libraries
# AIML Practical 5

from pathlib import Path
import math

import numpy as np
import pandas as pd
import scipy
from scipy import stats
import matplotlib
matplotlib.use('Agg')   # save the plot instead of opening a window
import matplotlib.pyplot as plt
import seaborn as sns

print("math: sqrt(144) =", math.sqrt(144), "| factorial(5) =", math.factorial(5))

arr = np.array([1, 2, 3, 4, 5])
print("numpy array:", arr, "| mean:", arr.mean(), "| std:", round(arr.std(), 2))

print("scipy version:", scipy.__version__)
print("normal distribution mean:", stats.norm.mean())

data = {
    'student': ['Asha', 'Ravi', 'Meera', 'Neel', 'Ira', 'Kabir'],
    'subject': ['Math', 'Math', 'Sci', 'Sci', 'Math', 'Sci'],
    'marks': [82, 74, 91, 68, 88, 79]
}
df = pd.DataFrame(data)
print("\nDataFrame:")
print(df.to_string(index=False))
print("\nAverage marks by subject:")
print(df.groupby('subject')['marks'].mean())

output = Path(__file__).resolve().parent / 'output'
output.mkdir(exist_ok=True)

fig, ax = plt.subplots(figsize=(6, 4))
sns.barplot(data=df, x='student', y='marks', ax=ax, color='steelblue')
ax.set_title('Marks by student')
ax.tick_params(axis='x', rotation=45)
fig.tight_layout()
fig.savefig(output / 'marks.png', dpi=120)
plt.close(fig)
print("\nPlot saved in the output folder.")
