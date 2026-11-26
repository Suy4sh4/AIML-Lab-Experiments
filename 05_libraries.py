"""
AIML Lab - Experiment 5: Basic Python Libraries

Aim
    Demonstrate the standard math module, NumPy and SciPy for numerical work,
    and Pandas, Matplotlib and Seaborn for data handling and visualization.

Theory
    math    - basic functions such as sqrt, factorial and gcd
    NumPy   - fast array operations and vectorised statistics
    SciPy   - scientific routines (statistics, optimisation, signal, ...)
    Pandas  - tabular data with DataFrame, groupby and describe
    Matplotlib / Seaborn - static plots; here they are saved to output/

    The plots use the Agg backend so the script also works without a screen.

Run
    python 05_libraries.py
"""

from pathlib import Path
import math

import numpy as np
import pandas as pd
import scipy
from scipy import stats
import matplotlib

matplotlib.use("Agg")  # save plots instead of opening a window
import matplotlib.pyplot as plt
import seaborn as sns

OUTPUT = Path(__file__).resolve().parent / "output"


def math_demo():
    print("math")
    print("  sqrt(144)        :", math.sqrt(144))
    print("  factorial(6)     :", math.factorial(6))
    print("  gcd(48, 18)      :", math.gcd(48, 18))
    print("  pi               :", round(math.pi, 5))


def numpy_demo():
    a = np.array([1, 2, 3, 4, 5])
    b = np.array([10, 20, 30, 40, 50])
    print("numpy")
    print("  a + b            :", (a + b).tolist())
    print("  a * b            :", (a * b).tolist())
    print("  mean / std of a  :", round(a.mean(), 2), round(a.std(), 2))
    print("  3x3 identity     :\n", np.eye(3))


def scipy_demo():
    marks = np.array([58, 64, 72, 81, 66, 90, 74, 69])
    print("scipy", scipy.__version__)
    print("  mean / median    :", stats.trim_mean(marks, 0), np.median(marks))
    print("  normal pdf at 0  :", round(stats.norm.pdf(0), 4))


def pandas_and_plots():
    data = {
        "student": ["Asha", "Ravi", "Meera", "Neel", "Ira", "Kabir"],
        "subject": ["Math", "Math", "Sci", "Sci", "Math", "Sci"],
        "marks": [82, 74, 91, 68, 88, 79],
    }
    df = pd.DataFrame(data)
    print("pandas")
    print(df.to_string(index=False))
    print("  marks by subject :\n", df.groupby("subject")["marks"].mean())
    print("  describe:\n", df["marks"].describe())

    OUTPUT.mkdir(exist_ok=True)

    fig, axes = plt.subplots(1, 2, figsize=(11, 4))
    sns.barplot(data=df, x="student", y="marks", ax=axes[0], color="#4c72b0")
    axes[0].set_title("Marks by student")
    axes[0].tick_params(axis="x", rotation=45)

    sns.histplot(df["marks"], bins=4, ax=axes[1], color="#55a868")
    axes[1].set_title("Distribution of marks")

    fig.tight_layout()
    fig.savefig(OUTPUT / "libraries_demo.png", dpi=120)
    plt.close(fig)
    print("  plot saved       :", OUTPUT / "libraries_demo.png")


if __name__ == "__main__":
    math_demo()
    print()
    numpy_demo()
    print()
    scipy_demo()
    print()
    pandas_and_plots()
