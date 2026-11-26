"""
AIML Lab - Experiment 4: Arithmetic and Statistical Calculations

Aim
    Set up a Python environment and write a program for basic arithmetic and
    descriptive statistics: mean, median, mode, variance and standard deviation.

Theory
    Mean      = sum of values / number of values
    Median    = middle value after sorting (average of the two middle ones
                when there is an even number of values)
    Mode      = the value that occurs most often
    Variance  = average of (value - mean)^2
    Std. dev. = square root of variance; it says how spread out the data is

    Python's statistics module does all of this for us. The formulas are also
    written out below so the calculation is visible.

Complexity
    Sorting for the median costs O(n log n); everything else is O(n).

Run
    python 04_statistics.py
"""

import statistics

MARKS = [82, 75, 88, 91, 66, 75, 84, 79, 95, 72]


def basic_arithmetic(a, b):
    print(f"a = {a}, b = {b}")
    print("  addition       :", a + b)
    print("  subtraction    :", a - b)
    print("  multiplication :", a * b)
    print("  division       :", round(a / b, 3))
    print("  floor division :", a // b)
    print("  remainder      :", a % b)
    print("  power          :", a ** b)


def describe(data):
    n = len(data)
    mean = sum(data) / n
    variance = sum((x - mean) ** 2 for x in data) / n  # population variance

    print("Data :", data)
    print("  count             :", n)
    print("  mean  (manual)    :", round(mean, 3))
    print("  mean  (module)    :", round(statistics.mean(data), 3))
    print("  median            :", statistics.median(data))
    print("  mode              :", statistics.mode(data))
    print("  variance (manual) :", round(variance, 3))
    print("  std dev (manual)  :", round(variance ** 0.5, 3))
    print("  std dev (module)  :", round(statistics.pstdev(data), 3))
    print("  min / max / range :", min(data), max(data), max(data) - min(data))


if __name__ == "__main__":
    print("Basic arithmetic")
    print("-" * 40)
    basic_arithmetic(17, 5)

    print("\nDescriptive statistics - class marks")
    print("-" * 40)
    describe(MARKS)
