# Program to perform arithmetic and statistical calculations
# AIML Practical 4

import statistics

marks = [82, 75, 88, 91, 66, 75, 84, 79, 95, 72]

a, b = 17, 5
print("a =", a, "b =", b)
print("addition:", a + b)
print("subtraction:", a - b)
print("multiplication:", a * b)
print("division:", a / b)
print("remainder:", a % b)
print("power:", a ** b)

print("\nMarks:", marks)
print("Count:", len(marks))
print("Mean:", statistics.mean(marks))
print("Median:", statistics.median(marks))
print("Mode:", statistics.mode(marks))
print("Variance:", round(statistics.pvariance(marks), 2))
print("Standard deviation:", round(statistics.pstdev(marks), 2))
print("Minimum:", min(marks))
print("Maximum:", max(marks))
