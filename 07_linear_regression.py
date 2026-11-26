# Program to implement Linear Regression on Auto MPG dataset
# AIML Practical 7

from pathlib import Path

import pandas as pd
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import train_test_split

path = Path(__file__).resolve().parent / 'data' / 'auto-mpg.csv'
df = pd.read_csv(path, na_values='?').dropna().drop(columns=['name'])

# origin is text, so convert it into numeric columns
X = pd.get_dummies(df.drop(columns=['mpg']), columns=['origin'], drop_first=True)
y = df['mpg']

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

model = LinearRegression()
model.fit(X_train, y_train)
predicted = model.predict(X_test)

print("Rows:", len(df), "| train:", len(X_train), "| test:", len(X_test))
print("MAE:", round(mean_absolute_error(y_test, predicted), 3))
print("RMSE:", round(mean_squared_error(y_test, predicted) ** 0.5, 3))
print("R2 score:", round(r2_score(y_test, predicted), 3))

print("\nCoefficients:")
for name, value in zip(X.columns, model.coef_):
    print(" ", name, "=", round(value, 3))
print("  intercept =", round(model.intercept_, 3))

print("\nActual vs predicted (first 8 rows):")
for actual, guess in list(zip(y_test, predicted))[:8]:
    print(" ", actual, "->", round(guess, 1))
