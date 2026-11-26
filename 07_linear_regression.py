"""
AIML Lab - Experiment 7: Linear Regression on Auto MPG

Aim
    Use the automobile dataset from the UCI repository to predict fuel
    efficiency (miles per gallon), then see which features influence it.

Theory
    Linear regression fits a straight-line model

        y = b0 + b1*x1 + b2*x2 + ...

    by minimising the sum of squared errors (ordinary least squares). A
    negative coefficient means that a feature pushes MPG down when it goes up;
    a positive one means the opposite. We hold out 20% of the cars for testing
    so the reported error is measured on data the model has not seen.

    Datasets used in class sometimes have '?' for missing horsepower; those
    rows are dropped here rather than guessed.

Metrics
    MAE  - average absolute error in MPG
    RMSE - root mean squared error, penalises large mistakes more
    R^2  - share of the variation in MPG explained by the model

Run
    python 07_linear_regression.py
"""

from pathlib import Path

import pandas as pd
from sklearn.linear_model import LinearRegression
from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

DATA = Path(__file__).resolve().parent / "data" / "auto-mpg.csv"


def main():
    df = pd.read_csv(DATA, na_values="?").dropna().drop(columns=["name"])

    # 'origin' is a label (usa / europe / japan), so expand it to dummies.
    X = pd.get_dummies(df.drop(columns=["mpg"]), columns=["origin"], drop_first=True)
    y = df["mpg"]

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42
    )

    model = LinearRegression().fit(X_train, y_train)
    predicted = model.predict(X_test)

    print("Rows used:", len(df), "| training:", len(X_train), "| testing:", len(X_test))
    print("\nModel performance on the test set")
    print("  MAE  :", round(mean_absolute_error(y_test, predicted), 3))
    print("  RMSE :", round(mean_squared_error(y_test, predicted) ** 0.5, 3))
    print("  R^2  :", round(r2_score(y_test, predicted), 3))

    print("\nFeature influence (coefficients)")
    coefs = pd.Series(model.coef_, index=X.columns).sort_values(key=abs, ascending=False)
    for name, value in coefs.items():
        print(f"  {name:<20} {value:+.3f}")
    print(f"  {'intercept':<20} {model.intercept_:+.3f}")

    print("\nActual vs predicted (first 8 test cars)")
    sample = pd.DataFrame({"actual": y_test.values[:8],
                           "predicted": predicted[:8].round(1)})
    print(sample.to_string(index=False))


if __name__ == "__main__":
    main()
