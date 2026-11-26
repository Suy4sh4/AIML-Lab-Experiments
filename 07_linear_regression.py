# Program to implement Linear Regression on Auto MPG dataset
# AIML Practical 7

import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_squared_error, r2_score

# Auto MPG dataset from an open repository
url = "https://raw.githubusercontent.com/mwaskom/seaborn-data/master/mpg.csv"
df = pd.read_csv(url).dropna()

target = "mpg"
X = df.drop(columns=[target, "name"])
X = pd.get_dummies(X, drop_first=True)
y = df[target]

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

model = LinearRegression().fit(X_train, y_train)
pred = model.predict(X_test)

print("R2:", round(r2_score(y_test, pred), 3))
print("MSE:", round(mean_squared_error(y_test, pred), 3))
print("\nFeature coefficients:")
print(pd.Series(model.coef_, index=X.columns).sort_values().round(3))
