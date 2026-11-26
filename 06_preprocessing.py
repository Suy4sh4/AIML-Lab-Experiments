"""
AIML Lab - Experiment 6: Basic Data Preprocessing

Aim
    Take a dataset from an open repository and clean it: handle missing values,
    encode categorical columns and normalise numeric columns.

Theory
    Real data are rarely ready for a model. This script uses the UCI Auto MPG
    CSV in data/; its horsepower column contains '?' for unknown values.
      - imputation : replace a missing numeric value with the column median
      - encoding   : turn a category such as 'usa' into numeric dummy columns
      - scaling    : Min-Max maps values into [0, 1] so no feature dominates
    All three steps are wrapped in a ColumnTransformer/Pipeline so the exact
    same steps can be applied later to unseen data.

Run
    python 06_preprocessing.py
"""

from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import MinMaxScaler, OneHotEncoder

DATA = Path(__file__).resolve().parent / "data" / "auto-mpg.csv"


def main():
    # '?' in this dataset means "value not recorded".
    df = pd.read_csv(DATA, na_values="?")
    df = df.drop(columns=["name"])  # car name is an identifier, not a feature

    print("Shape before cleaning:", df.shape)
    print("\nMissing values per column:")
    print(df.isna().sum().to_string())

    numeric_cols = ["cylinders", "displacement", "horsepower",
                    "weight", "acceleration", "model_year"]
    categorical_cols = ["origin"]

    numeric = Pipeline([
        ("impute", SimpleImputer(strategy="median")),
        ("scale", MinMaxScaler()),
    ])
    categorical = Pipeline([
        ("impute", SimpleImputer(strategy="most_frequent")),
        ("encode", OneHotEncoder(handle_unknown="ignore", sparse_output=False)),
    ])

    preprocessor = ColumnTransformer([
        ("num", numeric, numeric_cols),
        ("cat", categorical, categorical_cols),
    ])

    cleaned = preprocessor.fit_transform(df)
    columns = numeric_cols + list(
        preprocessor.named_transformers_["cat"]
        .named_steps["encode"].get_feature_names_out(categorical_cols)
    )
    clean_df = pd.DataFrame(cleaned, columns=columns)

    print("\nShape after cleaning:", clean_df.shape)
    print("\nFirst 5 processed rows:")
    print(clean_df.head().round(3).to_string(index=False))
    print("\nRange check (all numeric values now lie between 0 and 1):")
    print("  minimum:", round(float(np.min(cleaned)), 3),
          " maximum:", round(float(np.max(cleaned)), 3))


if __name__ == "__main__":
    main()
