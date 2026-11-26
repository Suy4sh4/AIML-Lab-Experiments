# Program to perform basic data preprocessing
# AIML Practical 6

from pathlib import Path

import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import MinMaxScaler, OneHotEncoder

# '?' in this dataset means the value was not recorded
path = Path(__file__).resolve().parent / 'data' / 'auto-mpg.csv'
df = pd.read_csv(path, na_values='?').drop(columns=['name'])

print("Shape:", df.shape)
print("\nMissing values:")
print(df.isna().sum().to_string())

numeric = ['cylinders', 'displacement', 'horsepower',
           'weight', 'acceleration', 'model_year']
category = ['origin']

# fill missing numbers with the median, scale them between 0 and 1
num_pipe = Pipeline([
    ('fill', SimpleImputer(strategy='median')),
    ('scale', MinMaxScaler())
])

# fill missing categories with the most common one, then convert to 0/1 columns
cat_pipe = Pipeline([
    ('fill', SimpleImputer(strategy='most_frequent')),
    ('encode', OneHotEncoder(handle_unknown='ignore', sparse_output=False))
])

preprocess = ColumnTransformer([
    ('num', num_pipe, numeric),
    ('cat', cat_pipe, category)
])

clean = preprocess.fit_transform(df)
cols = numeric + list(
    preprocess.named_transformers_['cat']
    .named_steps['encode'].get_feature_names_out(category)
)
clean_df = pd.DataFrame(clean, columns=cols)

print("\nAfter preprocessing:", clean_df.shape)
print(clean_df.head().round(3).to_string(index=False))
