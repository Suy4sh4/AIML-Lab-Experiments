# Program to implement Decision Tree and Random Forest on Heart dataset
# AIML Practical 10

from pathlib import Path

import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, confusion_matrix
from sklearn.model_selection import train_test_split
from sklearn.tree import DecisionTreeClassifier, export_text

path = Path(__file__).resolve().parent / 'data' / 'heart.csv'
df = pd.read_csv(path)

X = df.drop(columns=['target'])
y = df['target']
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)

tree = DecisionTreeClassifier(max_depth=4, random_state=42)
forest = RandomForestClassifier(n_estimators=200, random_state=42)

for name, model in [('Decision Tree', tree), ('Random Forest', forest)]:
    model.fit(X_train, y_train)
    train_score = accuracy_score(y_train, model.predict(X_train))
    test_score = accuracy_score(y_test, model.predict(X_test))

    print(name)
    print("  training accuracy:", round(train_score, 4))
    print("  testing accuracy :", round(test_score, 4))
    print("  difference       :", round(train_score - test_score, 4))
    print("  confusion matrix :\n", confusion_matrix(y_test, model.predict(X_test)))
    print()

print("Feature importance (Random Forest):")
for col, value in sorted(zip(X.columns, forest.feature_importances_),
                         key=lambda item: item[1], reverse=True):
    print(" ", col, "=", round(value, 3))

print("\nDecision tree rules (first 10 lines):")
rules = export_text(tree, feature_names=list(X.columns))
print('\n'.join(rules.splitlines()[:10]))
