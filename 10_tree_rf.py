"""
AIML Lab - Experiment 10: Decision Tree and Random Forest on Heart Disease

Aim
    Use the UCI Heart Disease dataset to build a Decision Tree and a Random
    Forest, compare their performance, study the bias-variance tradeoff and
    read the feature importances.

Theory
    A Decision Tree splits the feature space with simple if-else rules. A deep
    tree memorises the training data (low bias, high variance); a shallow tree
    is more rigid (high bias, low variance). A Random Forest averages many
    trees grown on random subsets of rows and features, which reduces variance
    without raising bias much.

    A large gap between training and test accuracy is the sign of overfitting.

Run
    python 10_tree_rf.py
"""

from pathlib import Path

import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
from sklearn.model_selection import train_test_split
from sklearn.tree import DecisionTreeClassifier, export_text

DATA = Path(__file__).resolve().parent / "data" / "heart.csv"


def main():
    df = pd.read_csv(DATA)
    X = df.drop(columns=["target"])
    y = df["target"]
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )

    models = {
        "Decision Tree (depth 4)": DecisionTreeClassifier(max_depth=4, random_state=42),
        "Random Forest (200 trees)": RandomForestClassifier(
            n_estimators=200, random_state=42, n_jobs=-1
        ),
    }

    for name, model in models.items():
        model.fit(X_train, y_train)
        train_acc = accuracy_score(y_train, model.predict(X_train))
        test_acc = accuracy_score(y_test, model.predict(X_test))

        print(name)
        print("  training accuracy :", round(train_acc, 4))
        print("  testing  accuracy :", round(test_acc, 4))
        print("  gap (overfit clue):", round(train_acc - test_acc, 4))
        print("  confusion matrix  :\n", confusion_matrix(y_test, model.predict(X_test)))
        print()

    forest = models["Random Forest (200 trees)"]
    print("Feature importance from the Random Forest")
    for name, value in sorted(zip(X.columns, forest.feature_importances_),
                              key=lambda pair: pair[1], reverse=True):
        print(f"  {name:<8} {value:.3f}")

    tree = models["Decision Tree (depth 4)"]
    print("\nFirst few rules of the decision tree")
    rules = export_text(tree, feature_names=list(X.columns), max_depth=3)
    print("\n".join(rules.splitlines()[:14]))
    print("\nClassification report (Decision Tree)")
    print(classification_report(y_test, tree.predict(X_test)))


if __name__ == "__main__":
    main()
