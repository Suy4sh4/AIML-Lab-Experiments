"""
AIML Lab - Experiment 8: Logistic Regression on Breast Cancer

Aim
    Build a binary classifier with logistic regression and evaluate it with
    accuracy, a confusion matrix, a classification report and an ROC curve.

Theory
    Logistic regression predicts the probability that a sample belongs to the
    positive class by passing a weighted sum through the sigmoid function:

        p = 1 / (1 + e^-(b0 + b1*x1 + ...))

    A threshold of 0.5 turns the probability into 0 (benign) or 1 (malignant).
    The sklearn Breast Cancer dataset is bundled with the library, so no
    download is needed. Features are standardised because they are measured on
    very different scales.

Run
    python 08_logistic_regression.py
"""

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from sklearn.datasets import load_breast_cancer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (accuracy_score, classification_report,
                             confusion_matrix, roc_auc_score, roc_curve)
from sklearn.model_selection import train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

OUTPUT = Path(__file__).resolve().parent / "output"


def main():
    data = load_breast_cancer()
    X_train, X_test, y_train, y_test = train_test_split(
        data.data, data.target, test_size=0.2, random_state=42, stratify=data.target
    )

    # Scaling and the classifier are one pipeline, so the test set is only
    # transformed using statistics learned from the training set.
    model = make_pipeline(
        StandardScaler(),
        LogisticRegression(max_iter=5000, random_state=42),
    ).fit(X_train, y_train)

    predicted = model.predict(X_test)
    probability = model.predict_proba(X_test)[:, 1]

    print("Dataset:", data.data.shape[0], "samples,", data.data.shape[1], "features")
    print("Classes:", list(data.target_names))
    print("\nAccuracy :", round(accuracy_score(y_test, predicted), 4))
    print("ROC AUC  :", round(roc_auc_score(y_test, probability), 4))
    print("\nConfusion matrix (rows = actual, columns = predicted)")
    print(confusion_matrix(y_test, predicted))
    print("\nClassification report")
    print(classification_report(y_test, predicted, target_names=data.target_names))

    fpr, tpr, _ = roc_curve(y_test, probability)
    OUTPUT.mkdir(exist_ok=True)
    fig, ax = plt.subplots(figsize=(5, 4))
    ax.plot(fpr, tpr, label="Logistic regression")
    ax.plot([0, 1], [0, 1], "--", color="grey", label="Random guess")
    ax.set_xlabel("False positive rate")
    ax.set_ylabel("True positive rate")
    ax.set_title("ROC curve - Breast Cancer")
    ax.legend()
    fig.tight_layout()
    fig.savefig(OUTPUT / "roc_logistic.png", dpi=120)
    plt.close(fig)
    print("ROC curve saved to:", OUTPUT / "roc_logistic.png")


if __name__ == "__main__":
    main()
