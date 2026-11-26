"""
AIML Lab - Experiment 9: Bayesian Classifier on the Iris Dataset

Aim
    Implement and evaluate a Gaussian Naive Bayes classifier on the Iris
    dataset using accuracy, a confusion matrix, precision and recall.

Theory
    Bayes' theorem gives P(class | data) in terms of P(data | class). Naive
    Bayes assumes the features are independent given the class - an assumption
    that is rarely exactly true but still works well in practice. Gaussian
    Naive Bayes fits a mean and a variance for every feature of every class.

    The three classes are setosa, versicolor and virginica. The dataset is
    bundled with sklearn, so it runs offline.

Run
    python 09_bayes.py
"""

from sklearn.datasets import load_iris
from sklearn.metrics import (accuracy_score, classification_report,
                             confusion_matrix, precision_score, recall_score)
from sklearn.model_selection import train_test_split
from sklearn.naive_bayes import GaussianNB


def main():
    iris = load_iris()
    X_train, X_test, y_train, y_test = train_test_split(
        iris.data, iris.target, test_size=0.3, random_state=42, stratify=iris.target
    )

    model = GaussianNB().fit(X_train, y_train)
    predicted = model.predict(X_test)

    print("Dataset:", iris.data.shape[0], "samples,", iris.data.shape[1], "features")
    print("Classes:", list(iris.target_names))
    print("\nAccuracy :", round(accuracy_score(y_test, predicted), 4))
    print("Precision (macro):", round(precision_score(y_test, predicted, average="macro"), 4))
    print("Recall    (macro):", round(recall_score(y_test, predicted, average="macro"), 4))

    print("\nConfusion matrix (rows = actual, columns = predicted)")
    print(confusion_matrix(y_test, predicted))
    print("\nClassification report")
    print(classification_report(y_test, predicted, target_names=iris.target_names))

    print("Class probabilities for the first 5 test flowers:")
    for actual, guess, probs in zip(y_test[:5], predicted[:5],
                                    model.predict_proba(X_test)[:5]):
        print(f"  actual={iris.target_names[actual]:<12} "
              f"predicted={iris.target_names[guess]:<12} "
              + " ".join(f"{p:.2f}" for p in probs))


if __name__ == "__main__":
    main()
