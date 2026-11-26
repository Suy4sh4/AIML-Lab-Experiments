# Program to implement Naive Bayes Classifier on Iris dataset
# AIML Practical 9

from sklearn.datasets import load_iris
from sklearn.metrics import (accuracy_score, classification_report,
                             confusion_matrix, precision_score, recall_score)
from sklearn.model_selection import train_test_split
from sklearn.naive_bayes import GaussianNB

iris = load_iris()
X_train, X_test, y_train, y_test = train_test_split(
    iris.data, iris.target, test_size=0.3, random_state=42, stratify=iris.target
)

model = GaussianNB()
model.fit(X_train, y_train)
predicted = model.predict(X_test)

print("Dataset:", iris.data.shape)
print("Accuracy:", round(accuracy_score(y_test, predicted), 4))
print("Precision:", round(precision_score(y_test, predicted, average='macro'), 4))
print("Recall:", round(recall_score(y_test, predicted, average='macro'), 4))
print("\nConfusion matrix:")
print(confusion_matrix(y_test, predicted))
print("\nClassification report:")
print(classification_report(y_test, predicted, target_names=iris.target_names))

print("Probabilities for first 5 flowers:")
for actual, guess, probs in zip(y_test[:5], predicted[:5],
                                model.predict_proba(X_test)[:5]):
    print(" ", iris.target_names[actual], "->", iris.target_names[guess],
          [round(p, 2) for p in probs])
