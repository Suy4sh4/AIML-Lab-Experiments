# Program to implement Naive Bayes Classifier on Iris dataset
# AIML Practical 9

from sklearn.datasets import load_iris
from sklearn.model_selection import train_test_split
from sklearn.naive_bayes import GaussianNB
from sklearn.metrics import accuracy_score, confusion_matrix, precision_score, recall_score

data = load_iris()
X_train, X_test, y_train, y_test = train_test_split(
    data.data, data.target, test_size=0.2, random_state=42, stratify=data.target
)

model = GaussianNB().fit(X_train, y_train)
pred = model.predict(X_test)

print("Accuracy:", round(accuracy_score(y_test, pred), 4))
print("Confusion matrix:\n", confusion_matrix(y_test, pred))
print("Precision (macro):", round(precision_score(y_test, pred, average="macro"), 4))
print("Recall (macro):", round(recall_score(y_test, pred, average="macro"), 4))
