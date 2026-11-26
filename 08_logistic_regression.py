# Program to implement Logistic Regression on Breast Cancer dataset
# AIML Practical 8

from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

from sklearn.datasets import load_breast_cancer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (accuracy_score, classification_report,
                             confusion_matrix, roc_auc_score, roc_curve)
from sklearn.model_selection import train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

data = load_breast_cancer()
X_train, X_test, y_train, y_test = train_test_split(
    data.data, data.target, test_size=0.2, random_state=42, stratify=data.target
)

# scale first, then train the classifier
model = make_pipeline(
    StandardScaler(),
    LogisticRegression(max_iter=5000, random_state=42)
)
model.fit(X_train, y_train)

predicted = model.predict(X_test)
probability = model.predict_proba(X_test)[:, 1]

print("Dataset:", data.data.shape)
print("Accuracy:", round(accuracy_score(y_test, predicted), 4))
print("ROC AUC:", round(roc_auc_score(y_test, probability), 4))
print("\nConfusion matrix:")
print(confusion_matrix(y_test, predicted))
print("\nClassification report:")
print(classification_report(y_test, predicted, target_names=data.target_names))

fpr, tpr, _ = roc_curve(y_test, probability)
output = Path(__file__).resolve().parent / 'output'
output.mkdir(exist_ok=True)
plt.figure(figsize=(5, 4))
plt.plot(fpr, tpr, label='Logistic Regression')
plt.plot([0, 1], [0, 1], '--', color='grey', label='Random')
plt.xlabel('False positive rate')
plt.ylabel('True positive rate')
plt.title('ROC Curve')
plt.legend()
plt.tight_layout()
plt.savefig(output / 'roc_curve.png', dpi=120)
plt.close()
print("ROC curve saved in the output folder.")
