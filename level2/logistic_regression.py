"""Level 2, Task 1: predict which customers leave, with logistic regression."""
from pathlib import Path

import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

DATA = Path(__file__).parents[1] / "datasets" / "Churn_Prediction_Data"


def load(name):
    df = pd.read_csv(DATA / name)
    y = df["Churn"]
    # Each charge is the minutes times a fixed rate, so it repeats the same fact
    charges = [column for column in df if column.endswith("charge")]
    X = df.drop(columns=["Churn", "State", "Area code", *charges])
    for plan in ["International plan", "Voice mail plan"]:
        X[plan] = (X[plan] == "Yes").astype(int)
    return X, y


# The dataset comes already split: learn from one file, test on the other
X_train, y_train = load("churn-bigml-80.csv")
X_test, y_test = load("churn-bigml-20.csv")

print(f"Customers who left: {y_test.mean():.0%} of the test file")
print(f"Accuracy of always answering 'stays': {1 - y_test.mean():.2f}")

# "balanced" makes the few customers who left count as much as the many who stayed
for name, weight in [("Plain", None), ("Balanced", "balanced")]:
    model = make_pipeline(StandardScaler(), LogisticRegression(max_iter=1000, class_weight=weight))
    model.fit(X_train, y_train)
    predicted = model.predict(X_test)
    print(f"\n{name} model, accuracy {accuracy_score(y_test, predicted):.2f}")
    print(confusion_matrix(y_test, predicted))
    print(classification_report(y_test, predicted, target_names=["Stayed", "Left"]))

print("Strongest effects in the balanced model:")
effects = pd.Series(model[-1].coef_[0], X_train.columns)
print(effects.sort_values(key=abs, ascending=False).head(5).round(2).to_string())
