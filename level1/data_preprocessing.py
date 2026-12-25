"""Level 1, Task 1: turn the raw churn table into numbers a model can learn from."""
from pathlib import Path

import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.model_selection import train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

DATA = Path(__file__).parents[1] / "datasets"

df = pd.read_csv(DATA / "Churn_Prediction_Data" / "churn-bigml-80.csv")
print("Raw data:", df.shape)
print("Missing values:", df.isna().sum().sum())

X = df.drop(columns="Churn")
y = df["Churn"]

# Area code is a label, not an amount, so it is treated as a category
categories = ["State", "Area code", "International plan", "Voice mail plan"]
numbers = [column for column in X if column not in categories]

# This file has no gaps, but the steps that fill them are here for data that does
prepare = ColumnTransformer([
    ("numbers", make_pipeline(SimpleImputer(strategy="mean"), StandardScaler()), numbers),
    ("categories", make_pipeline(
        SimpleImputer(strategy="most_frequent"),
        OneHotEncoder(handle_unknown="ignore", drop="if_binary", sparse_output=False),
    ), categories),
])

# Split first. The averages and scales then come from the training rows only,
# so nothing about the test rows leaks into the model.
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)
X_train = prepare.fit_transform(X_train)
X_test = prepare.transform(X_test)

print("Training features:", X_train.shape)
print("Testing features: ", X_test.shape)

ready = pd.DataFrame(X_train, columns=prepare.get_feature_names_out())
print("\nFirst prepared rows:\n", ready.iloc[:5, :4].round(2).to_string())
