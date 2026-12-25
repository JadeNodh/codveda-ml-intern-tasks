"""Level 1, Task 2: predict house prices with linear regression."""
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import KFold, cross_val_score, train_test_split

HERE = Path(__file__).parent
COLUMNS = ["CRIM", "ZN", "INDUS", "CHAS", "NOX", "RM", "AGE", "DIS", "RAD", "TAX", "PTRATIO", "B", "LSTAT", "MEDV"]

# The file has no heading row, so without header=None the first house is lost
df = pd.read_csv(HERE.parent / "datasets" / "house_Prediction_Data_Set.csv", sep=r"\s+", header=None, names=COLUMNS)
print("Houses:", len(df))

X = df.drop(columns="MEDV")
y = df["MEDV"]  # Price in thousands of dollars
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

model = LinearRegression().fit(X_train, y_train)
predicted = model.predict(X_test)

print(f"Mean squared error: {mean_squared_error(y_test, predicted):.2f}")
print(f"Mean absolute error: {mean_absolute_error(y_test, predicted):.2f}")
print(f"R2 score: {r2_score(y_test, predicted):.2f}")

# One split of 506 houses depends on luck, so repeat it over five
scores = cross_val_score(LinearRegression(), X, y, cv=KFold(5, shuffle=True, random_state=42), scoring="r2")
print(f"R2 score over five splits: {scores.mean():.2f} (from {scores.min():.2f} to {scores.max():.2f})")

print("\nCoefficients:")
print(pd.Series(model.coef_, X.columns).round(3).to_string())

plt.figure(figsize=(6, 5))
plt.scatter(y_test, predicted, alpha=0.7)
limits = [0, 52]
plt.plot(limits, limits, color="gray", linestyle="--", label="Perfect prediction")
plt.xlabel("Actual price (thousands of dollars)")
plt.ylabel("Predicted price (thousands of dollars)")
plt.title("House prices: actual and predicted")
plt.legend()
plt.tight_layout()
plt.savefig(HERE / "outputs" / "actual_vs_predicted.png", dpi=120)
