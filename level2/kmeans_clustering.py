"""Level 2, Task 2: group customers with K-means."""
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA
from sklearn.metrics import silhouette_score
from sklearn.preprocessing import StandardScaler

HERE = Path(__file__).parent

df = pd.read_csv(HERE.parent / "datasets" / "Churn_Prediction_Data" / "churn-bigml-80.csv")

# Whether a customer left is kept out, because the groups should not know it.
# Charges are left out because each one is just the minutes times a fixed rate.
charges = [column for column in df if column.endswith("charge")]
X = df.drop(columns=["Churn", "State", "Area code", *charges])
for plan in ["International plan", "Voice mail plan"]:
    X[plan] = (X[plan] == "Yes").astype(int)
scaled = StandardScaler().fit_transform(X)

# Inertia always falls as K grows. The silhouette score, from -1 to 1, shows
# how separate the groups are, so K is chosen by the highest one.
results = []
for k in range(2, 11):
    model = KMeans(n_clusters=k, random_state=42, n_init=10).fit(scaled)
    results.append({"K": k, "Inertia": model.inertia_, "Silhouette": silhouette_score(scaled, model.labels_)})
results = pd.DataFrame(results).set_index("K")
print(results.round(3))
best = int(results["Silhouette"].idxmax())
print("\nBest K:", best)

figure, (left, right) = plt.subplots(1, 2, figsize=(10, 4))
results["Inertia"].plot(ax=left, marker="o", title="Elbow method", ylabel="Inertia")
results["Silhouette"].plot(ax=right, marker="o", title="Silhouette score", ylabel="Score")
figure.tight_layout()
figure.savefig(HERE / "outputs" / "choosing_k.png", dpi=120)

groups = KMeans(n_clusters=best, random_state=42, n_init=10).fit_predict(scaled)
summary = X.groupby(groups)[["International plan", "Voice mail plan", "Total day minutes", "Customer service calls"]].mean()
summary.insert(0, "Customers", pd.Series(groups).value_counts())
summary["Left"] = df["Churn"].groupby(groups).mean()
print("\nAverage customer in each group:\n", summary.round(2).to_string())

# Squeeze all the columns into two, so the groups can be drawn on paper
points = PCA(n_components=2).fit_transform(scaled)
plt.figure(figsize=(6, 5))
for group in range(best):
    plt.scatter(*points[groups == group].T, s=10, alpha=0.6, label=f"Group {group}")
plt.title("Customer groups")
plt.xlabel("First main component")
plt.ylabel("Second main component")
plt.legend()
plt.tight_layout()
plt.savefig(HERE / "outputs" / "customer_groups.png", dpi=120)
