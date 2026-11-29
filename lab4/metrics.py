import pandas as pd
from sklearn.metrics import calinski_harabasz_score, davies_bouldin_score, silhouette_score
from sklearn.preprocessing import StandardScaler

df = pd.read_csv("results.csv")

FEATURES = ["Work", "Price", "Salary"]
METHODS = {
    "cluster_hierarchical": "Иерархический (Ward, k=4)",
    "cluster_kmeans": "K-Means (k=2)",
    "cluster_dbscan": "DBSCAN (eps=0.78, min_samples=4)",
}

X_scaled = StandardScaler().fit_transform(df[FEATURES])

metrics_rows = []
for col, name in METHODS.items():
  labels = df[col]
  mask = labels != -1

  metrics_rows.append({
      "Алгоритм": name,
      "Кластеров": len(set(labels[mask])),
      "Выбросы": int((labels == -1).sum()),
      "Silhouette (выше лучше)": round(
          silhouette_score(X_scaled[mask], labels[mask]), 3
      ),
      "Calinski-Harabasz (выше лучше)": round(
          calinski_harabasz_score(X_scaled[mask], labels[mask]), 1
      ),
      "Davies-Bouldin (ниже лучше)": round(
          davies_bouldin_score(X_scaled[mask], labels[mask]), 3
      ),
  })

metrics_df = pd.DataFrame(metrics_rows)
output_file = "results_metrics.csv"
metrics_df.to_csv(output_file, index=False, encoding="utf-8-sig")

print(f"Сохранено в {output_file}\n")
print(metrics_df.to_string(index=False))
