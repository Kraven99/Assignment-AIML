import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from sklearn.cluster import KMeans
from sklearn.preprocessing import StandardScaler

np.random.seed(42)
n = 200

data = {
    'CustomerID': range(1, n + 1),
    'Gender': np.random.choice(['Male', 'Female'], n),
    'Age': np.random.randint(18, 70, n),
    'Annual Income (k$)': np.random.randint(15, 140, n),
    'Spending Score (1-100)': np.random.randint(1, 100, n)
}

df = pd.DataFrame(data)

print("=== Dataset Info ===")
print(df.head())
print("\nShape:", df.shape)
print("\nStatistics:\n", df.describe())

features = df[['Annual Income (k$)', 'Spending Score (1-100)']]
scaler = StandardScaler()
scaled = scaler.fit_transform(features)

inertia = []
for k in range(1, 11):
    km = KMeans(n_clusters=k, random_state=42, n_init=10)
    km.fit(scaled)
    inertia.append(km.inertia_)

plt.figure(figsize=(8, 4))
plt.plot(range(1, 11), inertia, 'bo-')
plt.xlabel('Number of Clusters (k)')
plt.ylabel('Inertia')
plt.title('Elbow Method - Finding Optimal k')
plt.tight_layout()
plt.show()

kmeans = KMeans(n_clusters=5, random_state=42, n_init=10)
df['Cluster'] = kmeans.fit_predict(scaled)

colors = ['red', 'blue', 'green', 'orange', 'purple']
labels = [
    'Low Income, Low Spend',
    'High Income, Low Spend',
    'Mid Income, Mid Spend',
    'Low Income, High Spend',
    'High Income, High Spend'
]

plt.figure(figsize=(9, 6))
for i in range(5):
    c = df[df['Cluster'] == i]
    plt.scatter(c['Annual Income (k$)'], c['Spending Score (1-100)'],
                color=colors[i], label=labels[i], s=60)

centers = scaler.inverse_transform(kmeans.cluster_centers_)
plt.scatter(centers[:, 0], centers[:, 1], c='black', marker='X', s=200, label='Centroids')
plt.xlabel('Annual Income (k$)')
plt.ylabel('Spending Score (1-100)')
plt.title('Customer Segmentation using K-Means Clustering')
plt.legend()
plt.tight_layout()
plt.show()

print("\n=== Cluster Summary ===")
summary = df.groupby('Cluster')[['Age', 'Annual Income (k$)', 'Spending Score (1-100)']].mean().round(2)
summary['Count'] = df['Cluster'].value_counts().sort_index()
summary['Group'] = labels
print(summary)