
from sklearn.datasets import make_blobs
import matplotlib.pyplot as plt
from kmeans_scratch import KMeansScratch

X, y = make_blobs(n_samples=300, centers=3, random_state=42)

model = KMeansScratch(k=3)
model.fit(X)
preds = model.predict(X)

plt.scatter(X[:,0], X[:,1], c=preds)
plt.scatter(model.centroids[:,0], model.centroids[:,1], marker='x', s=200)
plt.savefig("result.png")
