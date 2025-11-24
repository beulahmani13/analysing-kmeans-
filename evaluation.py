
import numpy as np

def inertia(X, labels, centroids):
    return sum(np.linalg.norm(X[i] - centroids[labels[i]])**2 for i in range(len(X)))

def elbow_method(X, max_k=10):
    from kmeans_scratch import KMeansScratch
    results = []
    for k in range(1, max_k+1):
        model = KMeansScratch(k=k)
        model.fit(X)
        results.append(inertia(X, model.labels, model.centroids))
    return results
