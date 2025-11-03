import pandas as pd
import numpy as np
from sklearn.decomposition import PCA
from sklearn.cluster import KMeans

def compute_clusters(df, n_clusters=5):
    embeddings = np.array(df["embedding"].tolist())

    # Reduce to 2D for visualization
    pca = PCA(n_components=2)
    coords = pca.fit_transform(embeddings)
    df["x"] = coords[:, 0]
    df["y"] = coords[:, 1]

    # Cluster assignment
    kmeans = KMeans(n_clusters=n_clusters, n_init="auto")
    df["cluster"] = kmeans.fit_predict(embeddings)

    return df
