import numpy as np
import pandas as pd
import random

def generate_link_graph(df, avg_out_links=3):
    n = len(df)
    adjacency = np.zeros((n, n))

    # Create outbound links
    for i in range(n):
        out_links = random.sample(range(n), k=min(avg_out_links, n-1))
        for j in out_links:
            if i != j:
                adjacency[i][j] = 1

    return adjacency


def compute_pagerank(adjacency, df, damping=0.85, iterations=50):
    quality = compute_link_quality(adjacency, df)

    weighted = adjacency * quality
    norm = weighted.sum(axis=0, where=(weighted.sum(axis=0)!=0), keepdims=True)
    M = weighted / norm

    n = len(df)
    pr = np.ones(n) / n

    for _ in range(iterations):
        pr = (1 - damping) / n + damping * M.dot(pr)

    return pr


def apply_link_scores(df, pr_scores):
    df = df.copy()
    df["link_authority_score"] = pr_scores
    return df

def compute_link_quality(adjacency, df):
    n = len(df)
    quality = np.zeros((n, n))

    for i in range(n):
        for j in range(n):
            if adjacency[i][j] == 1:
                # پایه اعتماد از authority سایت لینک‌دهنده
                base = df.loc[i, "authority_score"]

                # اگر لینک دهنده و گیرنده در یک خوشه باشند → طبیعی‌تر
                if "cluster" in df.columns and df.loc[i, "cluster"] == df.loc[j, "cluster"]:
                    boost = 0.4
                else:
                    boost = -0.3

                trust = base + boost
                quality[i][j] = max(trust, 0)

    return quality
