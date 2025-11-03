import pandas as pd
import json
from numpy.linalg import norm
import numpy as np

# -----------------------------
# Data Loading
# -----------------------------
def load_sites(path="data/sites.json"):
    with open(path, "r") as f:
        data = json.load(f)
    return pd.DataFrame(data)

# -----------------------------
# Similarity
# -----------------------------
def cosine_similarity(vec_a, vec_b):
    a = np.array(vec_a)
    b = np.array(vec_b)
    return float(np.dot(a, b) / (norm(a) * norm(b)))

def compute_topical_similarity(df):
    if "embedding" not in df.columns:
        df["topical_similarity"] = 0.5
        return df

    embeddings = df["embedding"].tolist()
    sims = []
    for i in range(len(embeddings)):
        row_sims = []
        for j in range(len(embeddings)):
            if i != j:
                row_sims.append(cosine_similarity(embeddings[i], embeddings[j]))
        sims.append(np.mean(row_sims))
    df["topical_similarity"] = sims
    return df

# -----------------------------
# Link Quality
# -----------------------------
def compute_link_quality(df):
    if "internal_links" not in df.columns:
        df["internal_links"] = 0
    if "external_links" not in df.columns:
        df["external_links"] = 0
    if "authority_score" not in df.columns:
        df["authority_score"] = 0.5

    df["internal_link_density"] = df["internal_links"] / (df["internal_links"] + df["external_links"] + 1)
    df["link_quality"] = (df["internal_link_density"] * 0.4) + (df["authority_score"] * 0.6)
    return df

# -----------------------------
# Network Penalty
# -----------------------------
def compute_network_penalty(df):
    if "topical_similarity" not in df.columns:
        df["topical_similarity"] = 0.5
    if "internal_link_density" not in df.columns:
        df["internal_link_density"] = 0.5

    penalty = 1 - (0.5 * df["topical_similarity"] + 0.5 * df["internal_link_density"])
    penalty = penalty.clip(lower=0.6, upper=1.0)
    df["network_penalty"] = penalty
    return df

# -----------------------------
# Ranking (UPDATED → added w7 * freshness)
# -----------------------------
def rank_sites(df, w1, w2, w3, w4, w5, w6, w7):
    df = df.copy()
    df = compute_topical_similarity(df)
    df = compute_link_quality(df)
    df = compute_network_penalty(df)
    df = compute_freshness(df)


    if "freshness" not in df.columns:
        df["freshness"] = 0.1  # fallback if missing

    df["rank_score"] = (
    (w1 * df.get("content_depth", 0)) +
    (w2 * df.get("entity_cohesion", 0)) +
    (w3 * df.get("authority_score", 0)) +
    (w4 * df.get("brand_signal_strength", 0)) +
    (w5 * df.get("cross_domain_influence", 0)) +
    (w6 * df.get("topical_similarity", 0)) +
    (0.8 * df.get("link_quality", 0)) +
    (w7 * df.get("freshness", 0))     
) * df["network_penalty"]

    df = df.sort_values(by="rank_score", ascending=False)
    df["rank"] = range(1, len(df) + 1)
    return df

# -----------------------------
# Comparison
# -----------------------------
def compare_rankings(old_df, new_df):
    merged = old_df.merge(new_df[["site_id", "rank"]], on="site_id", suffixes=("_old", "_new"))
    merged["rank_change"] = merged["rank_old"] - merged["rank_new"]
    return merged.sort_values(by="rank_change", ascending=False)

def compute_domain_shock(df):
    shock = abs(df["rank_change"]).mean()
    return round(shock, 2)


def compute_freshness(df, decay_rate=180):
    if "days_old" not in df.columns:
        df["days_old"] = np.random.randint(0, 400, size=len(df))  # fallback if needed

    df["freshness"] = np.exp(-(df["days_old"] / decay_rate))
    return df