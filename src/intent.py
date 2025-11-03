# src/intent.py
import numpy as np
import pandas as pd

INTENTS = ["informational", "transactional", "navigational", "mixed"]

def map_subtopic_to_intent(subtopics):
    """
    یک heuristic ساده: اگر سایت اکامرس است و subtopicهایی مثل 'electronics','fashion' دارد
    احتمال transactional بالا می‌رود. اگر crypto->trading_strategies -> informational/transactional.
    این تابع یک پروفایل اولیه intent به صورت دیکشنری برمی‌گرداند.
    """
    scores = {k: 0.1 for k in INTENTS}

    # flatten subtopic keys
    keys = list(subtopics.keys()) if isinstance(subtopics, dict) else []
    for k in keys:
        key = k.lower()
        if key in ["electronics", "phones", "accessories", "fashion", "shoes", "ecommerce"]:
            scores["transactional"] += 0.5
            scores["mixed"] += 0.2
        if key in ["trading_strategies", "exchange_platforms", "wallets", "defi", "decentralized"]:
            scores["informational"] += 0.5
            scores["transactional"] += 0.2
        if key in ["news", "regulation", "announcements", "updates"]:
            scores["informational"] += 0.6
            scores["navigational"] += 0.2
        if key in ["brand", "homepage", "about", "contact"]:
            scores["navigational"] += 0.7

    # normalize to sum=1
    arr = np.array(list(scores.values()))
    arr = arr / arr.sum()
    return dict(zip(list(scores.keys()), arr.tolist()))

def compute_intent_profiles(df):
    """
    برای هر سایت یک intent vector می‌سازد بر اساس:
    - subtopics (map_subtopic_to_intent)
    - review_influence_factor / price_competitiveness -> transactional boost
    - content_depth -> informational boost
    - brand_signal_strength -> navigational boost
    """
    profiles = []
    for _, row in df.iterrows():
        base = map_subtopic_to_intent(row.get("subtopics", {}))

        # feature-based tweaks
        transactional = base["transactional"] + 0.3 * row.get("review_influence_factor", 0)
        informational = base["informational"] + 0.4 * row.get("content_depth", 0)
        navigational = base["navigational"] + 0.5 * row.get("brand_signal_strength", 0)
        mixed = base["mixed"]

        vec = np.array([informational, transactional, navigational, mixed])
        # normalize
        vec = np.maximum(vec, 0.0)
        if vec.sum() == 0:
            vec = np.ones_like(vec) / len(vec)
        else:
            vec = vec / vec.sum()

        profiles.append(dict(zip(["informational","transactional","navigational","mixed"], vec.tolist())))
    df["intent_profile"] = profiles
    return df

def intent_match_score(site_profile, query_intent_vector):
    """
    cosine-like similarity between site intent distribution and query intent vector.
    query_intent_vector must be dict with same keys.
    """
    keys = ["informational","transactional","navigational","mixed"]
    s = np.array([site_profile[k] for k in keys])
    q = np.array([query_intent_vector.get(k,0) for k in keys])
    # cosine with protection
    if np.linalg.norm(s)==0 or np.linalg.norm(q)==0:
        return 0.0
    return float(np.dot(s, q) / (np.linalg.norm(s)*np.linalg.norm(q)))

def apply_intent_boost(df, query_intent_vector, intent_weight=1.0):
    """
    تولید یک ستون intent_match و یک rank_score جدید که intent_match را ترکیب می‌کند.
    intent_weight: ضریب دخالت intent در تصمیم‌گیری رنک (0..3)
    """
    # ensure profiles present
    if "intent_profile" not in df.columns:
        df = compute_intent_profiles(df)

    matches = []
    for _, row in df.iterrows():
        profile = row["intent_profile"]
        score = intent_match_score(profile, query_intent_vector)
        matches.append(score)
    df["intent_match"] = matches

    # create an intent-modified score: we don't overwrite rank_sites; we return a copy with an added column
    df = df.copy()
    # simple combined score: keep existing rank_score if exists, otherwise build base from features
    base = df.get("rank_score", None)
    if base is None:
        # fallback base composite (lightweight)
        base = (0.8*df.get("authority_score",0)) + (0.6*df.get("content_depth",0)) + (0.5*df.get("topical_similarity",0))
    df["intent_adjusted_score"] = base + intent_weight * df["intent_match"]
    df = df.sort_values(by="intent_adjusted_score", ascending=False)
    df["intent_rank"] = range(1, len(df)+1)
    return df
