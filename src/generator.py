from datetime import datetime, timedelta
import numpy as np
import json
import uuid
import random

def generate_embedding(dim=8):
    vec = np.random.rand(dim)
    vec = vec / np.linalg.norm(vec)
    return vec.tolist()

def generate_site(topic, subtopics, content_depth_range=(0.3, 0.9)):
    # سن محتوا بین 0 تا 720 روز (حدود 2 سال)
    days_old = random.randint(0, 720)
    publish_date = (datetime.now() - timedelta(days=days_old)).strftime("%Y-%m-%d")

    return {
        "site_id": str(uuid.uuid4())[:8],
        "main_topic": topic,
        "subtopics": {
            st: float(np.round(np.random.uniform(0.05, 0.5), 2))
            for st in subtopics
        },
        "embedding": generate_embedding(),
        "content_depth": float(np.round(np.random.uniform(*content_depth_range), 2)),
        "entity_cohesion": float(np.round(np.random.uniform(0.3, 0.9), 2)),
        "authority_score": int(np.random.randint(5, 80)),
        "brand_signal_strength": float(np.round(np.random.uniform(0.0, 0.4), 2)),
        "cross_domain_influence": float(np.round(np.random.uniform(0.1, 0.7), 2)),
        "publish_date": publish_date,   # ✅ اضافه شد
        "days_old": days_old            # ✅ اضافه شد (محاسبه‌ی مستقیم)
    }

def generate_web(num_sites=50, mode="crypto"):
    if mode == "crypto":
        topic = "crypto"
        subtopics = ["exchange_platforms", "wallets", "memecoins", "trading_strategies"]

    elif mode == "ecommerce":
        topic = "ecommerce"
        subtopics = ["shoes", "phones", "accessories", "fashion"]

    else:
        raise ValueError("Mode must be 'crypto' or 'ecommerce'")

    sites = [generate_site(topic, subtopics) for _ in range(num_sites)]
    return sites

def save_web(sites, path="data/sites.json"):
    with open(path, "w") as f:
        json.dump(sites, f, indent=2)
