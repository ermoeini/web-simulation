import streamlit as st
from src.generator import generate_web, save_web
from src.ranker import load_sites, rank_sites, compare_rankings, compute_domain_shock, compute_topical_similarity
import pandas as pd
import matplotlib.pyplot as plt
from src.cluster import compute_clusters
from src.link_graph import generate_link_graph, compute_pagerank, apply_link_scores
import numpy as np
from src.intent import compute_intent_profiles, apply_intent_boost, INTENTS


st.title("🧠 SEO Synthetic Web Simulator — MVP")

# --- 1) Generate Synthetic Web ---
st.header("1) Generate Synthetic Web")
mode = st.selectbox("Select Domain:", ["crypto", "ecommerce"])
num = st.slider("Number of Sites to Generate:", 10, 200, 50)

if "previous_ranking" not in st.session_state:
    st.session_state["previous_ranking"] = None

if st.button("Generate Synthetic Web"):
    sites = generate_web(num_sites=num, mode=mode)
    save_web(sites)
    st.success(f"{num} sites generated and saved to data/sites.json")
    st.json(sites[:3])
    # Clear previous link data
    if "df_with_links" in st.session_state:
        del st.session_state["df_with_links"]

# --- 2) Load Sites ---
st.header("2) Ranking & Core Update Simulation")
if st.button("Load Sites"):
    df = st.session_state.get("df_with_links", load_sites())
    st.success("Sites loaded successfully!")
    st.write(df.head())
else:
    try:
        df = load_sites()
    except:
        df = pd.DataFrame()

# --- 3) Ranking Simulation ---
if not df.empty:
    st.subheader("Ranking Weight Controls (Simulate Google Update)")

    w1 = st.slider("Content Depth Weight", 0.0, 3.0, 1.0)
    w2 = st.slider("Entity Cohesion Weight", 0.0, 3.0, 1.0)
    w3 = st.slider("Authority Weight", 0.0, 3.0, 1.0)
    w4 = st.slider("Brand Signal Weight", 0.0, 3.0, 1.0)
    w5 = st.slider("Cross-Domain Influence Weight", 0.0, 3.0, 1.0)
    w6 = st.slider("Topical Relevance Weight", 0.0, 3.0, 1.0)
    w7 = st.slider("Freshness Weight", 0.0, 3.0, 1.0)


    if st.button("Run Ranking Simulation"):
        # Compute Topical Similarity
        df = compute_topical_similarity(df)

        # Ensure links are present (if PageRank hasn't been applied yet)
        if "internal_links" not in df.columns:
            df["internal_links"] = np.random.randint(1, 5, size=len(df))
        if "external_links" not in df.columns:
            df["external_links"] = np.random.randint(1, 5, size=len(df))
        if "link_authority_score" not in df.columns:
            df["link_authority_score"] = np.random.rand(len(df))

        ranked_new = rank_sites(df, w1, w2, w3, w4, w5, w6, w7)

        if st.session_state["previous_ranking"] is not None:
            comparison = compare_rankings(st.session_state["previous_ranking"], ranked_new)

            st.subheader("Rank Change Results")
            st.write(comparison.head(20))

            shock = compute_domain_shock(comparison)
            st.metric(label="Domain Shock Index", value=shock)

            st.subheader("Rank Movement Visualization")
            fig, ax = plt.subplots()
            ax.scatter(comparison["rank_old"], comparison["rank_new"])
            ax.set_xlabel("Old Rank")
            ax.set_ylabel("New Rank")
            ax.set_title("Rank Movement After Weight Update")
            st.pyplot(fig)

        else:
            st.info("✅ First ranking applied. Now change weights & run again to compare.")

        st.session_state["previous_ranking"] = ranked_new

# --- 4) Topical Map Visualization ---
st.header("3) Topical Space Visualization")
if not df.empty:
    n = st.slider("Number of Topic Clusters:", 2, 12, 5)
    if st.button("Generate Topical Map"):
        df_clustered = compute_clusters(df, n_clusters=n)
        st.subheader("Topical Cluster Data")
        st.write(df_clustered[["site_id", "cluster", "x", "y"]])
        st.subheader("Topical Space Map")
        fig, ax = plt.subplots()
        scatter = ax.scatter(df_clustered["x"], df_clustered["y"], c=df_clustered["cluster"])
        ax.set_xlabel("Semantic Dimension 1")
        ax.set_ylabel("Semantic Dimension 2")
        ax.set_title("Topical Map of Synthetic Web")
        st.pyplot(fig)

# --- AI SERP Intent Engine ---
st.header("5) AI SERP Intent Engine (Query Intent Simulation)")

if not df.empty:
    # ensure site intent profiles exist
    df = compute_intent_profiles(df)

    # intent presets
    intent_preset = st.selectbox("Select Query Intent Preset:",
                                ["Informational Query", "Transactional Query", "Navigational Query", "Mixed Query"])

    preset_vectors = {
        "Informational Query": {"informational": 0.85, "transactional": 0.05, "navigational": 0.05, "mixed": 0.05},
        "Transactional Query": {"informational": 0.05, "transactional": 0.85, "navigational": 0.05, "mixed": 0.05},
        "Navigational Query": {"informational": 0.05, "transactional": 0.05, "navigational": 0.85, "mixed": 0.05},
        "Mixed Query": {"informational": 0.33, "transactional": 0.33, "navigational": 0.17, "mixed": 0.17}
    }

    query_vector = preset_vectors[intent_preset]

    intent_weight = st.slider("Intent Match Weight (how strongly SERP prefers intent-fit results)", 0.0, 3.0, 1.0)

    if st.button("Simulate SERP for Query Intent"):
        df_intent = apply_intent_boost(df, query_vector, intent_weight=intent_weight)

        # construct simple SERP layout:
        # Shopping block: top 3 transactional (intent-adjusted)
        shopping_block = df_intent[df_intent["intent_profile"].apply(lambda p: p["transactional"])>0.2].nsmallest(3, "intent_adjusted_score")

        # Top Stories (news-like): choose high topical_similarity & informational & recent (we don't have freshness; use topical_sim as proxy)
        top_stories = df_intent[df_intent["intent_profile"].apply(lambda p: p["informational"])>0.2].nlargest(3, "intent_adjusted_score")

        # People Also Ask (PAA): choose mid-ranked informational sites (3)
        paa_block = df_intent[df_intent["intent_profile"].apply(lambda p: p["informational"])>0.15].nlargest(3, "intent_adjusted_score")

        # Organic results: top 10 by intent_adjusted_score
        organic = df_intent.head(10)[["site_id","intent_adjusted_score","intent_match","intent_profile"]]

        st.subheader("SERP Layout (simulated)")
        st.markdown("**Shopping (transactional block)**")
        st.write(shopping_block[["site_id","intent_adjusted_score"]])

        st.markdown("**Top Stories (news-like block)**")
        st.write(top_stories[["site_id","intent_adjusted_score"]])

        st.markdown("**People Also Ask (PAA)**")
        st.write(paa_block[["site_id","intent_adjusted_score"]])

        st.markdown("**Organic Top 10**")
        st.write(organic)

        st.metric("Query Intent", intent_preset)


# --- 5) Link Graph + PageRank ---
st.header("4) Link Graph + PageRank Simulation")
if not df.empty:
    out_count = st.slider("Average Outbound Links per Site:", 1, 10, 3)

    if st.button("Generate Link Graph & Compute PageRank"):
        adjacency = generate_link_graph(df, avg_out_links=out_count)
        pr_scores = compute_pagerank(adjacency, df)
        df = apply_link_scores(df, pr_scores)

        # Auto add link columns for Ranker
        if "internal_links" not in df.columns:
            df["internal_links"] = np.random.randint(1, 5, size=len(df))
        if "external_links" not in df.columns:
            df["external_links"] = np.random.randint(1, 5, size=len(df))
        if "link_authority_score" not in df.columns:
            df["link_authority_score"] = df["link_authority_score"] if "link_authority_score" in df else pr_scores

        st.session_state["df_with_links"] = df
        st.success("✅ Link Graph & PageRank Applied")
        st.write(df[["site_id", "link_authority_score", "internal_links", "external_links"]].head(20))

# --- 5) Simulate PBN / Link Attack ---
st.header("5) Simulate PBN / Link Attack")

if not df.empty:
    num_target = st.slider("Number of Sites to Simulate PBN:", 1, min(10, len(df)), 2)

    if st.button("Run PBN Simulation"):
        df_attack = df.copy()

        # ✅ اطمینان از وجود ستون‌های مورد نیاز
        if "internal_links" not in df_attack.columns:
            df_attack["internal_links"] = np.random.randint(1, 5, size=len(df_attack))
        if "external_links" not in df_attack.columns:
            df_attack["external_links"] = np.random.randint(1, 5, size=len(df_attack))
        if "link_authority_score" not in df_attack.columns:
            df_attack["link_authority_score"] = np.random.rand(len(df_attack))

        # انتخاب سایت‌های هدف تصادفی
        target_sites = df_attack.sample(num_target).index

        # اضافه کردن لینک‌های مصنوعی (PBN links)
        for idx in target_sites:
            df_attack.at[idx, "internal_links"] += np.random.randint(5, 15)
            df_attack.at[idx, "external_links"] += np.random.randint(5, 15)
            df_attack.at[idx, "link_authority_score"] += np.random.rand() * 0.5

        # مجدد اعمال محاسبات رتبه‌بندی
        ranked_attack = rank_sites(df_attack, w1, w2, w3, w4, w5, w6)

        # مقایسه رتبه‌ها
        comparison_attack = compare_rankings(st.session_state["previous_ranking"], ranked_attack)

        st.subheader("Rank Change After PBN Simulation")
        st.write(comparison_attack.head(20))

        shock_attack = compute_domain_shock(comparison_attack)
        st.metric(label="Domain Shock Index (PBN)", value=shock_attack)

        # Scatter plot
        fig, ax = plt.subplots()
        ax.scatter(comparison_attack["rank_old"], comparison_attack["rank_new"])
        ax.set_xlabel("Old Rank")
        ax.set_ylabel("New Rank")
        ax.set_title("Rank Movement After PBN Attack")
        st.pyplot(fig)
