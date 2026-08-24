#!/usr/bin/env python
"""Extract full BERTopic topic list and HDBSCAN cluster details for reviewer response."""

import json
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from bertopic import BERTopic
from sklearn.cluster import HDBSCAN
from sklearn.feature_extraction.text import CountVectorizer
from umap import UMAP

warnings.filterwarnings("ignore")

ROOT = Path(__file__).resolve().parent
DATA = ROOT / "data_preprocessed.csv"
OUT_DIR = ROOT / "results" / "rq1"
EMBED_CACHE = OUT_DIR / "doc_embeddings.npy"

EMBED_MODEL = "sentence-transformers/all-MiniLM-L6-v2"
RANDOM_STATE = 42

# Theme keywords for mapping
THEME_KEYWORDS = {
    "Detection": [
        "detect", "detection", "detecting", "classifier", "classification",
        "identify", "identifying", "identification", "deep learning",
        "neural network", "machine learning", "nlp", "bert", "lstm", "cnn",
        "fake news detection", "rumor detection", "rumour detection",
    ],
    "Credibility": [
        "credibility", "credible", "trustworthiness", "trustworthy",
        "reliability", "reliable", "trust", "reputation", "authority",
        "source credibility",
    ],
    "Verification": [
        "fact-check", "fact check", "factcheck", "verification", "verify",
        "verifying", "debunk", "debunking", "claim verification",
        "fact checking",
    ],
    "Literacy": [
        "literacy", "inoculation", "prebunk", "prebunking", "education",
        "intervention", "critical thinking", "awareness", "media literacy",
        "information literacy", "health literacy", "digital literacy",
    ],
    "Diffusion": [
        "diffusion", "spread", "spreading", "propagation", "propagate",
        "viral", "cascade", "dissemination", "transmission", "sharing dynamics",
        "network diffusion", "epidemic",
    ],
}


def main():
    # Load data and embeddings
    df = pd.read_csv(DATA)
    df["text_raw"] = (
        df["Title"].fillna("").astype(str) + ". " + df["Abstract"].fillna("").astype(str)
    ).str.strip()
    n_docs = len(df)
    print(f"Total documents: {n_docs}")

    doc_emb = np.load(EMBED_CACHE)
    print(f"Embeddings shape: {doc_emb.shape}")

    # --- Replicate BERTopic pipeline ---
    umap_model = UMAP(
        n_neighbors=15, n_components=5, min_dist=0.0,
        metric="cosine", random_state=RANDOM_STATE,
    )
    umap_emb = umap_model.fit_transform(doc_emb)
    print(f"UMAP embedding shape: {umap_emb.shape}")

    # Run HDBSCAN manually with min_cluster_size=40 (what BERTopic uses)
    # BERTopic sets min_samples = min_cluster_size when min_samples not specified
    clusterer = HDBSCAN(
        min_cluster_size=40,
        min_samples=40,
        metric="euclidean",
        cluster_selection_method="eom",
    )
    cluster_labels = clusterer.fit_predict(umap_emb)

    # HDBSCAN cluster summary
    hdb_labels, hdb_counts = np.unique(cluster_labels, return_counts=True)
    print("\n=== HDBSCAN raw clusters (before BERTopic merging) ===")
    total_outlier = 0
    clusters_found = []
    for label, count in zip(hdb_labels, hdb_counts):
        pct = count / n_docs * 100
        label_str = f"Cluster {label}" if label != -1 else "Outlier (-1)"
        print(f"  {label_str}: {count} docs ({pct:.2f}%)")
        if label != -1:
            clusters_found.append((label, count, pct))
        else:
            total_outlier = count

    print(f"\n  Total HDBSCAN clusters (excl. outliers): {len(clusters_found)}")
    print(f"  Outlier docs (HDBSCAN): {total_outlier} ({total_outlier/n_docs*100:.1f}%)")

    # --- Run full BERTopic with same params ---
    vectorizer = CountVectorizer(
        stop_words="english", min_df=2, max_df=0.95, ngram_range=(1, 2),
    )
    topic_model = BERTopic(
        umap_model=umap_model,
        vectorizer_model=vectorizer,
        min_topic_size=40,
        nr_topics="auto",
        verbose=False,
    )
    topics, probs = topic_model.fit_transform(df["text_raw"].tolist(), doc_emb)

    # Get BERTopic topic info
    info = topic_model.get_topic_info()
    print("\n=== BERTopic final topics (after nr_topics=auto merging) ===")
    print(f"Total topics (excl. outlier -1): {len(info) - 1}")
    for _, row in info.iterrows():
        size = row["Count"]
        pct = size / n_docs * 100
        tid = int(row["Topic"])
        if tid == -1:
            print(f"  Outlier (-1): {size} docs ({pct:.1f}%)")
        else:
            words = [w for w, _ in topic_model.get_topic(tid)[:10]]
            print(f"  Topic {tid}: {size} docs ({pct:.1f}%) | top words: {', '.join(words)}")

    # --- Map BERTopic topics to themes ---
    print("\n=== Topic-to-theme mapping (keyword overlap) ===")
    topic_theme_map = {}
    for _, row in info.iterrows():
        tid = int(row["Topic"])
        if tid == -1:
            topic_theme_map[tid] = "Outlier"
            print(f"  Topic -1 (Outlier): {row['Count']} docs")
            continue
        words = [w for w, _ in topic_model.get_topic(tid)[:15]]
        blob = " ".join(words).lower()
        scores = {}
        for theme, kws in THEME_KEYWORDS.items():
            hits = sum(1 for k in kws if k.replace("-", " ") in blob or k in blob)
            scores[theme] = hits
        best = max(scores, key=scores.get)
        best_hits = scores[best]
        topic_theme_map[tid] = best
        print(f"  Topic {tid} ({row['Count']} docs) -> {best} (keyword hits: {best_hits})")
        print(f"    Top words: {', '.join(words)}")
        print(f"    All hits: {scores}")

    # --- Also check with smaller min_topic_size for comparison ---
    print("\n=== BERTopic with min_topic_size=15 (sensitivity check) ===")
    topic_model_small = BERTopic(
        umap_model=umap_model,
        vectorizer_model=vectorizer,
        min_topic_size=15,
        nr_topics=None,  # no auto-merging
        verbose=False,
    )
    topics_small, _ = topic_model_small.fit_transform(df["text_raw"].tolist(), doc_emb)
    info_small = topic_model_small.get_topic_info()
    print(f"Topics found with min_topic_size=15: {len(info_small) - 1} (excl. outlier)")
    for _, row in info_small.iterrows():
        tid = int(row["Topic"])
        size = row["Count"]
        pct = size / n_docs * 100
        if tid == -1:
            print(f"  Outlier (-1): {size} docs ({pct:.1f}%)")
        else:
            words = [w for w, _ in topic_model_small.get_topic(tid)[:8]]
            print(f"  Topic {tid}: {size} docs ({pct:.1f}%) | {', '.join(words)}")

    # --- Temporal distribution of the 2 surviving topics ---
    print("\n=== Temporal distribution of surviving topics ===")
    df["topic"] = topics
    for tid in sorted(set(topics)):
        if tid == -1:
            continue
        sub = df[df["topic"] == tid]
        yearly = sub.groupby("Year").size()
        print(f"\n  Topic {tid} ({topic_theme_map[tid]}):")
        for year, count in yearly.items():
            print(f"    {year}: {count} docs")

    # Save full topic info
    output = {
        "n_documents": n_docs,
        "bertopic_params": {
            "min_topic_size": 40,
            "nr_topics": "auto",
            "umap_n_neighbors": 15,
            "umap_n_components": 5,
            "umap_min_dist": 0.0,
            "hdbscan_min_samples": 40,
        },
        "hdbscan_raw_clusters": {
            "n_clusters_excl_outliers": int(len(clusters_found)),
            "n_outlier_docs": int(total_outlier),
            "outlier_pct": float(total_outlier / n_docs * 100),
            "clusters": [{"label": int(l), "count": int(c), "pct": float(p * 100 / n_docs)} for l, c, p in [(l, c, 0) for l, c in zip(hdb_labels, hdb_counts) if l != -1] + [(l, c, 0) for l, c in zip(hdb_labels, hdb_counts) if l != -1]],
        },
        "bertopic_final_topics": [
            {
                "topic_id": int(row["Topic"]),
                "count": int(row["Count"]),
                "pct": float(row["Count"] / n_docs * 100),
                "top_words": [w for w, _ in topic_model.get_topic(int(row["Topic"]))[:10]] if row["Topic"] != -1 else [],
                "mapped_theme": topic_theme_map.get(int(row["Topic"]), "Unknown"),
            }
            for _, row in info.iterrows()
        ],
        "topic_theme_mapping": {str(k): v for k, v in topic_theme_map.items()},
        "sensitivity_min_15_n_topics": int(len(info_small) - 1),
    }

    with open(OUT_DIR / "bertopic_full_topic_list.json", "w") as f:
        json.dump(output, f, indent=2)
    print(f"\nSaved full topic info to {OUT_DIR / 'bertopic_full_topic_list.json'}")


if __name__ == "__main__":
    main()
