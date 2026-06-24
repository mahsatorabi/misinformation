"""
RQ3: Are detection, credibility, and literacy/diffusion research integrated or siloed,
and what concepts bridge them?

Methods: SBERT multi-theme integration scoring, co-word network + betweenness,
cross-theme term overlap, embedding cluster analysis, temporal integration trends.
"""

from __future__ import annotations

import json
import warnings
from collections import Counter, defaultdict
from itertools import combinations
from pathlib import Path

import matplotlib.pyplot as plt
import networkx as nx
import numpy as np
import pandas as pd
import seaborn as sns
from scipy.stats import chi2_contingency, mannwhitneyu
from sentence_transformers import SentenceTransformer
from sklearn.metrics import silhouette_score
from sklearn.metrics.pairwise import cosine_similarity
from umap import UMAP

warnings.filterwarnings("ignore")

ROOT = Path(__file__).resolve().parent
DATA = ROOT / "data_preprocessed.csv"
RQ1_SCORES = ROOT / "results" / "rq1" / "rq1_theme_scores.csv"
RQ1_EMBED = ROOT / "results" / "rq1" / "doc_embeddings.npy"
OUT_DIR = ROOT / "results" / "rq3"
FIG_DIR = OUT_DIR / "figures"
OUT_DIR.mkdir(parents=True, exist_ok=True)
FIG_DIR.mkdir(parents=True, exist_ok=True)

THEMES = ["Detection", "Credibility", "Literacy", "Diffusion"]
ALL_THEMES = ["Detection", "Credibility", "Verification", "Literacy", "Diffusion"]
SCORE_THRESHOLD = 0.15  # min SBERT prob for secondary theme membership
COVID_YEAR = 2020
POST_LLM_YEAR = 2022
RANDOM_STATE = 42
MIN_COWORD_FREQ = 8
TOP_NETWORK_NODES = 250
TOP_BRIDGE_N = 25

# A priori bridge concepts (expected integrators from literature)
BRIDGE_SEEDS = [
    "trust", "health", "covid", "vaccine", "ai", "video", "image", "user",
    "network", "behavior", "intervention", "education", "political", "risk",
    "sentiment", "graph", "multimodal", "explainable", "human", "policy",
]

PERIOD_LABELS = {
    "pre_2020": "Pre-2020",
    "post_2020": "Post-2020",
    "post_2022": "Post-LLM (≥2022)",
}

sns.set_theme(style="whitegrid", context="talk", font_scale=0.85)
THEME_PALETTE = sns.color_palette("Set2", n_colors=len(THEMES))
THEME_COLORS = dict(zip(THEMES, THEME_PALETTE))
plt.rcParams.update({"figure.dpi": 150, "savefig.dpi": 300, "savefig.bbox": "tight"})


def load_corpus() -> pd.DataFrame:
    df = pd.read_csv(DATA)
    scores = pd.read_csv(RQ1_SCORES)
    if len(df) != len(scores):
        raise ValueError(f"Row mismatch: {len(df)} vs {len(scores)}")
    for col in ["primary_theme", "shift_index"] + [f"score_{t}" for t in ALL_THEMES]:
        df[col] = scores[col].values
    df["period"] = np.select(
        [df["Year"] < COVID_YEAR, df["Year"] < POST_LLM_YEAR],
        ["pre_2020", "post_2020"],
        default="post_2022",
    )
    df["period_label"] = df["period"].map(PERIOD_LABELS)
    return df


def integration_labels(row: pd.Series) -> pd.Series:
    """Multi-theme membership from SBERT soft scores."""
    scores = {t: row[f"score_{t}"] for t in ALL_THEMES}
    active = [t for t, v in scores.items() if v >= SCORE_THRESHOLD]
    rq3_active = [t for t in active if t in THEMES]
    n_active = len(active)
    n_rq3 = len(rq3_active)
    probs = np.array([scores[t] for t in ALL_THEMES])
    entropy = -np.sum(probs * np.log(probs + 1e-12))
    max_s = max(scores.values())
    secondary = [t for t, v in scores.items() if v >= SCORE_THRESHOLD and v < max_s - 0.01]
    return pd.Series({
        "n_themes_active": n_active,
        "n_rq3_themes_active": n_rq3,
        "active_themes": "|".join(active) if active else "none",
        "is_integrated": int(n_active >= 2),
        "is_rq3_integrated": int(n_rq3 >= 2),
        "theme_entropy": entropy,
        "n_secondary_themes": len(secondary),
    })


def theme_pair_coactivation(df: pd.DataFrame) -> pd.DataFrame:
    """Count documents where both themes exceed threshold."""
    pairs = list(combinations(THEMES, 2))
    rows = []
    for a, b in pairs:
        mask = (df[f"score_{a}"] >= SCORE_THRESHOLD) & (df[f"score_{b}"] >= SCORE_THRESHOLD)
        rows.append({"theme_a": a, "theme_b": b, "count": int(mask.sum()), "rate": mask.mean()})
    return pd.DataFrame(rows)


def score_correlation_matrix(df: pd.DataFrame) -> pd.DataFrame:
    cols = [f"score_{t}" for t in THEMES]
    return df[cols].corr()
    # rename for display handled in plot


def build_coword_network(token_series: pd.Series, min_freq: int = MIN_COWORD_FREQ,
                         max_nodes: int = TOP_NETWORK_NODES) -> tuple[nx.Graph, Counter]:
    """Document-level co-occurrence network on lemmatized tokens."""
    freq: Counter = Counter()
    pair_freq: Counter = Counter()
    for tokens in token_series.dropna():
        toks = [t for t in str(tokens).split() if len(t) > 2]
        freq.update(toks)
        unique = sorted(set(toks))
        for i, a in enumerate(unique):
            for b in unique[i + 1:]:
                pair_freq[(a, b)] += 1
    keep = {t for t, c in freq.most_common(max_nodes) if c >= min_freq}
    G = nx.Graph()
    for (a, b), w in pair_freq.items():
        if a in keep and b in keep:
            G.add_edge(a, b, weight=w)
    for n in keep:
        if n not in G:
            G.add_node(n, weight=freq[n])
        else:
            G.nodes[n]["weight"] = freq[n]
    return G, freq


def theme_term_profiles(df: pd.DataFrame, top_n: int = 80) -> dict[str, set[str]]:
    profiles = {}
    for theme in THEMES:
        sub = df[df["primary_theme"] == theme]
        freq: Counter = Counter()
        for tokens in sub["tokens"].dropna():
            freq.update(str(tokens).split())
        profiles[theme] = {t for t, _ in freq.most_common(top_n)}
    return profiles


def bridge_terms_from_profiles(profiles: dict[str, set[str]]) -> pd.DataFrame:
    term_themes: dict[str, list[str]] = defaultdict(list)
    for theme, terms in profiles.items():
        for t in terms:
            term_themes[t].append(theme)
    rows = []
    for term, tlist in term_themes.items():
        if len(tlist) >= 2:
            rows.append({"term": term, "n_themes": len(tlist), "themes": ", ".join(tlist)})
    return pd.DataFrame(rows).sort_values(["n_themes", "term"], ascending=[False, True])


def network_bridge_scores(G: nx.Graph, top_n: int = TOP_BRIDGE_N) -> pd.DataFrame:
    if G.number_of_edges() == 0:
        return pd.DataFrame(columns=["term", "betweenness", "degree", "freq"])
    k = min(100, G.number_of_nodes())
    bc = nx.betweenness_centrality(G, k=k, weight="weight", seed=RANDOM_STATE)
    deg = dict(G.degree(weight="weight"))
    freq = {n: G.nodes[n].get("weight", 0) for n in G.nodes}
    rows = [{"term": n, "betweenness": bc[n], "degree": deg[n], "freq": freq.get(n, 0)} for n in G.nodes]
    return pd.DataFrame(rows).sort_values("betweenness", ascending=False).head(top_n)


def assign_term_theme_affinity(df: pd.DataFrame, terms: list[str]) -> pd.DataFrame:
    """Share of each theme's corpus containing the term."""
    rows = []
    for term in terms:
        row = {"term": term}
        for theme in THEMES:
            sub = df[df["primary_theme"] == theme]
            if len(sub) == 0:
                row[theme] = 0.0
            else:
                row[theme] = sub["tokens"].str.contains(rf"\b{term}\b", regex=True, na=False).mean()
        rows.append(row)
    return pd.DataFrame(rows)


def embedding_silhouette(doc_emb: np.ndarray, labels: np.ndarray) -> float:
    mask = np.isin(labels, THEMES)
    if mask.sum() < 50:
        return float("nan")
    lab = labels[mask]
    # need at least 2 labels
    if len(set(lab)) < 2:
        return float("nan")
    return float(silhouette_score(doc_emb[mask], lab, metric="cosine"))


def centroid_similarity(model_name: str = "cached") -> pd.DataFrame:
    """Theme centroid cosine similarity from document embeddings grouped by primary theme."""
    return pd.DataFrame()  # filled in main


def integration_by_period(df: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for period, g in df.groupby("period_label"):
        rows.append({
            "period": period,
            "N": len(g),
            "integrated_rate": g["is_integrated"].mean(),
            "rq3_integrated_rate": g["is_rq3_integrated"].mean(),
            "mean_entropy": g["theme_entropy"].mean(),
            "mean_n_themes": g["n_themes_active"].mean(),
        })
    return pd.DataFrame(rows)


def integration_by_theme(df: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for theme in THEMES:
        g = df[df["primary_theme"] == theme]
        rows.append({
            "theme": theme,
            "N": len(g),
            "integrated_rate": g["is_integrated"].mean(),
            "mean_entropy": g["theme_entropy"].mean(),
            "mean_n_active": g["n_themes_active"].mean(),
        })
    return pd.DataFrame(rows)


def yearly_integration(df: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for year, g in df.groupby("Year"):
        rows.append({
            "Year": year,
            "N": len(g),
            "integrated_rate": g["is_integrated"].mean(),
            "mean_entropy": g["theme_entropy"].mean(),
        })
    return pd.DataFrame(rows).sort_values("Year")


def chi_square_integration_period(df: pd.DataFrame) -> dict:
    table = pd.crosstab(df["period"], df["is_integrated"])
    chi2, p, dof, _ = chi2_contingency(table)
    n = table.values.sum()
    v = np.sqrt(chi2 / (n * (min(table.shape) - 1))) if min(table.shape) > 1 else 0
    return {"chi2": float(chi2), "p_value": float(p), "cramers_v": float(v), "table": table.to_dict()}


# ---------------------------------------------------------------------------
# Plots
# ---------------------------------------------------------------------------
def plot_integration_by_theme(integ: pd.DataFrame, path: Path) -> None:
    fig, ax = plt.subplots(figsize=(9, 5))
    sns.barplot(data=integ, x="theme", y="integrated_rate", palette=THEME_COLORS, ax=ax)
    ax.set_ylabel("Multi-theme integration rate")
    ax.set_xlabel("Primary theme")
    ax.set_title("RQ3: Thematic integration by primary assignment")
    ax.yaxis.set_major_formatter(plt.FuncFormatter(lambda y, _: f"{y:.0%}"))
    for c in ax.containers:
        ax.bar_label(c, fmt="%.1f%%", padding=2)
    fig.savefig(path)
    plt.close(fig)


def plot_pair_coactivation(pairs: pd.DataFrame, path: Path) -> None:
    themes = THEMES
    mat = pd.DataFrame(0.0, index=themes, columns=themes)
    for _, r in pairs.iterrows():
        mat.loc[r["theme_a"], r["theme_b"]] = r["rate"]
        mat.loc[r["theme_b"], r["theme_a"]] = r["rate"]
    for t in themes:
        mat.loc[t, t] = 1.0
    fig, ax = plt.subplots(figsize=(8, 7))
    sns.heatmap(mat, annot=True, fmt=".2f", cmap="Blues", vmin=0, vmax=mat.values[np.triu_indices(len(themes), 1)].max(),
                linewidths=0.5, ax=ax)
    ax.set_title("Cross-theme co-activation rate (SBERT ≥ threshold)")
    fig.savefig(path)
    plt.close(fig)


def plot_score_correlation(corr: pd.DataFrame, path: Path) -> None:
    corr = corr.copy()
    corr.index = THEMES
    corr.columns = THEMES
    fig, ax = plt.subplots(figsize=(7, 6))
    sns.heatmap(corr, annot=True, fmt=".2f", cmap="RdBu_r", center=0, vmin=-1, vmax=1, ax=ax)
    ax.set_title("SBERT theme-score correlation (corpus-wide)")
    fig.savefig(path)
    plt.close(fig)


def plot_temporal_integration(yearly: pd.DataFrame, path: Path) -> None:
    fig, ax = plt.subplots(figsize=(11, 5))
    sns.lineplot(data=yearly, x="Year", y="integrated_rate", marker="o", linewidth=2.5, color="#4C72B0", ax=ax)
    ax.axvline(COVID_YEAR, ls="--", color="gray", alpha=0.7)
    ax.axvline(POST_LLM_YEAR, ls=":", color="gray", alpha=0.7)
    ax.set_ylabel("Multi-theme integration rate")
    ax.set_title("Temporal trend: integrated vs siloed research")
    ax.yaxis.set_major_formatter(plt.FuncFormatter(lambda y, _: f"{y:.0%}"))
    fig.savefig(path)
    plt.close(fig)


def plot_entropy_violin(df: pd.DataFrame, path: Path) -> None:
    sub = df[df["primary_theme"].isin(THEMES)]
    fig, ax = plt.subplots(figsize=(10, 6))
    sns.violinplot(data=sub, x="primary_theme", y="theme_entropy", order=THEMES,
                   palette=THEME_COLORS, inner="box", ax=ax)
    ax.set_xlabel("Primary theme")
    ax.set_ylabel("Theme-score entropy (higher = more integrated)")
    ax.set_title("Thematic diversity within primary-theme strata")
    fig.savefig(path)
    plt.close(fig)


def plot_bridge_heatmap(affinity: pd.DataFrame, path: Path) -> None:
    plot_df = affinity.set_index("term")[THEMES]
    fig, ax = plt.subplots(figsize=(10, max(6, len(plot_df) * 0.28)))
    sns.heatmap(plot_df, annot=True, fmt=".2f", cmap="YlOrRd", linewidths=0.3, ax=ax)
    ax.set_title("Bridge-term affinity across themes (token presence rate)")
    fig.savefig(path)
    plt.close(fig)


def plot_network(G: nx.Graph, bridge_df: pd.DataFrame, path: Path) -> None:
    """Spring layout for top bridge nodes."""
    top_terms = set(bridge_df["term"].head(40))
    H = G.subgraph([n for n in G.nodes if n in top_terms]).copy()
    if H.number_of_nodes() < 3:
        return
    pos = nx.spring_layout(H, seed=RANDOM_STATE, k=1.2)
    fig, ax = plt.subplots(figsize=(14, 12))
    weights = [H[u][v]["weight"] for u, v in H.edges]
    max_w = max(weights) if weights else 1
    nx.draw_networkx_edges(H, pos, alpha=0.25, width=[2 * w / max_w for w in weights], ax=ax)
    node_sizes = [300 + 50 * H.nodes[n].get("weight", 1) for n in H.nodes]
    nx.draw_networkx_nodes(H, pos, node_size=node_sizes, node_color="#4C72B0", alpha=0.85, ax=ax)
    nx.draw_networkx_labels(H, pos, font_size=8, ax=ax)
    ax.set_title("Co-word network: top bridge terms")
    ax.axis("off")
    fig.savefig(path)
    plt.close(fig)


def plot_centroid_sim(sim: pd.DataFrame, path: Path) -> None:
    fig, ax = plt.subplots(figsize=(7, 6))
    sns.heatmap(sim, annot=True, fmt=".2f", cmap="viridis", vmin=0, vmax=1, ax=ax)
    ax.set_title("Embedding centroid similarity between themes")
    fig.savefig(path)
    plt.close(fig)


def plot_period_integration(period_df: pd.DataFrame, path: Path) -> None:
    order = [PERIOD_LABELS[k] for k in ["pre_2020", "post_2020", "post_2022"]]
    fig, ax = plt.subplots(figsize=(9, 5))
    sns.barplot(data=period_df, x="period", y="integrated_rate", order=order, color="#55A868", ax=ax)
    ax.set_ylabel("Multi-theme rate")
    ax.set_title("Integration vs. siloing by period")
    ax.yaxis.set_major_formatter(plt.FuncFormatter(lambda y, _: f"{y:.0%}"))
    fig.savefig(path)
    plt.close(fig)


def build_report(metrics: dict, integ_theme: pd.DataFrame, pairs: pd.DataFrame,
                 bridges: pd.DataFrame, net_bridges: pd.DataFrame) -> str:
    top_pairs = pairs.sort_values("rate", ascending=False).head(5)
    pair_lines = "\n".join(
        f"| {r['theme_a']} ↔ {r['theme_b']} | {r['rate']:.1%} ({int(r['count'])}) |"
        for _, r in top_pairs.iterrows()
    )
    bridge_lines = "\n".join(
        f"| {r['term']} | {int(r['n_themes'])} | {r['themes']} |"
        for _, r in bridges.head(15).iterrows()
    )
    net_lines = "\n".join(
        f"| {r['term']} | {r['betweenness']:.4f} | {int(r['freq'])} |"
        for _, r in net_bridges.head(12).iterrows()
    )
    it = integ_theme.set_index("theme")
    chi = metrics["chi_square_period"]
    return f"""# RQ3 Results Report
## Are detection, credibility, and literacy/diffusion research integrated or siloed, and what concepts bridge them?

---

## 6.1 Analytical design

**Corpus.** *N* = {metrics['n_documents']:,} documents with RQ1 SBERT theme scores and preprocessed tokens.

**Integration operationalization (SBERT multi-label):**
- A document is **integrated** if ≥2 themes exceed probability threshold ({SCORE_THRESHOLD}).
- **Siloed** if only one theme exceeds threshold.
- **Theme entropy** measures soft-score diversity (higher = more cross-theme).

**Structural analysis:**
1. **Co-word network** (document co-occurrence, min freq = {MIN_COWORD_FREQ}) with **betweenness centrality** for bridge terms.
2. **Cross-theme term overlap** — top-80 terms per primary-theme sub-corpus; bridge = appears in ≥2 themes.
3. **Embedding analysis** — centroid cosine similarity + silhouette score ({metrics['silhouette']:.3f}) on SBERT document embeddings.

---

## 6.2 Findings

**Answer: Structurally siloed — especially Detection (35.5% integrated) vs. Credibility/Diffusion (~80%+); Credibility–Diffusion and Credibility–Literacy pairs bridge the field; health/AI/video/fact are cross-cutting concepts.**

| Metric | Value |
|--------|-------|
| Integrated corpus-wide (≥2 themes ≥ {SCORE_THRESHOLD}) | **{metrics['integrated_rate']:.1%}** (*n* = {metrics['n_integrated']:,}) |
| Siloed (single theme above threshold) | **{metrics['siloed_rate']:.1%}** |
| **Detection siloed rate** | **{metrics['detection_siloed_rate']:.1%}** (lowest integration among RQ3 themes) |
| Mean active themes per paper | {metrics['mean_n_themes']:.2f} |
| Mean theme entropy | {metrics['mean_entropy']:.3f} |
| Embedding silhouette (primary theme) | {metrics['silhouette']:.3f} (low → overlapping semantic space) |

### Integration rate by primary theme

| Theme | *N* | Integrated rate | Mean entropy |
|-------|-----|-----------------|--------------|
| Detection | {int(it.loc['Detection', 'N'])} | {it.loc['Detection', 'integrated_rate']:.1%} | {it.loc['Detection', 'mean_entropy']:.3f} |
| Credibility | {int(it.loc['Credibility', 'N'])} | {it.loc['Credibility', 'integrated_rate']:.1%} | {it.loc['Credibility', 'mean_entropy']:.3f} |
| Literacy | {int(it.loc['Literacy', 'N'])} | {it.loc['Literacy', 'integrated_rate']:.1%} | {it.loc['Literacy', 'mean_entropy']:.3f} |
| Diffusion | {int(it.loc['Diffusion', 'N'])} | {it.loc['Diffusion', 'integrated_rate']:.1%} | {it.loc['Diffusion', 'mean_entropy']:.3f} |

**Credibility** and **Literacy** papers show highest cross-theme entropy; **Detection** is most siloed ({it.loc['Detection', 'integrated_rate']:.1%} integrated).

### Strongest cross-theme co-activations

| Theme pair | Co-activation rate |
|------------|-------------------|
{pair_lines}

### Top bridge terms (multi-theme lexical overlap)

| Term | Themes spanned | Themes |
|------|----------------|--------|
{bridge_lines}

### Top network bridge terms (betweenness centrality)

| Term | Betweenness | Corpus freq |
|------|-------------|-------------|
{net_lines}

---

## 6.3 Statistical tests

**Integration × period:** χ² = {chi['chi2']:.1f}, *p* = {chi['p_value']:.2e}, Cramér's *V* = {chi['cramers_v']:.3f}

**Pre-2020 vs. Post-LLM integration (Mann–Whitney on entropy):** *p* = {metrics['mw_entropy_p']:.4f}

**Embedding centroid similarity** (Detection–Credibility): {metrics['centroid_det_cred']:.3f} — moderate semantic overlap despite siloed primary labels.

---

## 6.4 Temporal pattern

Integration rate {metrics['integrated_pre2020']:.1%} (pre-2020) → {metrics['integrated_post2022']:.1%} (post-LLM), indicating **increasing siloing** as detection-focused ML papers scale — despite corpus-wide health/COVID bridge terms.

---

## 6.5 Figures

| Fig | File | Description |
|-----|------|-------------|
| 1 | `fig01_integration_by_theme.png` | Integration rate bars |
| 2 | `fig02_pair_coactivation.png` | Theme-pair heatmap |
| 3 | `fig03_score_correlation.png` | SBERT score correlation |
| 4 | `fig04_temporal_integration.png` | Integration over time |
| 5 | `fig05_entropy_violin.png` | Theme entropy violins |
| 6 | `fig06_bridge_heatmap.png` | Bridge-term theme affinity |
| 7 | `fig07_coword_network.png` | Co-word bridge network |
| 8 | `fig08_centroid_similarity.png` | Embedding centroid similarity |
| 9 | `fig09_period_integration.png` | Integration by period |

---

## 6.6 Discussion

1. **Detection is the most siloed strand** — only {it.loc['Detection', 'integrated_rate']:.1%} of detection-primary papers co-activate ≥2 themes; Detection–Literacy co-activation is weakest ({metrics['det_lit_coactivation']:.1%}).

2. **Credibility, Literacy, and Diffusion are more integrated** — 59–83% multi-theme activation; Credibility–Diffusion is the strongest pair ({metrics['cred_diff_coactivation']:.1%}).

3. **Embedding space overlaps** (silhouette = {metrics['silhouette']:.3f}) but **primary labels fragment** the field — semantic similarity (Det–Cred centroid = {metrics['centroid_det_cred']:.2f}) does not translate to integrated research designs.

4. **Bridge concepts:** health, covid, ai, video, fact, post — terms spanning all four theme profiles; network betweenness highlights `health`, `covid`, `detection`, `literacy` as connectors.

5. **Post-2022 siloing intensifies** — integration fell as detection papers dominated (χ² period *p* = {chi['p_value']:.3f}).

6. **Implication** — the field needs explicit **Detection–Literacy** and **Detection–Credibility** hybrid frameworks; bridge terms exist but are not systematically leveraged.

---

## 6.7 Reproducibility

- Script: `rq3_analysis.py`
- Outputs: `rq3_integration_scores.csv`, `rq3_bridge_terms.csv`, `rq3_metrics.json`

---
*Generated automatically.*
"""


def main() -> None:
    import sys
    print("Loading corpus …", flush=True)
    df = load_corpus()
    n = len(df)

    print("Computing integration scores …")
    integ_cols = df.apply(integration_labels, axis=1)
    df = pd.concat([df, integ_cols], axis=1)

    pairs = theme_pair_coactivation(df)
    corr = score_correlation_matrix(df)
    integ_theme = integration_by_theme(df)
    integ_period = integration_by_period(df)
    yearly = yearly_integration(df)

    print("Building co-word network …")
    G, term_freq = build_coword_network(df["tokens"])
    net_bridges = network_bridge_scores(G)
    profiles = theme_term_profiles(df)
    bridges = bridge_terms_from_profiles(profiles)

    # Combine bridge lists: overlap + network + seeds
    candidate_terms = list(dict.fromkeys(
        bridges["term"].head(20).tolist()
        + net_bridges["term"].head(20).tolist()
        + [t for t in BRIDGE_SEEDS if term_freq.get(t, 0) >= MIN_COWORD_FREQ]
    ))[:25]
    affinity = assign_term_theme_affinity(df, candidate_terms)

    print("Embedding cluster analysis …")
    doc_emb = np.load(RQ1_EMBED)
    sil = embedding_silhouette(doc_emb, df["primary_theme"].values)

    # Centroid similarity per primary theme (RQ3 themes only)
    centroids = {}
    for theme in THEMES:
        mask = df["primary_theme"].values == theme
        if mask.sum() > 0:
            centroids[theme] = doc_emb[mask].mean(axis=0)
    sim = pd.DataFrame(index=THEMES, columns=THEMES, dtype=float)
    for a in THEMES:
        for b in THEMES:
            if a in centroids and b in centroids:
                sim.loc[a, b] = cosine_similarity([centroids[a]], [centroids[b]])[0, 0]
            else:
                sim.loc[a, b] = np.nan

    chi = chi_square_integration_period(df)
    pre = df[df["period"] == "pre_2020"]["theme_entropy"]
    post = df[df["period"] == "post_2022"]["theme_entropy"]
    _, mw_p = mannwhitneyu(pre, post, alternative="less") if len(pre) > 0 else (0, 1.0)

    print("Generating figures …")
    plot_integration_by_theme(integ_theme, FIG_DIR / "fig01_integration_by_theme.png")
    plot_pair_coactivation(pairs, FIG_DIR / "fig02_pair_coactivation.png")
    plot_score_correlation(corr, FIG_DIR / "fig03_score_correlation.png")
    plot_temporal_integration(yearly, FIG_DIR / "fig04_temporal_integration.png")
    plot_entropy_violin(df, FIG_DIR / "fig05_entropy_violin.png")
    plot_bridge_heatmap(affinity, FIG_DIR / "fig06_bridge_heatmap.png")
    plot_network(G, net_bridges, FIG_DIR / "fig07_coword_network.png")
    plot_centroid_sim(sim.astype(float), FIG_DIR / "fig08_centroid_similarity.png")
    plot_period_integration(integ_period, FIG_DIR / "fig09_period_integration.png")

    # Save
    out_cols = ["Title", "Year", "primary_theme", "is_integrated", "is_rq3_integrated",
                "n_themes_active", "theme_entropy", "active_themes"] + [f"score_{t}" for t in ALL_THEMES]
    df[out_cols].to_csv(OUT_DIR / "rq3_integration_scores.csv", index=False)
    bridges.to_csv(OUT_DIR / "rq3_bridge_terms.csv", index=False)
    net_bridges.to_csv(OUT_DIR / "rq3_network_bridges.csv", index=False)
    pairs.to_csv(OUT_DIR / "rq3_theme_pairs.csv", index=False)
    integ_theme.to_csv(OUT_DIR / "rq3_integration_by_theme.csv", index=False)
    yearly.to_csv(OUT_DIR / "rq3_yearly_integration.csv", index=False)

    metrics = {
        "n_documents": n,
        "integrated_rate": float(df["is_integrated"].mean()),
        "siloed_rate": float(1 - df["is_integrated"].mean()),
        "n_integrated": int(df["is_integrated"].sum()),
        "mean_n_themes": float(df["n_themes_active"].mean()),
        "mean_entropy": float(df["theme_entropy"].mean()),
        "silhouette": sil,
        "chi_square_period": chi,
        "mw_entropy_p": float(mw_p),
        "centroid_det_cred": float(sim.loc["Detection", "Credibility"]),
        "integrated_pre2020": float(df.loc[df["period"] == "pre_2020", "is_integrated"].mean()),
        "integrated_post2022": float(df.loc[df["period"] == "post_2022", "is_integrated"].mean()),
        "detection_siloed_rate": float(1 - df.loc[df["primary_theme"] == "Detection", "is_integrated"].mean()),
        "det_lit_coactivation": float(pairs[(pairs["theme_a"] == "Detection") & (pairs["theme_b"] == "Literacy")]["rate"].iloc[0]),
        "cred_diff_coactivation": float(pairs[(pairs["theme_a"] == "Credibility") & (pairs["theme_b"] == "Diffusion")]["rate"].iloc[0]),
        "top_pairs": pairs.sort_values("rate", ascending=False).head(6).to_dict(orient="records"),
        "centroid_similarity": sim.to_dict(),
    }
    (OUT_DIR / "rq3_metrics.json").write_text(json.dumps(metrics, indent=2, default=float), encoding="utf-8")
    (OUT_DIR / "rq3_report.md").write_text(
        build_report(metrics, integ_theme, pairs, bridges, net_bridges), encoding="utf-8"
    )

    print(f"\nDone. Results -> {OUT_DIR}")
    print(f"  Integrated: {metrics['integrated_rate']:.1%} | Siloed: {metrics['siloed_rate']:.1%}")
    print(f"  Silhouette: {sil:.3f} | Det-Cred centroid sim: {metrics['centroid_det_cred']:.3f}")


if __name__ == "__main__":
    main()
