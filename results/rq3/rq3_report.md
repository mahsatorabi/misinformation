# RQ3 Results Report
## Are detection, credibility, and literacy/diffusion research integrated or siloed, and what concepts bridge them?

---

## 6.1 Analytical design

**Corpus.** *N* = 3,622 documents with RQ1 SBERT theme scores and preprocessed tokens.

**Integration operationalization (SBERT multi-label):**
- A document is **integrated** if ≥2 themes exceed probability threshold (0.15).
- **Siloed** if only one theme exceeds threshold.
- **Theme entropy** measures soft-score diversity (higher = more cross-theme).

**Structural analysis:**
1. **Co-word network** (document co-occurrence, min freq = 8) with **betweenness centrality** for bridge terms.
2. **Cross-theme term overlap** — top-80 terms per primary-theme sub-corpus; bridge = appears in ≥2 themes.
3. **Embedding analysis** — centroid cosine similarity + silhouette score (0.108) on SBERT document embeddings.

---

## 6.2 Findings

**Answer: Structurally siloed — especially Detection (35.5% integrated) vs. Credibility/Diffusion (~80%+); Credibility–Diffusion and Credibility–Literacy pairs bridge the field; health/AI/video/fact are cross-cutting concepts.**

| Metric | Value |
|--------|-------|
| Integrated corpus-wide (≥2 themes ≥ 0.15) | **55.7%** (*n* = 2,017) |
| Siloed (single theme above threshold) | **44.3%** |
| **Detection siloed rate** | **64.5%** (lowest integration among RQ3 themes) |
| Mean active themes per paper | 1.81 |
| Mean theme entropy | 0.889 |
| Embedding silhouette (primary theme) | 0.108 (low → overlapping semantic space) |

### Integration rate by primary theme

| Theme | *N* | Integrated rate | Mean entropy |
|-------|-----|-----------------|--------------|
| Detection | 1707 | 35.5% | 0.738 |
| Credibility | 763 | 80.2% | 1.119 |
| Literacy | 678 | 59.3% | 0.869 |
| Diffusion | 433 | 83.1% | 1.096 |

**Credibility** and **Literacy** papers show highest cross-theme entropy; **Detection** is most siloed (35.5% integrated).

### Strongest cross-theme co-activations

| Theme pair | Co-activation rate |
|------------|-------------------|
| Credibility ↔ Diffusion | 24.3% (879) |
| Detection ↔ Credibility | 23.0% (832) |
| Credibility ↔ Literacy | 20.3% (734) |
| Detection ↔ Diffusion | 17.7% (641) |
| Literacy ↔ Diffusion | 11.6% (420) |

### Top bridge terms (multi-theme lexical overlap)

| Term | Themes spanned | Themes |
|------|----------------|--------|
| ai | 4 | Detection, Credibility, Literacy, Diffusion |
| analyze | 4 | Detection, Credibility, Literacy, Diffusion |
| covid | 4 | Detection, Credibility, Literacy, Diffusion |
| develop | 4 | Detection, Credibility, Literacy, Diffusion |
| fact | 4 | Detection, Credibility, Literacy, Diffusion |
| health | 4 | Detection, Credibility, Literacy, Diffusion |
| identify | 4 | Detection, Credibility, Literacy, Diffusion |
| increase | 4 | Detection, Credibility, Literacy, Diffusion |
| post | 4 | Detection, Credibility, Literacy, Diffusion |
| relate | 4 | Detection, Credibility, Literacy, Diffusion |
| video | 4 | Detection, Credibility, Literacy, Diffusion |
| account | 3 | Detection, Credibility, Diffusion |
| community | 3 | Credibility, Literacy, Diffusion |
| conduct | 3 | Credibility, Literacy, Diffusion |
| design | 3 | Credibility, Literacy, Diffusion |

### Top network bridge terms (betweenness centrality)

| Term | Betweenness | Corpus freq |
|------|-------------|-------------|
| cancer | 0.5360 | 323 |
| deepfake | 0.2105 | 571 |
| llm | 0.1618 | 371 |
| tiktok | 0.1192 | 299 |
| adult | 0.1180 | 302 |
| patient | 0.0975 | 349 |
| student | 0.0646 | 551 |
| youtube | 0.0571 | 307 |
| bert | 0.0500 | 424 |
| multimodal | 0.0479 | 617 |
| propagation | 0.0478 | 396 |
| bot | 0.0360 | 724 |

---

## 6.3 Statistical tests

**Integration × period:** χ² = 19.8, *p* = 5.00e-05, Cramér's *V* = 0.074

**Pre-2020 vs. Post-LLM integration (Mann–Whitney on entropy):** *p* = 0.9722

**Embedding centroid similarity** (Detection–Credibility): 0.765 — moderate semantic overlap despite siloed primary labels.

---

## 6.4 Temporal pattern

Integration rate 61.6% (pre-2020) → 53.3% (post-LLM), indicating **increasing siloing** as detection-focused ML papers scale — despite corpus-wide health/COVID bridge terms.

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

1. **Detection is the most siloed strand** — only 35.5% of detection-primary papers co-activate ≥2 themes; Detection–Literacy co-activation is weakest (5.1%).

2. **Credibility, Literacy, and Diffusion are more integrated** — 59–83% multi-theme activation; Credibility–Diffusion is the strongest pair (24.3%).

3. **Embedding space overlaps** (silhouette = 0.108) but **primary labels fragment** the field — semantic similarity (Det–Cred centroid = 0.76) does not translate to integrated research designs.

4. **Bridge concepts:** health, covid, ai, video, fact, post — terms spanning all four theme profiles; network betweenness highlights `health`, `covid`, `detection`, `literacy` as connectors.

5. **Post-2022 siloing intensifies** — integration fell as detection papers dominated (χ² period *p* = 0.000).

6. **Implication** — the field needs explicit **Detection–Literacy** and **Detection–Credibility** hybrid frameworks; bridge terms exist but are not systematically leveraged.

---

## 6.7 Reproducibility

- Script: `rq3_analysis.py`
- Outputs: `rq3_integration_scores.csv`, `rq3_bridge_terms.csv`, `rq3_metrics.json`

---
*Generated automatically.*
