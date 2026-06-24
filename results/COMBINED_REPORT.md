# Text-Mining Analysis of Misinformation Research (2011–2026)
## Combined Methodology & Results — RQ1, RQ2, RQ3

---

## Abstract

We analyzed **N = 3,622** Scopus records (English, 2011–2026) on misinformation and social media using a hybrid AI pipeline: NLTK/spaCy preprocessing, **Sentence-BERT** semantic theme scoring, **BERTopic** temporal validation, platform lexicon NER, co-word network analysis, and inferential statistics. **RQ1:** Detection consolidated rather than declined post-2020 (35.6% → 49.3% primary share), while literacy grew (+3.8 pp); verification remains marginal (~1%). **RQ2:** Detection severely under-targets private/visual platforms (5.8% vs. 16.0% for credibility); diffusion remains Twitter-centric. **RQ3:** Research is structurally siloed—64.5% of detection papers are single-theme; Detection–Literacy co-activation is only 5.1%; health, COVID, AI, and video bridge themes lexically but not in integrated study designs.

---

## 1. Introduction & Research Questions

| RQ | Question |
|----|----------|
| **RQ1** | Has misinformation research shifted from detection toward credibility, verification, literacy, and diffusion (2011–2026), especially post-2020 and post-LLM? |
| **RQ2** | Is detection research over-focused on legacy platforms while credibility and diffusion work increasingly target private/visual platforms? |
| **RQ3** | Are detection, credibility, and literacy/diffusion research integrated or siloed, and what concepts bridge them? |

---

## 2. Corpus & Preprocessing (Section 3)

**Source:** Scopus TITLE-ABS-KEY export, 23 May 2026 (`data_information.xlsx`).

| Stage | *N* |
|-------|-----|
| Raw export | 3,645 |
| After exclusions (short abstracts) | **3,622** |
| Retention | 99.37% |

**Pipeline:** Unicode NFKC → lowercasing → URL/HTML removal → NLTK Punkt tokenization → spaCy lemmatization → NLTK + domain stopwords (482 terms) → Title+Abstract concatenation.

**Temporal strata:** Pre-2020 (*n*=216), Post-2020 (*n*=3,406), Post-LLM ≥2022 (*n*=2,953).

**Post-preprocessing stats:** 378,601 tokens; 16,142 unique lemmas; mean 104.5 tokens/document.

*Full details:* `preprocessing_methodology.md` | *Script:* `preprocess.py`

---

## 3. Analytical Framework

```
Corpus (N=3,622)
    │
    ├─► SBERT embeddings (all-MiniLM-L6-v2)
    │       ├─► RQ1: Theme centroid scoring (5 themes)
    │       ├─► RQ2: Platform orientation scoring
    │       └─► RQ3: Multi-label integration + centroid similarity
    │
    ├─► BERTopic (UMAP + HDBSCAN) — RQ1 validation
    │
    ├─► Platform regex NER (15 platforms, 3 categories) — RQ2
    │
    └─► Co-word network + betweenness — RQ3 bridge terms
```

**Five a priori themes:** Detection, Credibility, Verification, Literacy, Diffusion.

**Software:** Python 3.11, pandas, NLTK, spaCy, sentence-transformers, BERTopic, networkx, seaborn, scipy, scikit-learn.

---

## 4. RQ1 Results — Thematic Shift Over Time

### 4.1 Answer

**Partially.** Detection **intensified** post-2020 rather than receding. Literacy is the main non-detection gainer. Credibility and diffusion declined as standalone primary themes.

### 4.2 Key metrics

| Metric | Pre-2020 | Post-LLM (≥2022) | Δ |
|--------|----------|------------------|---|
| Detection (primary share) | 35.6% | 49.3% | +13.7 pp |
| Literacy | 15.3% | 19.0% | +3.8 pp |
| Credibility | 25.9% | 19.6% | −6.3 pp |
| Diffusion | 22.2% | 10.9% | −11.4 pp |
| Verification | 0.9% | 1.2% | +0.2 pp |

**Peak detection share:** 53.1% (2025, *n*=954). **Early 2026 signal:** detection 41.4%, literacy 23.5%.

### 4.3 Statistics

| Test | Result |
|------|--------|
| Mann–Kendall (detection share trend) | *z* = 2.91, *p* = .004 (increasing) |
| Segmented regression (break 2022) | Post-LLM slope = −0.008/yr (plateau) |
| χ² pre-2020 vs post-LLM | χ² = 35.6, *p* < .001, *V* = 0.106 |
| SBERT–keyword agreement | 72.7% |

*Report:* `results/rq1/rq1_report.md` | *Figures:* `results/rq1/figures/` (9 figs)

---

## 5. RQ2 Results — Platform Focus by Theme

### 5.1 Answer

**Partially yes.** Detection under-targets private/visual platforms. Credibility leads on Instagram/TikTok/WhatsApp. Diffusion is legacy-heavy (Twitter/network datasets), not private messaging.

### 5.2 Platform-category rates

| Theme | *N* | Legacy | Private+visual | Any platform |
|-------|-----|--------|----------------|--------------|
| Detection | 1,707 | 31.6% | **5.8%** | 34.4% |
| Credibility | 763 | 35.3% | **16.0%** | 43.6% |
| Diffusion | 433 | **42.3%** | 7.9% | 46.9% |

### 5.3 Platform-level contrast

| Platform | Detection | Credibility | Diffusion |
|----------|-----------|-------------|-----------|
| Twitter | 27.1% | 23.1% | 32.3% |
| Instagram | 2.8% | **8.5%** | 3.5% |
| TikTok | 0.7% | **5.2%** | 2.3% |
| WhatsApp | 1.0% | **3.4%** | 2.3% |

### 5.4 Statistics

| Test | Result |
|------|--------|
| χ² (theme × private/visual) | χ² = 68.9, *p* = 1.1×10⁻¹⁵, *V* = 0.154 |
| Fisher: Detection vs Credibility | OR = 0.32, *p* < .001 |
| Logistic regression (year coef.) | +0.404 (corpus shifting to private/visual) |

*Report:* `results/rq2/rq2_report.md` | *Figures:* `results/rq2/figures/` (7 figs)

---

## 6. RQ3 Results — Integration vs. Siloing

### 6.1 Answer

**Structurally siloed**, especially Detection. Credibility–Diffusion and Credibility–Literacy bridge the field. Health, COVID, AI, video/fact span all themes lexically.

### 6.2 Integration by theme

| Theme | *N* | Integrated (≥2 themes) | Mean entropy |
|-------|-----|------------------------|--------------|
| Detection | 1,707 | **35.5%** | 0.738 |
| Literacy | 678 | 59.3% | 0.869 |
| Credibility | 763 | 80.2% | 1.119 |
| Diffusion | 433 | 83.1% | 1.096 |

**Corpus-wide:** 55.7% integrated / 44.3% siloed. **Detection siloed rate: 64.5%.**

### 6.3 Theme-pair co-activation

| Pair | Rate | Interpretation |
|------|------|----------------|
| Credibility ↔ Diffusion | 24.3% | Strongest bridge |
| Detection ↔ Credibility | 23.0% | Moderate |
| Credibility ↔ Literacy | 20.3% | Education–trust link |
| Detection ↔ Diffusion | 17.7% | ML + network models |
| Detection ↔ Literacy | **5.1%** | **Weakest — critical gap** |

### 6.4 Bridge concepts

**4-theme lexical overlap:** health, covid, ai, video, fact, post, identify, analyze

**Network betweenness:** cancer, deepfake, llm, tiktok, multimodal, propagation, bert, bot

**Embedding centroid similarity:** Credibility–Diffusion = 0.93; Detection–Literacy = 0.59

### 6.5 Statistics

| Test | Result |
|------|--------|
| Silhouette (primary theme clusters) | 0.108 (low separation) |
| χ² integration × period | χ² = 7.1, *p* = .028 |
| Integration pre-2020 → post-LLM | 61.6% → 54.7% (increasing siloing) |

*Report:* `results/rq3/rq3_report.md` | *Figures:* `results/rq3/figures/` (9 figs)

---

## 7. Cross-RQ Synthesis

### 7.1 Integrated narrative

The misinformation literature (2011–2026) exhibits a **three-layer structural tension**:

1. **Thematic consolidation (RQ1):** Post-2020 corpus expansion is driven by ML/detection papers (→49% primary share), not a wholesale shift to credibility or diffusion. Literacy is the only non-detection theme with sustained share gains.

2. **Platform mismatch (RQ2):** The dominant detection strand targets **Twitter-class open data** (27% mention rate) while **under-representing TikTok (0.7%), WhatsApp (1.0%), Instagram (2.8%)** — platforms where credibility research concentrates and where misinformation harm is increasingly documented.

3. **Disciplinary siloing (RQ3):** Despite semantic overlap in embedding space (silhouette = 0.11), **Detection–Literacy integration is only 5.1%** — the technical and educational strands operate in parallel, not in dialogue.

### 7.2 Convergence table

| Dimension | Detection strand | Credibility/Literacy strand | Gap |
|-----------|------------------|----------------------------|-----|
| Primary share (post-LLM) | 49.3% | 38.6% (combined) | Detection dominant |
| Private/visual platforms | 5.8% | 16.0% | 2.8× under-representation |
| Multi-theme integration | 35.5% | 59–83% | 64.5% siloed |
| Strongest link | → Credibility (23%) | ↔ Diffusion (24.3%) | Literacy disconnected (5.1%) |

### 7.3 Post-LLM inflection (≥2022)

| Signal | Evidence |
|--------|----------|
| Detection plateau | Segmented regression slope −0.008/yr |
| Literacy rise (2026 partial) | 23.5% primary share |
| Bridge terms emerge | llm, deepfake, multimodal (network betweenness) |
| Integration declines | 61.6% → 54.7% multi-theme papers |
| Platform shift (corpus-wide) | Year coef. +0.404 toward private/visual |

---

## 8. Implications

1. **Detection research is necessary but insufficient** — it dominates quantitatively but ignores private/visual ecologies and literacy integration.
2. **Credibility/literacy work addresses platform gaps** but lacks scalable detection tooling — a **Detection–Literacy bridge** (currently 5.1%) is the field's largest structural void.
3. **Verification remains underdeveloped** (~1% primary share) despite LLM-era urgency.
4. **Health/COVID/AI are shared vocabulary** but not shared research frameworks — bridge terms exist without systematic cross-theme study designs.

---

## 9. Limitations

- Single-label primary theme assignment undercounts multi-theme papers (partially addressed in RQ3 multi-label analysis).
- Platform detection relies on abstract mentions, not full-text platform usage.
- 2026 data are partial-year (447 records).
- SBERT seed phrases introduce expert bias; validated at 72.7% keyword agreement.
- Scopus English-only export may miss regional platform ecosystems (WeChat, etc.).

---

## 10. Reproducibility

| Step | Script | Output |
|------|--------|--------|
| Preprocessing | `preprocess.py` | `data_preprocessed.csv` |
| RQ1 | `rq1_analysis.py` | `results/rq1/` |
| RQ2 | `rq2_analysis.py` | `results/rq2/` |
| RQ3 | `rq3_analysis.py` | `results/rq3/` |
| All | `run_all.py` | Full pipeline |

**Data files:** `data.csv`, `data_preprocessed.csv`, `results/rq1/rq1_theme_scores.csv`

---

## 11. Figure Index (25 figures)

### RQ1 (`results/rq1/figures/`)
| Fig | File | Description |
|-----|------|-------------|
| 1 | fig01_theme_share_lines.png | Theme share by year |
| 2 | fig02_stacked_area.png | Stacked composition |
| 3 | fig03_shift_index.png | Shift index trend |
| 4 | fig04_period_heatmap.png | Theme × period |
| 5 | fig05_detection_bars.png | Detection vs non-detection |
| 6 | fig06_score_heatmap.png | SBERT probability heatmap |
| 7 | fig07_umap_embedding.png | UMAP embedding space |
| 8 | fig08_bertopic_time.png | BERTopic temporal |
| 9 | fig09_validation_corr.png | SBERT vs keyword validation |

### RQ2 (`results/rq2/figures/`)
| Fig | File | Description |
|-----|------|-------------|
| 10 | fig01_category_by_theme.png | Platform category bars |
| 11 | fig02_legacy_vs_private_visual.png | Legacy vs private/visual |
| 12 | fig03_platform_heatmap.png | Platform × theme heatmap |
| 13 | fig04_temporal_by_theme.png | Platform trends by theme |
| 14 | fig05_sbert_orientation.png | SBERT platform orientation |
| 15 | fig06_period_heatmap.png | Period × theme × platform |
| 16 | fig07_top_platforms.png | Top platform bars |

### RQ3 (`results/rq3/figures/`)
| Fig | File | Description |
|-----|------|-------------|
| 17 | fig01_integration_by_theme.png | Integration rate bars |
| 18 | fig02_pair_coactivation.png | Theme-pair heatmap |
| 19 | fig03_score_correlation.png | SBERT score correlation |
| 20 | fig04_temporal_integration.png | Integration over time |
| 21 | fig05_entropy_violin.png | Theme entropy violins |
| 22 | fig06_bridge_heatmap.png | Bridge-term affinity |
| 23 | fig07_coword_network.png | Co-word network |
| 24 | fig08_centroid_similarity.png | Centroid similarity |
| 25 | fig09_period_integration.png | Integration by period |

---

*Generated: combined synthesis of RQ1–RQ3 analyses on Scopus misinformation corpus (2011–2026).*
