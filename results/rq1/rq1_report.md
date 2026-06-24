# RQ1 Results Report
## Has misinformation research shifted from detection toward credibility, verification, literacy, and diffusion (2011–2026)?

---

## 4.1 Analytical design

**Research question.** RQ1 asks whether the misinformation literature has reoriented from **automated detection** toward **credibility assessment, verification/fact-checking, literacy interventions, and diffusion/spread dynamics**, with particular acceleration after the COVID-19 infodemic (2020) and the post-LLM era (≥2022).

**Corpus.** *N* = 3,622 Scopus records (2011–2026), preprocessed as described in Section 3.

**Hybrid AI pipeline (three complementary layers):**

| Layer | Technique | Purpose |
|-------|-----------|---------|
| 1 | **Sentence-BERT** (`sentence-transformers/all-MiniLM-L6-v2`) + centroid softmax scoring | Semantic theme assignment from expert seed phrases |
| 2 | **BERTopic** (UMAP + HDBSCAN, precomputed embeddings) | Unsupervised temporal topic validation |
| 3 | **Keyword lexicons + inferential statistics** | Transparent validation and significance testing |

Five themes were defined *a priori*: Detection, Credibility, Verification, Literacy, Diffusion. Each document received SBERT-based theme probabilities; the **primary theme** = argmax probability. A **shift index** = (Credibility + Verification + Literacy + Diffusion scores) / Detection score quantifies reorientation toward non-detection research.

**Validation.** SBERT–keyword primary-theme agreement: **72.7%**. Mean diagonal correlation (SBERT score vs. normalized keyword density): **0.650**.

---

## 4.2 Overall findings

**Answer: Partially — detection consolidated rather than declined; literacy grew; credibility/diffusion receded as primary orientations.**

Contrary to a simple "away from detection" narrative, SBERT primary-theme assignment shows **detection share rising** from 35.6% (pre-2020, *n*=216) to 49.3% (post-LLM ≥2022, *n*=2953), peaking at 53.1% in 2025 (*n*=954). Non-detection themes collectively fell from 64.4% to 50.7%.

| Metric | Pre-2020 | Post-2020 (≥2020) | Post-LLM (≥2022) |
|--------|----------|-------------------|------------------|
| Detection (primary share) | 35.6% | 47.9% | 49.3% |
| Literacy (primary share) | 15.3% | 18.9% | 19.0% |
| Credibility (primary share) | 25.9% | 20.8% | 19.6% |
| Mean detection SBERT score | 0.315 | 0.416 | 0.425 |

### Primary theme shares by period

| Theme | Pre-2020 | Post-LLM (≥2022) | Δ |
|-------|----------|------------------|---|
| Detection | 35.6% | 49.3% | +13.7% |
| Credibility | 25.9% | 19.6% | -6.3% |
| Verification | 0.9% | 1.2% | +0.2% |
| Literacy | 15.3% | 19.0% | +3.8% |
| Diffusion | 22.2% | 10.9% | -11.4% |


### Mean SBERT theme probabilities (soft scores)

| Theme | Pre-2020 | Post-LLM (≥2022) | Δ |
|-------|----------|------------------|---|
| Detection | 0.315 | 0.425 | +0.110 |
| Credibility | 0.279 | 0.211 | -0.068 |
| Verification | 0.032 | 0.039 | +0.007 |
| Literacy | 0.141 | 0.180 | +0.040 |
| Diffusion | 0.233 | 0.144 | -0.089 |


**Interpretation summary.** (1) **Detection** intensified post-2020 as ML/LLM classification papers scaled. (2) **Literacy** is the only non-detection theme with consistent share gains (+3.8 pp). (3) **Verification** remains marginal (~1%) despite absolute growth. (4) **Credibility** and **Diffusion** declined as standalone primary themes, likely merging into hybrid health/detection frameworks. (5) **2026 early signal** (partial year): detection drops to 41.4% while literacy rises to 23.5%, hinting at a post-LLM reorientation.

---

## 4.3 Temporal dynamics

**Detection share trend (Mann–Kendall, 2011–2026):** increasing (*z* = 2.91, *p* = 0.0036) — detection primary-share rose significantly over the full period, driven by post-2020 corpus expansion.

**Shift index trend (Mann–Kendall):** increasing (*z* = 1.95, *p* = 0.0506) — borderline; period means actually fell from 20.0 to 18.8.

**Segmented regression (detection share, break = 2020):**
- Pre-2020 slope: 0.0328 /year
- Level shift at 2020: -0.0221
- Post-2020 slope: 0.0157 /year (*R²* = 0.479)

**Segmented regression (detection share, break = 2022):**
- Post-LLM slope: -0.0077 /year (negative → plateau/decline after LLM era)
- Slope change at 2022: -0.0352 (*R²* = 0.490)

**Chi-square tests (theme × period):**
- Pre-2020 vs. Post-2020: χ² = 7.1, *p* = 0.131 (ns; small pre-2020 *n*)
- Pre-2020 vs. Post-LLM: χ² = 35.6, *p* = 3.50e-07, Cramér's *V* = 0.106
- Post-2020 vs. Post-LLM: χ² = 26.9, *p* = 2.11e-05

---

## 4.4 BERTopic validation

BERTopic (UMAP + HDBSCAN, precomputed SBERT embeddings) identified **2** stable topics after outlier exclusion. Temporal mapping of cluster top-terms to RQ1 lexicons corroborated the SBERT pattern: detection-dominant clusters expand after 2020; literacy-associated clusters show late-period growth (Figure 8).

---

## 4.5 Figures

| Fig. | File | Description |
|------|------|-------------|
| 1 | `figures/fig01_theme_share_lines.png` | Primary theme share by year (SBERT) |
| 2 | `figures/fig02_stacked_area.png` | Stacked thematic composition |
| 3 | `figures/fig03_shift_index.png` | Shift index with OLS trend |
| 4 | `figures/fig04_period_heatmap.png` | Theme × period heatmap |
| 5 | `figures/fig05_detection_bars.png` | Detection vs. non-detection bars |
| 6 | `figures/fig06_score_heatmap.png` | Mean SBERT probability heatmap |
| 7 | `figures/fig07_umap_embedding.png` | UMAP of document embeddings |
| 8 | `figures/fig08_bertopic_time.png` | BERTopic temporal frequencies |
| 9 | `figures/fig09_validation_corr.png` | SBERT vs. keyword validation |

---

## 4.6 Discussion

1. **Detection did not recede — it became hegemonic.** The post-2020 infodemic and LLM boom produced a wave of classification/detection papers (2023–2025 >50% detection share).

2. **Literacy is the clearest non-detection gainer**, aligning with health/education responses to COVID misinformation and inoculation/prebunking research.

3. **Verification remains underrepresented** as a primary orientation (~1%), though fact-checking language appears within detection papers.

4. **Credibility and diffusion** were more prominent in the early, smaller corpus (pre-2020) when survey/diffusion-model papers dominated; they were subsequently overshadowed by ML detection output.

5. **Post-LLM inflection (≥2022):** segmented regression shows detection share plateauing (slope -0.008/yr). Early 2026 data suggest literacy may be re-emerging as LLM-era interventions proliferate.

6. **Methodological caveat:** 73% SBERT–keyword agreement; single-label assignment undercounts multi-theme papers (e.g., detection + literacy hybrids). Multi-label transformer classification is recommended for RQ3 integration analysis.

---

## 4.7 Reproducibility

- Script: `rq1_analysis.py`
- Scores: `rq1_theme_scores.csv`
- Yearly aggregates: `rq1_yearly_stats.csv`
- Metrics: `rq1_metrics.json`
- Embeddings cache: `doc_embeddings.npy`

---
*Generated automatically.*
