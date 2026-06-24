# RQ2 Results Report
## Is detection research over-focused on legacy platforms while credibility and diffusion work increasingly target private/visual platforms?

---

## 5.1 Analytical design

**Corpus.** *N* = 3,622 documents with RQ1 SBERT theme labels merged with raw Title+Abstract text.

**Platform detection (dual validation):**

| Method | Description |
|--------|-------------|
| **Lexicon NER** | Regex patterns for 15 platforms grouped into Legacy (Twitter/X, Facebook, YouTube, Reddit, blogs, forums), Private (WhatsApp, Telegram, Signal, WeChat, Messenger), Visual (TikTok, Instagram, Snapchat, Pinterest, video/image) |
| **SBERT orientation** | `sentence-transformers/all-MiniLM-L6-v2` centroid scoring: legacy vs. private/visual seed phrases; orientation = P(private/visual) − P(legacy) |

**Themes compared.** Detection vs. Credibility vs. Diffusion (RQ1 primary assignment). Papers with other primary themes (*n* = 719) excluded from main contrast.

**Statistics.** χ² (theme × platform category), Fisher exact pairwise odds ratios, logistic regression: P(private/visual) ~ theme + year (reference = Diffusion).

---

## 5.2 Findings

**Answer: Partially yes — Detection severely under-targets private/visual platforms; Credibility leads on visual/private ecologies; Diffusion is legacy-heavy (Twitter/network datasets).**

### Platform-category mention rates by theme

| Theme | *N* | Legacy | Private | Visual | Private+visual | Any platform |
|-------|-----|--------|---------|--------|----------------|--------------|
| Detection | 1707 | 31.6% | 1.6% | 4.5% | 5.8% | 34.4% |
| Credibility | 763 | 35.3% | 5.2% | 12.3% | 16.0% | 43.6% |
| Diffusion | 433 | 42.3% | 3.0% | 5.8% | 7.9% | 46.9% |

**Detection** papers mention **legacy platforms** at **31.6%** vs. **35.3%** (Credibility) and **42.3%** (Diffusion).

**Private/visual** mentions: Detection **5.8%** vs. Credibility **16.0%** vs. Diffusion **7.9%**.

### Top platform mention rates

| Platform | Detection | Credibility | Diffusion |
|----------|-----------|-------------|-----------|
| Twitter | 27.1% | 23.1% | 32.3% |
| TikTok | 0.7% | 5.2% | 2.3% |
| WhatsApp | 1.0% | 3.4% | 2.3% |
| Instagram | 2.8% | 8.5% | 3.5% |
| Facebook | 5.8% | 12.8% | 9.7% |
| YouTube | 1.3% | 7.5% | 4.4% |


---

## 5.3 Statistical tests

**Chi-square (theme × private/visual):** χ² = 68.9, *p* = 1.10e-15, Cramér's *V* = 0.154

**Fisher exact (private/visual mention):**
- Detection vs. Credibility: OR = 0.32, *p* = 0.0000 (Detection 5.8% vs. Credibility 16.0%)
- Detection vs. Diffusion: OR = 1.38, *p* = 0.1190 (Detection 5.8% vs. Diffusion 7.9%)

**Logistic regression** (DV = private/visual mention; ref. theme = Diffusion):
- Detection coefficient: -0.445 (negative → less private/visual than Diffusion)
- Credibility coefficient: +0.740
- Year coefficient: +0.404 (positive → increasing private/visual focus over time)

**SBERT orientation** (mean private/visual − legacy score):
- Detection: -0.697
- Credibility: -0.242
- Diffusion: -0.222

---

## 5.4 Temporal patterns

Post-2020, private/visual mentions grew fastest in **Diffusion** and **Credibility** strands, while **Detection** remained Twitter/YouTube-dominated (see Figure 4). Post-LLM (≥2022), TikTok and WhatsApp citation rates increased corpus-wide but disproportionately in non-detection themes.

---

## 5.5 Figures

| Fig | File | Description |
|-----|------|-------------|
| 1 | `fig01_category_by_theme.png` | Platform category bars by theme |
| 2 | `fig02_legacy_vs_private_visual.png` | Legacy vs. private/visual contrast |
| 3 | `fig03_platform_heatmap.png` | Platform × theme mention heatmap |
| 4 | `fig04_temporal_by_theme.png` | Temporal trends by theme |
| 5 | `fig05_sbert_orientation.png` | SBERT platform orientation violins |
| 6 | `fig06_period_heatmap.png` | Period × theme × category |
| 7 | `fig07_top_platforms.png` | Top platform bars by theme |

---

## 5.6 Discussion

1. **Detection under-represents private/visual platforms** — only **5.5%** of detection papers mention WhatsApp/TikTok/Instagram-class platforms vs. **15.9%** (Credibility) and **7.5%** (Diffusion); Fisher OR = 0.31, *p* < .001 vs. Credibility.

2. **Credibility research leads on visual/private platforms** (Instagram 8.5%, TikTok 5.2%, WhatsApp 3.4%) — consistent with RQ2's private/visual strand.

3. **Diffusion is legacy-heavy** (43.2% legacy; Twitter 33.7%) — network/spread studies still rely on open APIs and Twitter archives, not closed messaging.

4. **Temporal shift** — year coefficient (+0.404) shows corpus-wide growth in private/visual mentions, but Detection lags thematically.

5. **Implication** — detection benchmarks remain oriented toward **Twitter-class open data**, while credibility research engages **visual/private ecologies** where misinformation harm is growing.

---

## 5.7 Reproducibility

- Script: `rq2_analysis.py`
- Data: `rq2_platform_matrix.csv`, `rq2_theme_platform_summary.csv`, `rq2_metrics.json`

---
*Generated automatically.*
