# Data Preprocessing — Methodology Report

## 3.1 Corpus acquisition and inclusion criteria

Records were retrieved from **Scopus** on 23 May 2026 using a TITLE-ABS-KEY Boolean query combining *misinformation* (and related terms) with *social media* constraints (see `data_information.xlsx`). The export comprised **N = 3645** English-language documents spanning **2011–2026**.

**Inclusion criteria:** documents with non-empty **Title** and **Abstract** fields.

**Exclusion criteria applied sequentially:**
1. Missing or empty title and/or abstract: **0** records removed.
2. Abstracts shorter than 50 characters (placeholders or non-informative entries): **23** records removed.
3. Documents yielding zero content tokens after preprocessing: **0** records removed.

**Final analytical corpus:** **N = 3622** documents (**99.37%** retention).

| Stage | *N* |
|-------|-----|
| Scopus export | 3645 |
| After title/abstract filter | 3645 |
| After minimum abstract length filter | 3622 |
| Final (post tokenization) | 3622 |

## 3.2 Text fields and temporal stratification

For each retained document, **Title** and **Abstract** were concatenated to form a single text unit, following standard abstract-based bibliometric text-mining practice (title supplies topical anchor; abstract carries substantive content).

| Period | *N* | Rationale |
|--------|-----|-----------|
| Full corpus (2011–2026) | 3622 | RQ1 baseline trend |
| Pre-2020 | 216 | Pre-COVID baseline |
| Post-2020 (≥2020) | 3406 | Pandemic infodemic surge |
| Post-2022 (≥2022) | 2953 | Post-LLM era (ChatGPT, Nov 2022) |

### Annual document distribution

| Year | *N* |
|------|-----|
| 2011 | 5 |
| 2012 | 1 |
| 2013 | 7 |
| 2014 | 8 |
| 2015 | 14 |
| 2016 | 11 |
| 2017 | 31 |
| 2018 | 52 |
| 2019 | 87 |
| 2020 | 158 |
| 2021 | 295 |
| 2022 | 414 |
| 2023 | 511 |
| 2024 | 627 |
| 2025 | 954 |
| 2026 | 447 |

### Document types

| Document type | *N* |
|---------------|-----|
| Article | 1808 |
| Conference paper | 1386 |
| Book chapter | 172 |
| Review | 169 |
| Conference review | 87 |

## 3.3 Preprocessing pipeline

A reproducible Python pipeline (`preprocess.py`) implemented the following steps in order:

1. **Unicode normalization** (NFKC) and replacement of corrupted encoding artifacts common in Scopus exports.
2. **Lowercasing** of all text.
3. **Noise removal:** HTML tags, URLs, and email addresses deleted via regular expressions.
4. **Character filtering:** non-alphabetic characters removed; only alphabetic tokens retained.
5. **Tokenization:** NLTK Punkt tokenizer (`word_tokenize`).
6. **Lemmatization:** spaCy `en_core_web_sm` pipeline (NER and dependency parser disabled for efficiency).
7. **Stopword filtering:**
   - NLTK English stopword list (*n* = 198);
   - Custom domain lexicon (*n* = 285) removing (a) Scopus query anchor terms (*misinformation*, *disinformation*, *fake news*, etc.), (b) social-media query terms (*social*, *media*, *platform*, etc.), and (c) generic academic boilerplate (*study*, *research*, *method*, *results*, etc.) to surface substantive thematic vocabulary for RQ1–RQ3.
   - Combined unique stopwords: **482**.
8. **Token length filter:** tokens with fewer than 2 characters discarded.
9. **Output:** space-delimited lemma sequences stored in `tokens`; `token_count` recorded per document.

This pipeline aligns with contemporary text-mining practice: lemmatization over stemming for interpretable topic models; domain-specific stopword curation for query-biased corpora; and joint title–abstract representation.

## 3.4 Corpus statistics (post-preprocessing)

| Metric | Value |
|--------|-------|
| Total tokens | 363,178 |
| Mean tokens per document | 100.27 (SD = 42.81) |
| Median tokens per document | 93 |
| IQR | 73 – 118 |
| Range | 15 – 791 |
| Unique lemmas (vocabulary) | 16,142 |
| Type–token ratio (TTR) | 0.0444 |
| Hapax legomena | 6,630 (41.1% of types) |
| Mean abstract length (chars, cleaned) | 1483.3 (SD = 559.9) |

**Most frequent content terms (top 15):** detection (4402), health (3726), covid (2400), literacy (1784), identify (1753), learning (1744), feature (1704), detect (1491), accuracy (1443), twitter (1332), post (1319), credibility (1303), language (1285), relate (1257), text (1223).

## 3.5 Software environment

- Python 3.11
- pandas 3.0, NLTK 3.9 (Punkt, stopwords)
- spaCy 3.8 (`en_core_web_sm`)

All parameters, stopword lists, and exclusion counts are serialized in `preprocessing_metrics.json` for auditability.

## 3.6 Analytical readiness for research questions

| RQ | Preprocessing support |
|----|------------------------|
| **RQ1** (detection → credibility/verification/literacy/diffusion shift) | Temporal strata (pre/post-2020, post-2022); lemmatized tokens ready for dictionary matching or topic modeling |
| **RQ2** (platform focus by theme) | Platform terms (*tiktok*, *whatsapp*, *telegram*, etc.) deliberately retained in domain lexicon exclusion list only for query anchors—not platform names—enabling co-occurrence analysis by sub-corpus |
| **RQ3** (integration vs. siloing) | Shared vocabulary space (16,142 lemmas) supports co-word networks, bridge-term identification, and cross-theme clustering |

---
*Generated automatically by `preprocess.py`.*
