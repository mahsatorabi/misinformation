"""
Text preprocessing pipeline for Scopus misinformation corpus (RQ1–RQ3).
Produces cleaned corpus + methodology metrics for journal reporting.
"""

from __future__ import annotations

import json
import re
import unicodedata
from collections import Counter
from pathlib import Path

import nltk
import pandas as pd
import spacy
from nltk.corpus import stopwords
from nltk.tokenize import word_tokenize

# ---------------------------------------------------------------------------
# Paths
# ---------------------------------------------------------------------------
ROOT = Path(__file__).resolve().parent
RAW_CSV = ROOT / "data.csv"
OUT_CSV = ROOT / "data_preprocessed.csv"
METRICS_JSON = ROOT / "preprocessing_metrics.json"
METRICS_MD = ROOT / "preprocessing_methodology.md"

# ---------------------------------------------------------------------------
# NLTK resources
# ---------------------------------------------------------------------------
for resource in ("punkt", "punkt_tab", "stopwords", "wordnet", "omw-1.4"):
    try:
        nltk.data.find(
            f"tokenizers/{resource}" if "punkt" in resource else f"corpora/{resource}"
        )
    except LookupError:
        nltk.download(resource, quiet=True)

# ---------------------------------------------------------------------------
# Domain / topic stopwords (misinformation retrieval + generic research noise)
# ---------------------------------------------------------------------------
DOMAIN_STOPWORDS = {
    # core query / topic terms
    "misinformation", "disinformation", "malinformation", "misinform",
    "disinform", "fake", "news", "fakenews", "false", "information",
    "misleading", "deceptive", "deception", "rumor", "rumour", "rumors",
    "rumours", "hoax", "hoaxes", "propaganda", "conspiracy", "conspiracies",
    "unverified", "inaccurate", "inaccuracy", "fabricated", "fabrication",
    "counterfeit", "counterfactual", "posttruth", "post-truth",
    # social media (Scopus query anchor)
    "social", "media", "online", "internet", "digital", "platform",
    "platforms", "network", "networks", "web", "cyber",
    # generic research / paper language
    "study", "studies", "research", "paper", "article", "analysis",
    "analyses", "review", "reviews", "survey", "surveys", "literature",
    "finding", "findings", "result", "results", "method", "methods",
    "methodology", "approach", "approaches", "framework", "model", "models",
    "data", "dataset", "datasets", "work", "works", "present", "propose",
    "proposed", "show", "shows", "shown", "demonstrate", "demonstrates",
    "investigate", "investigates", "investigated", "investigation",
    "examine", "examines", "examined", "explore", "explores", "explored",
    "discuss", "discusses", "discussed", "highlight", "highlights",
    "address", "addresses", "addressed", "aim", "aims", "aimed",
    "focus", "focuses", "focused", "provide", "provides", "provided",
    "based", "using", "use", "used", "uses", "within", "across", "among",
    "via", "well", "also", "however", "therefore", "thus", "overall",
    "significant", "significantly", "important", "role", "issue", "issues",
    "challenge", "challenges", "impact", "impacts", "effect", "effects",
    "context", "perspective", "perspectives", "implication", "implications",
    "contribution", "contributions", "field", "area", "areas", "domain",
    "related", "regarding", "concerning", "particular", "recent", "current",
    "new", "novel", "emerging", "increasing", "increasingly", "growing",
    "year", "years", "time", "period", "during", "since", "today",
    "world", "global", "public", "society", "societal", "people",
    "user", "users", "individual", "individuals", "human", "humans",
    "one", "two", "three", "first", "second", "third", "many", "several",
    "various", "different", "different", "including", "include", "includes",
    "included", "especially", "particularly", "mainly", "primarily",
    "need", "needs", "needed", "require", "requires", "required",
    "help", "helps", "helped", "make", "makes", "made", "become", "becomes",
    "way", "ways", "level", "levels", "type", "types", "case", "cases",
    "example", "examples", "number", "numbers", "high", "low", "large",
    "small", "major", "key", "main", "general", "specific", "common",
    "potential", "possible", "likely", "ability", "process", "processes",
    "system", "systems", "tool", "tools", "technique", "techniques",
    "strategy", "strategies", "solution", "solutions", "problem", "problems",
    "question", "questions", "answer", "answers", "understand", "understanding",
    "knowledge", "awareness", "behavior", "behaviour", "behaviors", "behaviours",
    "response", "responses", "action", "actions", "policy", "policies",
    "management", "communication", "spread", "sharing", "share", "shared",
    "content", "message", "messages", "source", "sources", "channel",
    "channels", "environment", "space", "spaces",
    # spaCy lemma forms of query/boilerplate terms (applied after lemmatization)
    "medium", "datum", "base", "author",
}

NLTK_STOP = set(stopwords.words("english"))
ALL_STOPWORDS = NLTK_STOP | DOMAIN_STOPWORDS

# Minimum abstract length (characters) after cleaning — excludes placeholders
MIN_ABSTRACT_CHARS = 50
MIN_TOKEN_LEN = 2

# Regex patterns
URL_PATTERN = re.compile(r"https?://\S+|www\.\S+", re.IGNORECASE)
EMAIL_PATTERN = re.compile(r"\S+@\S+")
HTML_PATTERN = re.compile(r"<[^>]+>")
NON_ALPHA = re.compile(r"[^a-z\s]")
MULTISPACE = re.compile(r"\s+")

nlp = spacy.load("en_core_web_sm", disable=["ner", "parser"])


def normalize_unicode(text: str) -> str:
    """NFKC normalization + common Scopus encoding fixes."""
    text = unicodedata.normalize("NFKC", text)
    text = text.replace("\ufffd", " ")
    text = text.replace("�", " ")
    return text


def clean_text(text: str) -> str:
    if pd.isna(text) or not str(text).strip():
        return ""
    text = normalize_unicode(str(text))
    text = HTML_PATTERN.sub(" ", text)
    text = URL_PATTERN.sub(" ", text)
    text = EMAIL_PATTERN.sub(" ", text)
    text = text.lower()
    text = NON_ALPHA.sub(" ", text)
    text = MULTISPACE.sub(" ", text).strip()
    return text


def is_missing(field) -> bool:
    if pd.isna(field):
        return True
    s = str(field).strip()
    if not s or s.lower() in {"nan", "none", "n/a", "na", "[no title available]"}:
        return True
    return False


def tokenize_and_filter(text: str) -> list[str]:
    """Tokenize with NLTK; lemmatize with spaCy; remove stopwords."""
    if not text:
        return []
    raw_tokens = word_tokenize(text)
    doc = nlp(" ".join(raw_tokens))
    tokens: list[str] = []
    for tok in doc:
        lemma = tok.lemma_.lower().strip()
        if not lemma or len(lemma) < MIN_TOKEN_LEN:
            continue
        if not lemma.isalpha():
            continue
        if lemma in ALL_STOPWORDS:
            continue
        tokens.append(lemma)
    return tokens


def preprocess_record(title: str, abstract: str) -> tuple[str, str, list[str], int]:
    title_clean = clean_text(title)
    abstract_clean = clean_text(abstract)
    combined = f"{title_clean} {abstract_clean}".strip()
    tokens = tokenize_and_filter(combined)
    return title_clean, abstract_clean, tokens, len(tokens)


def main() -> None:
    df = pd.read_csv(RAW_CSV)
    n_raw = len(df)

    # --- Exclusion: missing title or abstract ---
    miss_title = df["Title"].apply(is_missing)
    miss_abs = df["Abstract"].apply(is_missing)
    miss_either = miss_title | miss_abs

    df = df.loc[~miss_either].copy()
    n_after_missing = len(df)

    # --- Exclusion: too-short abstracts (placeholders) ---
    df["_abs_len"] = df["Abstract"].astype(str).str.len()
    short_abs = df["_abs_len"] < MIN_ABSTRACT_CHARS
    df = df.loc[~short_abs].copy()
    n_after_short = len(df)

    # --- Preprocess ---
    records = []
    token_counts = []
    vocab_counter: Counter = Counter()

    for _, row in df.iterrows():
        title_c, abs_c, tokens, n_tok = preprocess_record(row["Title"], row["Abstract"])
        token_counts.append(n_tok)
        vocab_counter.update(tokens)
        records.append(
            {
                **row.drop(labels=["_abs_len"]).to_dict(),
                "title_clean": title_c,
                "abstract_clean": abs_c,
                "text_clean": f"{title_c} {abs_c}".strip(),
                "tokens": " ".join(tokens),
                "token_count": n_tok,
            }
        )

    out = pd.DataFrame(records)
    n_final = len(out)

    # Drop documents with zero tokens after filtering
    zero_tok = out["token_count"] == 0
    n_zero = int(zero_tok.sum())
    out = out.loc[~zero_tok].copy()
    n_final = len(out)

    out.to_csv(OUT_CSV, index=False, encoding="utf-8")

    # --- Metrics ---
    tc = out["token_count"]
    vocab_size = len(vocab_counter)
    type_token_ratio = vocab_size / tc.sum() if tc.sum() else 0.0
    hapax = sum(1 for c in vocab_counter.values() if c == 1)
    hapax_ratio = hapax / vocab_size if vocab_size else 0.0

    year_dist = out["Year"].value_counts().sort_index().to_dict()
    doc_type_dist = out["Document Type"].value_counts().to_dict()

    # Period splits for RQ1
    pre2020 = out[out["Year"] < 2020]
    post2020 = out[out["Year"] >= 2020]
    post2022 = out[out["Year"] >= 2022]  # approximate post-LLM era (ChatGPT Nov 2022)

    metrics = {
        "corpus_source": {
            "database": "Scopus",
            "export_date": "2026-05-23",
            "search_scope": "TITLE-ABS-KEY",
            "language": "English",
            "raw_records": n_raw,
        },
        "exclusions": {
            "missing_title_or_abstract": int(miss_either.sum()),
            "abstract_shorter_than_50_chars": int(short_abs.sum()) if n_after_missing else 0,
            "zero_tokens_after_preprocessing": n_zero,
            "total_excluded": n_raw - n_final,
            "final_corpus_size": n_final,
            "retention_rate_pct": round(100 * n_final / n_raw, 2),
        },
        "temporal_coverage": {
            "year_min": int(out["Year"].min()),
            "year_max": int(out["Year"].max()),
            "year_distribution": {str(k): int(v) for k, v in year_dist.items()},
            "pre_2020_n": len(pre2020),
            "post_2020_n": len(post2020),
            "post_2022_n": len(post2022),
        },
        "document_types": {k: int(v) for k, v in doc_type_dist.items()},
        "text_fields_used": ["Title", "Abstract"],
        "preprocessing_pipeline": [
            "Unicode NFKC normalization and encoding repair",
            "Lowercasing",
            "HTML tag, URL, and email removal",
            "Non-alphabetic character removal (retain a–z tokens)",
            "NLTK Punkt word tokenization",
            "spaCy en_core_web_sm lemmatization (NER/parser disabled)",
            "Stopword removal: NLTK English (179) + domain/topic lexicon",
            "Minimum token length = 2 characters",
            "Title and abstract concatenated prior to token filtering",
        ],
        "stopword_counts": {
            "nltk_english": len(NLTK_STOP),
            "domain_topic": len(DOMAIN_STOPWORDS),
            "total_unique_stopwords": len(ALL_STOPWORDS),
        },
        "token_statistics": {
            "total_tokens": int(tc.sum()),
            "mean_tokens_per_document": round(float(tc.mean()), 2),
            "median_tokens_per_document": float(tc.median()),
            "sd_tokens_per_document": round(float(tc.std()), 2),
            "min_tokens_per_document": int(tc.min()),
            "max_tokens_per_document": int(tc.max()),
            "q1_tokens": float(tc.quantile(0.25)),
            "q3_tokens": float(tc.quantile(0.75)),
        },
        "vocabulary": {
            "unique_lemmas": vocab_size,
            "type_token_ratio": round(type_token_ratio, 4),
            "hapax_legomena": hapax,
            "hapax_ratio": round(hapax_ratio, 4),
            "top_30_terms": vocab_counter.most_common(30),
        },
        "abstract_length_chars": {
            "mean": round(float(out["abstract_clean"].str.len().mean()), 1),
            "median": float(out["abstract_clean"].str.len().median()),
            "sd": round(float(out["abstract_clean"].str.len().std()), 1),
        },
    }

    METRICS_JSON.write_text(json.dumps(metrics, indent=2), encoding="utf-8")

    # --- Methodology markdown ---
    md = build_methodology_report(metrics, n_raw, n_final)
    METRICS_MD.write_text(md, encoding="utf-8")

    print(f"Raw: {n_raw} | Final: {n_final} | Saved: {OUT_CSV.name}, {METRICS_MD.name}")


def build_methodology_report(m: dict, n_raw: int, n_final: int) -> str:
    ex = m["exclusions"]
    ts = m["token_statistics"]
    voc = m["vocabulary"]
    sw = m["stopword_counts"]
    top_terms = ", ".join(f"{t} ({c})" for t, c in voc["top_30_terms"][:15])

    year_lines = "\n".join(
        f"| {yr} | {cnt} |"
        for yr, cnt in sorted(m["temporal_coverage"]["year_distribution"].items())
    )
    dtype_lines = "\n".join(
        f"| {dt} | {cnt} |" for dt, cnt in m["document_types"].items()
    )

    return f"""# Data Preprocessing — Methodology Report

## 3.1 Corpus acquisition and inclusion criteria

Records were retrieved from **Scopus** on 23 May 2026 using a TITLE-ABS-KEY Boolean query combining *misinformation* (and related terms) with *social media* constraints (see `data_information.xlsx`). The export comprised **N = {n_raw}** English-language documents spanning **{m['temporal_coverage']['year_min']}–{m['temporal_coverage']['year_max']}**.

**Inclusion criteria:** documents with non-empty **Title** and **Abstract** fields.

**Exclusion criteria applied sequentially:**
1. Missing or empty title and/or abstract: **{ex['missing_title_or_abstract']}** records removed.
2. Abstracts shorter than 50 characters (placeholders or non-informative entries): **{ex['abstract_shorter_than_50_chars']}** records removed.
3. Documents yielding zero content tokens after preprocessing: **{ex['zero_tokens_after_preprocessing']}** records removed.

**Final analytical corpus:** **N = {n_final}** documents (**{ex['retention_rate_pct']}%** retention).

| Stage | *N* |
|-------|-----|
| Scopus export | {n_raw} |
| After title/abstract filter | {n_raw - ex['missing_title_or_abstract']} |
| After minimum abstract length filter | {n_raw - ex['missing_title_or_abstract'] - ex['abstract_shorter_than_50_chars']} |
| Final (post tokenization) | {n_final} |

## 3.2 Text fields and temporal stratification

For each retained document, **Title** and **Abstract** were concatenated to form a single text unit, following standard abstract-based bibliometric text-mining practice (title supplies topical anchor; abstract carries substantive content).

| Period | *N* | Rationale |
|--------|-----|-----------|
| Full corpus (2011–2026) | {n_final} | RQ1 baseline trend |
| Pre-2020 | {m['temporal_coverage']['pre_2020_n']} | Pre-COVID baseline |
| Post-2020 (≥2020) | {m['temporal_coverage']['post_2020_n']} | Pandemic infodemic surge |
| Post-2022 (≥2022) | {m['temporal_coverage']['post_2022_n']} | Post-LLM era (ChatGPT, Nov 2022) |

### Annual document distribution

| Year | *N* |
|------|-----|
{year_lines}

### Document types

| Document type | *N* |
|---------------|-----|
{dtype_lines}

## 3.3 Preprocessing pipeline

A reproducible Python pipeline (`preprocess.py`) implemented the following steps in order:

1. **Unicode normalization** (NFKC) and replacement of corrupted encoding artifacts common in Scopus exports.
2. **Lowercasing** of all text.
3. **Noise removal:** HTML tags, URLs, and email addresses deleted via regular expressions.
4. **Character filtering:** non-alphabetic characters removed; only alphabetic tokens retained.
5. **Tokenization:** NLTK Punkt tokenizer (`word_tokenize`).
6. **Lemmatization:** spaCy `en_core_web_sm` pipeline (NER and dependency parser disabled for efficiency).
7. **Stopword filtering:**
   - NLTK English stopword list (*n* = {sw['nltk_english']});
   - Custom domain lexicon (*n* = {sw['domain_topic']}) removing (a) Scopus query anchor terms (*misinformation*, *disinformation*, *fake news*, etc.), (b) social-media query terms (*social*, *media*, *platform*, etc.), and (c) generic academic boilerplate (*study*, *research*, *method*, *results*, etc.) to surface substantive thematic vocabulary for RQ1–RQ3.
   - Combined unique stopwords: **{sw['total_unique_stopwords']}**.
8. **Token length filter:** tokens with fewer than 2 characters discarded.
9. **Output:** space-delimited lemma sequences stored in `tokens`; `token_count` recorded per document.

This pipeline aligns with contemporary text-mining practice: lemmatization over stemming for interpretable topic models; domain-specific stopword curation for query-biased corpora; and joint title–abstract representation.

## 3.4 Corpus statistics (post-preprocessing)

| Metric | Value |
|--------|-------|
| Total tokens | {ts['total_tokens']:,} |
| Mean tokens per document | {ts['mean_tokens_per_document']} (SD = {ts['sd_tokens_per_document']}) |
| Median tokens per document | {ts['median_tokens_per_document']:.0f} |
| IQR | {ts['q1_tokens']:.0f} – {ts['q3_tokens']:.0f} |
| Range | {ts['min_tokens_per_document']} – {ts['max_tokens_per_document']} |
| Unique lemmas (vocabulary) | {voc['unique_lemmas']:,} |
| Type–token ratio (TTR) | {voc['type_token_ratio']} |
| Hapax legomena | {voc['hapax_legomena']:,} ({voc['hapax_ratio']:.1%} of types) |
| Mean abstract length (chars, cleaned) | {m['abstract_length_chars']['mean']} (SD = {m['abstract_length_chars']['sd']}) |

**Most frequent content terms (top 15):** {top_terms}.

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
| **RQ3** (integration vs. siloing) | Shared vocabulary space ({voc['unique_lemmas']:,} lemmas) supports co-word networks, bridge-term identification, and cross-theme clustering |

---
*Generated automatically by `preprocess.py`.*
"""

if __name__ == "__main__":
    main()
