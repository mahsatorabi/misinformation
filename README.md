# Misinformation Research Text-Mining Analysis

Reproducible analysis code and outputs for a bibliometric text-mining study of Scopus misinformation literature (2011–2026). The pipeline addresses three research questions:

- **RQ1:** Has research shifted from detection toward credibility, verification, literacy, and diffusion?
- **RQ2:** Is detection over-focused on legacy platforms while credibility/diffusion target private/visual platforms?
- **RQ3:** Are detection, credibility, literacy, and diffusion integrated or siloed, and what concepts bridge them?

## Repository contents

| Path | Description |
|------|-------------|
| `preprocess.py` | Corpus preprocessing (normalization, tokenization, lemmatization) |
| `rq1_analysis.py` | SBERT theme scoring, BERTopic, temporal statistics |
| `rq2_analysis.py` | Platform NER, theme–platform comparisons, regression |
| `rq3_analysis.py` | Multi-label integration, co-word network, bridge terms |
| `run_all.py` | Runs the full pipeline end-to-end |
| `data.csv` | Scopus export (3,645 records) |
| `data_preprocessed.csv` | Preprocessed corpus (3,622 records) |
| `preprocessing_methodology.md` | Preprocessing documentation |
| `results/methodology_analysis.md` | Analysis methodology (prose) |
| `results/COMBINED_REPORT.md` | Synthesis across all RQs |
| `results/tables_latex.tex` | LaTeX tables for the manuscript |
| `results/rq1/`, `rq2/`, `rq3/` | Per-RQ reports, metrics, figures, CSV outputs |

## Setup

Requires **Python 3.11+**.

```bash
python -m venv .venv
# Windows
.venv\Scripts\activate
# macOS/Linux
source .venv/bin/activate

pip install -r requirements.txt
python -m spacy download en_core_web_sm
python -c "import nltk; nltk.download('punkt'); nltk.download('punkt_tab'); nltk.download('stopwords')"
```

On first run, `sentence-transformers` downloads `all-MiniLM-L6-v2` (~90 MB). RQ1 caches document embeddings in `results/rq1/doc_embeddings.npy` to speed up later steps.

## Run

Full pipeline (preprocessing + all three RQs):

```bash
python run_all.py
```

Individual steps:

```bash
python preprocess.py
python rq1_analysis.py
python rq2_analysis.py
python rq3_analysis.py
```

Outputs are written under `results/`.

## Data note

The corpus is derived from a Scopus search export. Users should comply with Elsevier/Scopus terms of use when reusing the bibliographic records.

## Citation

If you use this code or data, please cite the associated article (details to be added upon publication).
