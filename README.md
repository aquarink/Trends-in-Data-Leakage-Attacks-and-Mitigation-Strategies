# Trend Divergence Between Attack and Mitigation Data Leakage Research (2011–2026)

Replication code, filtering rules, aggregated results, and publication figures supporting the study:

> **Trend Divergence Between Attack and Mitigation Data Leakage Research (2011–2026)**  
> Juri Pebrianto, Muhamad Erza Aminanto, and Vera Suryani

---

## Overview

This repository provides the computational pipeline used to analyze **3,614 Scopus-indexed data leakage abstracts (2011–2026)** partitioned into two strictly disjoint corpora:

- **Attack-Oriented Corpus ($n = 353$):** publications explicitly addressing insider threats (81%), credential leakage (16%), or cloud misconfiguration (6%).
- **Mitigation-Oriented Corpus ($n = 3,261$):** publications focusing on detection, prevention, mitigation, and access control (excluding all records overlapping with the attack corpus, after filtering non-security machine-learning uses of the phrase *data leakage*).

Key methodological components implemented here:

1. **Disjoint Corpus Construction & Security-Relevance Filtering** (`review/pipeline_fixed.py`) — removes publisher copyright notices, proceedings summaries, duplicates (EID, DOI, normalized title), short abstracts ($\le 50$ words), non-security ML contamination (577 records), and cross-corpus overlaps (230 records).
2. **Shared-Space & Attack-Specific Topic Modeling** (`review/pipeline_fixed.py`, `review/common.py`) — Latent Dirichlet Allocation (LDA) with multi-seed $C_V$ coherence sweeps and 1-SD parsimony selection ($k = 5$ attack corpus; $k = 4$ shared space), cross-checked against BERTopic (`all-MiniLM-L6-v2` + UMAP + HDBSCAN).
3. **Document-Level Trend & Divergence Estimation** — ordinary least-squares slopes (percentage points per year) with 1,000-resample bootstrap 95% confidence intervals, Holm multiple-testing correction, and the **Trend Divergence Index** ($\text{TDI}_k = \beta_k^{\text{attack}} - \beta_k^{\text{mitigation}}$).
4. **Robustness & Sensitivity Verification** (`review/paper_extras.py`) — five-seed Hungarian-matched topic stability, model-free regular-expression lexicon TDI (HC1 robust SEs), and three sensitivity subsets (excluding incomplete 2026 indexing, journal articles only, and excluding 157 ML-methodology-flagged mitigation articles).

---

## Summary of Main Findings

| RQ | Key Finding | Estimate | Status |
|---|---|---|---|
| **RQ1** | Stable attack-vector composition dominated by insider threats | 81% | **Robust** |
| **RQ1** | Cloud theme rise in attack corpus (lexicon slope) | +1.26 pp/yr | Indicative |
| **RQ2** | ML-based detection growth in mitigation corpus | +2.46 pp/yr | **Robust** |
| **RQ2** | Decline in generic information-breach theme | −4.51 pp/yr | **Robust** |
| **RQ3** | TDI for ML-based detection (`T0`) | **−1.53 pp/yr** (95% CI [−2.02, −0.99]) | **Robust** |
| **RQ3** | TDI for access control & cloud (`T1` / lexicon) | +1.12 / +1.31 pp/yr | Indicative |

---

## Repository Structure

```text
├── README.md                  # Study documentation and reproduction guide
├── requirements.txt           # Python package dependencies
├── review/
│   ├── common.py              # Shared LDA, coherence, slope, and Hungarian matching utilities
│   ├── pipeline_fixed.py      # Primary pipeline: filtering, spaCy lemmatization, LDA, TDI, BERTopic
│   └── paper_extras.py        # Lexicon TDI, sensitivity variants, vector breakdown, BERTopic cloud checks
├── results/                   # Derived aggregated tables and summary JSON outputs (no raw Scopus abstracts)
│   ├── summary.json
│   ├── paper_extras.json
│   ├── data_flow.csv
│   ├── yearly_counts.csv
│   ├── tdi_shared_topics.csv
│   ├── tdi_shared_sensitivity.csv
│   ├── tdi_lexicon_*.csv
│   ├── stability_*.csv
│   └── bertopic_*.csv
└── figures/                   # High-resolution (300 DPI) publication figures (Fig. 1 – Fig. 8)
```

---

## Data Availability & Scopus Search Queries

Due to Scopus licensing restrictions, raw exported bibliographic records are **not** redistributed in this repository. All derived aggregate CSV/JSON tables are provided in `results/`, and the exact corpus can be reconstructed by executing the two Scopus queries below (exported **December 4, 2026**) and placing the CSV files at `data_2026/attack_2026-12-04.csv` and `data_2026/mitigation_2026-12-04.csv`:

### 1. Attack-Vector Query
```text
TITLE-ABS-KEY(("data leakage" OR "data breach") AND ("insider threat" OR "insider attack" OR "malicious insider" OR "insider misuse" OR "credential leak*" OR "credential theft" OR "stolen credential*" OR "compromised credential*" OR "credential stuffing" OR "credential compromise" OR "password leak*" OR "leaked password*" OR "cloud misconfigur*" OR (cloud W/5 misconfigur*) OR "misconfigured cloud" OR "misconfigured storage" OR "exposed bucket*" OR "excessive permission*" OR "overprivileged")) AND PUBYEAR > 2010 AND PUBYEAR < 2027 AND LANGUAGE(english) AND DOCTYPE(ar OR cp)
```

### 2. Mitigation-Strategy Query
```text
TITLE-ABS-KEY(("data leakage" OR "data breach") AND (detection OR prevention OR mitigation OR "access control")) AND PUBYEAR > 2010 AND PUBYEAR < 2027 AND LANGUAGE(english) AND DOCTYPE(ar OR cp)
```

---

## Reproducing the Analysis

```bash
# 1. Create virtual environment and install dependencies
python3.11 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
python -m spacy download en_core_web_sm

# 2. Place your Scopus exports in:
#    data_2026/attack_2026-12-04.csv
#    data_2026/mitigation_2026-12-04.csv

# 3. Run the primary pipeline (add --bertopic to include BERTopic cross-checks)
python review/pipeline_fixed.py --bertopic

# 4. Run lexicon TDI, sensitivity analyses, and vector composition summaries
python review/paper_extras.py
```

Tested environment (recorded in `results/summary.json`): Python 3.11.15, NumPy 1.26.4, Pandas 3.0.6, scikit-learn 1.9.1, Gensim 4.4.0, spaCy 3.8.18, BERTopic 0.17.4.

---

## License

Code and documentation in this repository are released for academic reproducibility. Bibliographic metadata remain subject to Elsevier/Scopus terms of use.
