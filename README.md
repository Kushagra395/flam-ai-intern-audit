# FLAM AI Intern Assignment — The Audit

This repository contains my work for the **FLAM AI Team Intern Assignment (The Audit)**. The goal is to audit the previous intern's report (`REPORT_v0.md`), verify every claim with reproducible experiments, reconcile the serving capacity numbers, and write a practical decision memo for conversational Indian-language responses.

## Repository Structure

```text
flam-ai-intern-audit/
├── README.md                 # Project overview, setup, and reproduction commands
├── NOTEBOOK.md               # Chronological engineering lab notebook
├── AI_USAGE.md               # Honest log of how AI tools were used
├── requirements.txt          # Pinned Python dependencies for Part A
├── starter_kit_original/     # Unmodified copy of the original starter kit
├── partA/
│   ├── data/                 # Processed FLORES-200 corpus, metadata, and notes
│   ├── scripts/              # Corpus prep, A2 audit, and A3 benchmark scripts
│   ├── results/              # Measured JSON/CSV outputs
│   ├── audit_findings.md     # Part A2 evidence-backed audit findings
│   ├── a3_analysis.md        # Part A3 multi-tokenizer & denominator analysis
│   └── memo.md               # Part A4 recommendation memo (<= 1 page)
├── partB/
│   ├── calculations/         # b1_kv_cache.md
│   ├── scripts/              # calculate_kv_cache.py, analyze_b2.py, analyze_b3.py
│   ├── analysis_b2.md        # Part B2 long-context throughput anomaly
│   ├── analysis_b3.md        # Part B3 goodput reconciliation
│   └── analysis_b4.md        # Part B4 serving-stack counter selection
└── partC/                    # Pending Part C decision memo
```

## Environment Setup

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

## Reproducing Part A

1. **A1 — Download and preprocess FLORES-200 `devtest` (`eng`, `hin`, `kan`, `tam`):**
   ```bash
   python3 partA/scripts/prepare_corpus.py
   ```
   This downloads `https://dl.fbaipublicfiles.com/nllb/flores200_dataset.tar.gz` (`CC-BY-SA-4.0`) to `partA/data/raw/`, verifies its SHA-256 checksum, extracts the four `devtest` files into `partA/data/raw/flores200_devtest/`, and writes minimally preprocessed files (`strip()` + `NFC` normalization) to `partA/data/processed/`.

2. **A2 — Run isolated audit experiments on `starter_kit_original/fertility.py`:**
   ```bash
   python3 partA/scripts/audit_fertility.py
   ```
   Outputs `partA/results/a2_audit_results.json`.

3. **A3 — Run multi-tokenizer, multi-denominator benchmark:**
   ```bash
   python3 partA/scripts/benchmark_tokenizers.py
   ```
   Outputs `partA/results/a3_tokenizer_comparison.json` and `partA/results/a3_tokenizer_comparison.csv`.

## Reproducing Part B

```bash
python3 partB/scripts/calculate_kv_cache.py
python3 partB/scripts/analyze_b2.py
python3 partB/scripts/analyze_b3.py
```

## Dataset Licensing & Git Exclusions

- **Included in Git:** `partA/data/processed/{eng,hin,kan,tam}.txt`, `partA/data/corpus_metadata.json`, and `partA/data/corpus_notes.md`, with `CC-BY-SA-4.0` attribution to Meta AI / NLLB (`FLORES-200`).
- **Excluded from Git (`.gitignore`):** `partA/data/raw/` (the 25.6 MB `flores200_dataset.tar.gz` archive and extracted raw files), `.venv/`, `__pycache__/`, and `.DS_Store`. Run `python3 partA/scripts/prepare_corpus.py` to regenerate `partA/data/raw/` locally.

## Working Rules

- `starter_kit_original/` is kept completely untouched as the reference baseline.
- Every bug or flaw claimed in Part A or Part B is backed by an exact command, measured before/after numbers, and an explanation of the delta.
- All results are recorded chronologically in `NOTEBOOK.md` as experiments are run.

## Status

- [x] Initialized repository and inspected `AI_Intern_Assignment_2026.pdf` and `starter_kit`
- [x] Part A1: Built and verified FLORES-200 `devtest` parallel corpus (`eng`, `hin`, `kan`, `tam`)
- [x] Part A2: Audited `fertility.py` with isolated experiments (`partA/audit_findings.md`)
- [x] Part A3: Multi-tokenizer & multi-denominator analysis (`partA/a3_analysis.md`)
- [x] Part A4: Recommendation Memo (`partA/memo.md`)
- [x] Part B (B1–B4): KV-cache capacity, B2 anomaly, B3 goodput, and B4 counter selection
- [ ] Part C: Decision Memo
