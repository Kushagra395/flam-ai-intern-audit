# FLAM AI Intern Assignment — The Audit

This repository contains my audit of `REPORT_v0.md`, the serving capacity reconciliation, and a product decision memo for conversational Indian-language responses.

## How to Review This Repository

1. **Start with the executive memos:** [partC-product-decision/c1-conversational-indic-language-strategy.md](partC-product-decision/c1-conversational-indic-language-strategy.md) (Part C decision memo) and [partA-tokenizer-audit/a4-tokenizer-recommendation.md](partA-tokenizer-audit/a4-tokenizer-recommendation.md) (Part A tokenizer recommendation).
2. **Inspect the technical evidence:** [partA-tokenizer-audit/a2-fertility-code-audit.md](partA-tokenizer-audit/a2-fertility-code-audit.md), [partA-tokenizer-audit/a3-multilingual-tokenizer-benchmark.md](partA-tokenizer-audit/a3-multilingual-tokenizer-benchmark.md), [partB-serving-capacity-throughput/calculations/b1-kv-cache-capacity.md](partB-serving-capacity-throughput/calculations/b1-kv-cache-capacity.md), and [partB-serving-capacity-throughput/b2-long-context-throughput-anomaly.md](partB-serving-capacity-throughput/b2-long-context-throughput-anomaly.md)–[partB-serving-capacity-throughput/b4-serving-stack-monitoring-counter.md](partB-serving-capacity-throughput/b4-serving-stack-monitoring-counter.md).
3. **Check process & transparency:** [NOTEBOOK.md](NOTEBOOK.md) (chronological lab log) and [AI_USAGE.md](AI_USAGE.md) (AI tool usage and corrections).
4. **Compare against baseline:** [starter_kit_original/](starter_kit_original/) preserves FLAM's original files unmodified.

---

## Deliverables & Navigation

### Part A — Tokenizer Audit (FLORES-200 Corpus, fertility.py Audit, Multilingual Tokenizer Benchmark & Recommendation)
Investigates tokenizer fertility, multilingual tokenization behaviour across English, Hindi, Kannada, and Tamil, measurement/metric limitations in `fertility.py`, and routing/cost assumptions.

- **A1 — Multilingual Evaluation Corpus (FLORES-200):** 1,012 parallel `devtest` sentences per language (`eng`, `hin`, `kan`, `tam`). See [a1-corpus-and-preprocessing.md](partA-tokenizer-audit/a1-corpus-and-preprocessing.md), [corpus_metadata.json](partA-tokenizer-audit/data/corpus_metadata.json), and [a1-prepare-corpus.py](partA-tokenizer-audit/scripts/a1-prepare-corpus.py).
- **A2 — `fertility.py` Code Audit:** Isolated experiments separating code bugs from metric-definition and conceptual flaws. See [a2-fertility-code-audit.md](partA-tokenizer-audit/a2-fertility-code-audit.md), [a2-audit-fertility.py](partA-tokenizer-audit/scripts/a2-audit-fertility.py), and [a2_audit_results.json](partA-tokenizer-audit/results/a2_audit_results.json).
- **A3 — Multilingual Tokenizer Benchmark and Comparison:** Cross-language comparison across `gpt2`, `FacebookAI/xlm-roberta-base`, and `sarvamai/sarvam-2b-v0.5` using four denominators. See [a3-multilingual-tokenizer-benchmark.md](partA-tokenizer-audit/a3-multilingual-tokenizer-benchmark.md), [a3-benchmark-tokenizers.py](partA-tokenizer-audit/scripts/a3-benchmark-tokenizers.py), [a3_tokenizer_comparison.csv](partA-tokenizer-audit/results/a3_tokenizer_comparison.csv), and [a3_tokenizer_comparison.json](partA-tokenizer-audit/results/a3_tokenizer_comparison.json).
- **A4 — Tokenizer Recommendation Memo:** $\le 1$-page summary and production monitoring metric in [partA-tokenizer-audit/a4-tokenizer-recommendation.md](partA-tokenizer-audit/a4-tokenizer-recommendation.md).

### Part B — Serving Capacity & Throughput Audit (KV-Cache Capacity, Long-Context Preemption, Output Goodput & Monitoring Metrics)
Investigates GPU KV-cache capacity, preemption behaviour, combined throughput vs. output goodput reporting, and how to verify the suspected serving bottleneck.

- **B1 — KV-Cache Memory and Concurrent Sequence Capacity:** Exact per-token and 4,096-token sequence memory arithmetic checked against `bench_log.csv`. See [b1-kv-cache-capacity.md](partB-serving-capacity-throughput/calculations/b1-kv-cache-capacity.md) and [b1-calculate-kv-cache.py](partB-serving-capacity-throughput/scripts/b1-calculate-kv-cache.py).
- **B2 — Long-Context Throughput Anomaly:** Analysis of the `batch=24 -> 32 -> 48` throughput drop and a two-wave concurrency-cap prediction. See [b2-long-context-throughput-anomaly.md](partB-serving-capacity-throughput/b2-long-context-throughput-anomaly.md) and [b2-throughput-anomaly.py](partB-serving-capacity-throughput/scripts/b2-throughput-anomaly.py).
- **B3 — Throughput vs. Output Goodput Reconciliation:** Audit of `REPORT_v0.md` Section 2 and two independent derivations of batch-24 output goodput. See [b3-throughput-vs-output-goodput.md](partB-serving-capacity-throughput/b3-throughput-vs-output-goodput.md) and [b3-goodput-reconciliation.py](partB-serving-capacity-throughput/scripts/b3-goodput-reconciliation.py).
- **B4 — Serving-Stack Monitoring Counter:** Primary `recomputed_prefill_tokens` counter and secondary `kv_swap_bytes_total` diagnostic in [b4-serving-stack-monitoring-counter.md](partB-serving-capacity-throughput/b4-serving-stack-monitoring-counter.md).

### Part C — Product Decision Memo (Improving Conversational Responses Across Six Indian Languages: SFT vs. Rewriter vs. Prompt Engineering)
- **C1 — Conversational Indic-Language Strategy Memo (Start here):** [partC-product-decision/c1-conversational-indic-language-strategy.md](partC-product-decision/c1-conversational-indic-language-strategy.md) (primary $\le 1$-page deliverable).
- Evaluates SFT, a $\le 1$B inference-time rewriter, and prompt engineering under the assignment's GPU, reviewer, timeline, and \$0 external API constraints.

---

## Environment Setup & Reproduction

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```
*(Dependencies pinned in [requirements.txt](requirements.txt).)*

**Reproduce Part A:**
```bash
python3 partA-tokenizer-audit/scripts/a1-prepare-corpus.py        # A1: download & preprocess FLORES-200 devtest
python3 partA-tokenizer-audit/scripts/a2-audit-fertility.py       # A2: run isolated fertility.py audit experiments
python3 partA-tokenizer-audit/scripts/a3-benchmark-tokenizers.py  # A3: run multi-tokenizer, multi-denominator benchmark
```

**Reproduce Part B:**
```bash
python3 partB-serving-capacity-throughput/scripts/b1-calculate-kv-cache.py    # B1: KV-cache memory & bench_log.csv check
python3 partB-serving-capacity-throughput/scripts/b2-throughput-anomaly.py            # B2: long-context anomaly & reported_tok_s check
python3 partB-serving-capacity-throughput/scripts/b3-goodput-reconciliation.py            # B3: batch-24 goodput & REPORT_v0.md audit
```

---

## Dataset Licensing, Git Exclusions & Key Limitations

- **Included in Git:** `partA-tokenizer-audit/data/processed/{eng,hin,kan,tam}.txt`, `partA-tokenizer-audit/data/corpus_metadata.json`, and `partA-tokenizer-audit/a1-corpus-and-preprocessing.md` with `CC-BY-SA-4.0` attribution to Meta AI / NLLB (`FLORES-200`).
- **Excluded via `.gitignore`:** `partA-tokenizer-audit/data/raw/` (the 25.6 MB `flores200_dataset.tar.gz` archive and raw extracted files; regenerated by `a1-prepare-corpus.py`), `.venv/`, `__pycache__/`, and `.DS_Store`.
- **Key limitations:** FLORES-200 is formal Wikimedia prose rather than casual chat; FLAM's own `FLM-4B-Instruct` tokenizer and live serving-stack counters are not accessible here, so production cost ratios and Part B4 diagnostics require validation on FLAM's deployed stack.

---

## Status

- [x] Part A (A1–A4): Tokenizer audit, multi-tokenizer benchmark, and recommendation memo
- [x] Part B (B1–B4): KV-cache capacity, throughput anomaly, goodput reconciliation, and counter selection
- [x] Part C: Product decision memo ([partC-product-decision/c1-conversational-indic-language-strategy.md](partC-product-decision/c1-conversational-indic-language-strategy.md))
