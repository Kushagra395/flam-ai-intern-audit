# AI Usage Log

This file tracks how I used Antigravity (AI assistant) during this assignment, distinguishing experiments executed by Antigravity from checks and decisions I made myself.

## 2026-12-10 — Project Setup & Initial Inspection

- **Where AI helped / executed:**
  - Summarized the requirements and scoring breakdown from `AI_Intern_Assignment_2026.pdf` into a structured checklist.
  - Created the repository layout, copied `starter_kit_original/`, verified `diff -rq` against the original `starter_kit/`, and initialized `README.md`, `NOTEBOOK.md`, and `AI_USAGE.md`.
- **What AI suggested:**
  - Proposed a chunk-by-chunk workflow (A1 -> A2 -> A3 -> A4 -> Part B -> Part C) and identified missing Python packages (`transformers`, `sentencepiece`) needed for Part A.
- **What I personally reviewed:**
  - Reviewed the project understanding report, approved the `flam-ai-intern-audit/` layout, and confirmed `starter_kit/` remained untouched.
- **Decisions I made myself:**
  - Kept the original `starter_kit/` directory untouched and maintained a separate local Git repository with no remote push until reviewed.

## 2026-12-10 — Chunk A1: Multilingual Evaluation Corpus

- **Where AI helped / executed:**
  - Researched dataset candidates (`facebook/flores`, `openlanguagedata/flores_plus`, `ai4bharat/IN22-Gen`, and the ungated Meta FLORES-200 tarball) and their licenses.
  - Drafted and executed `partA/scripts/prepare_corpus.py`, downloaded the FLORES-200 tarball, verified its SHA-256 checksum, computed corpus statistics, and drafted `partA/data/corpus_notes.md`.
- **What AI suggested:**
  - Suggested using the ungated Meta `flores200_dataset.tar.gz` archive instead of gated HuggingFace datasets so anyone can reproduce the download without an HF token.
  - Suggested preserving `raw/` separately from `processed/`, tracking `NFC` and `strip()` line-change counts, and using `regex` (`\X`) for grapheme cluster counts.
- **What I personally reviewed:**
  - Reviewed the proposed dataset choice, `CC-BY-SA-4.0` license, corpus size (`1,012` sentences), and preprocessing plan before approving execution, and reviewed the resulting summary statistics and alignment spot-check samples.
- **Decisions I made myself:**
  - Approved FLORES-200 `devtest` (`eng`, `hin`, `kan`, `tam`) and required raw data preservation plus explicit `CC-BY-SA-4.0` attribution and `.gitignore` exclusion for `partA/data/raw/`.

## 2026-12-10 — Chunk A2: Auditing `fertility.py`

- **Where AI helped / executed:**
  - Structured the line-by-line audit of `fertility.py` into code bugs, conceptual/metric problems, and suspicious-but-harmless patterns.
  - Drafted and executed `partA/scripts/audit_fertility.py` and the verification snippet, and drafted `partA/audit_findings.md`.
- **Where AI was inaccurate or overstated a finding:**
  - AI initially labeled unweighted macro-averaging (`sum(T_i/W_i)/N`) as an "aggregation bug". On review, I challenged that classification: the code accurately computes the unweighted mean of sentence-level ratios, so it is a **metric-definition mismatch** for serving cost rather than a code bug.
  - AI also initially overstated `line.lower()` without qualifying that whether it is a production bug depends on the intended serving pipeline, even though it distorts raw-input auditing.
- **What I personally reviewed:**
  - Reviewed the isolated experiment outputs in `partA/results/a2_audit_results.json` and requested a dedicated verification pass on macro vs. micro averaging, lowercasing token splits, empty-string counts, grapheme counts, and the `+221` NFC token delta.
- **Decisions I made myself:**
  - Reclassified macro-averaging as a metric-definition mismatch, kept the audit strictly focused on `fertility.py` and `gpt2` without jumping ahead to A3, and excluded unmeasured claims from the confirmed evidence table.

## 2026-12-10 — Chunk A3: Multi-Tokenizer & Multi-Denominator Analysis

- **Where AI helped / executed:**
  - Researched ungated open multilingual/Indic tokenizers (`FacebookAI/xlm-roberta-base`, `sarvamai/sarvam-2b-v0.5`), set up `.venv`, pinned `requirements.txt`, executed `partA/scripts/benchmark_tokenizers.py`, ran the 8-token reconciliation and HF revision/unk-token checks, and drafted `partA/a3_analysis.md`.
- **Where AI needed correction:**
  - Between A2 (`S2_nfc_normalization`: `200,696`) and A3 (`200,688`), `gpt2` Hindi token counts differed by 8 tokens because A2's NFC check used `lowercase=True` while A3 used `lowercase=False`. AI also initially described `gpt2`'s Indic behavior loosely as "byte fallback" and linked `tokens per parallel sentence` too directly to serving cost.
- **What I personally reviewed:**
  - Caught the 8-token Hindi discrepancy (`200,696` vs `200,688`) and requested reconciliation while preserving both valid outputs.
  - Reviewed the tokenizer commit SHAs, `<unk>` counts (`0`), and sequence lengths (`<= 125`).
- **Decisions I made myself:**
  - Selected `tokens per parallel sentence` as the primary comparison metric on FLORES-200 while explicitly distinguishing it from FLAM's unmeasured production serving cost (which requires `FLM-4B-Instruct`'s deployed tokenizer and real traffic).

## 2026-12-10 — Chunk A4 & Part A Freeze Pass

- **Where AI helped / executed:**
  - Drafted, reviewed, and refined `partA/memo.md`, `NOTEBOOK.md`, `README.md`, and `.gitignore`, and ran the final reproduction, `git diff --check`, path, and secret scans.
- **What I personally reviewed:**
  - Reviewed `partA/memo.md` for length, tone, separation of measured facts vs. recommendations, and requested the final consistency and Git-readiness checks.
- **Decisions I made myself:**
  - Chose `p50/p95 total tokens per completed turn by detected language` (with a proposed initial `1.5×–2.0×` calibration threshold across comparable task categories) as the production monitoring metric and froze Part A before starting Part B.

## 2026-12-11 — Part B1: KV-Cache Capacity Calculation

- **Where AI helped / executed:**
  - Derived the KV-cache arithmetic (`114,688` bytes/token, `448 MiB`/sequence), wrote and executed `partB/scripts/calculate_kv_cache.py`, and drafted `partB/calculations/b1_kv_cache.md`.
- **What AI suggested:**
  - Suggested showing both decimal-GB (`25` sequences) and binary-GiB (`28`–`29` sequences) interpretations transparently and checking all 13 rows of `bench_log.csv` against predicted utilization.
- **Where AI needed correction:**
  - AI initially grouped all 13 benchmark rows as validating the 25-sequence limit and labeled `batch_size - preempted_seqs` as "resident sequences". On review, I separated short-context (`768`-token) from long-context (`4,096`-token) validation and qualified `batch_size - preempted_seqs` as consistent with—rather than defined as—resident sequences.
- **What I personally reviewed:**
  - Reviewed the KV-cache arithmetic, script output, and `bench_log.csv` reconciliation, and approved B1 after the precision corrections.

## 2026-12-11 — Part B2: Long-Context Throughput Anomaly

- **Where AI helped / executed:**
  - Wrote and ran `partB/scripts/analyze_b2.py` to verify `reported_tok_s` against `(in+out)/wall_clock_s` across all 13 rows and analyze the `3584/512` sweep.
  - Drafted `partB/analysis_b2.md` with the preemption/recomputation mechanism and `max_num_seqs = 24` quantitative prediction.
- **Where AI needed correction:**
  - AI initially predicted `e2e_ms_p95 ~ 122 s` for the queued two-wave scenario, conflating total burst wall-clock time with per-request p95 latency. On review, I removed the numerical `e2e_ms_p95` prediction and framed recomputation/swapping strictly as a likely mechanism pending B4 instrumentation.
- **What I personally reviewed:**
  - Reviewed the B2 script outputs, the two-wave throughput prediction, and approved B2 after the latency and mechanism revisions.

## 2026-12-11 — Part B3: Goodput Reconciliation

- **Where AI helped / executed:**
  - Wrote and ran `partB/scripts/analyze_b3.py` to audit `REPORT_v0.md` Section 2 and compute batch-24 output goodput via both independent methods (`200.92` and `200.93 tok/s`).
  - Drafted `partB/analysis_b3.md`.
- **What I personally reviewed:**
  - Reviewed the two independent goodput derivations and `REPORT_v0.md` audit, and approved B3.

## 2026-12-11 — Part B4: Serving-Stack Counter Selection

- **Where AI helped / executed:**
  - Drafted `partB/analysis_b4.md` recommending `Recomputed Prefill Tokens` (`engine_processed_prompt_tokens - submitted_prompt_tokens`) as the primary counter and `kv_swap_bytes_total` as the secondary diagnostic.
- **Where AI needed correction:**
  - AI initially treated `preempted_seqs * 3584` (`25,088` and `82,432`) as a guaranteed lower bound and implied that zero recomputed/swap counts meant scheduler/host overhead. Revised to frame those numbers strictly as conditional estimates, define identical request/window scope for both token counters, and leave unresolved zero/zero cases open.
- **What I personally reviewed:**
  - Reviewed the measurement logic and requested the conditional-estimate and scope refinements in `partB/analysis_b4.md` and `NOTEBOOK.md`.
