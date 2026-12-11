# AI Usage Log

This is my work log tracking how I used **ChatGPT** and **Antigravity** across the assignment, what AI tools executed, and where I questioned or corrected their outputs.



---

## 2026-12-10 — Project Setup & Part A: Tokenizer Audit (A1–A4)

### Project Setup
- **AI-assisted:** Antigravity summarized `AI_Intern_Assignment_2026.pdf`, created the `flam-ai-intern-audit/` layout, copied `starter_kit_original/`, and verified `diff -rq` against the original `starter_kit/`.
- **My review & decisions:** I chose to keep `starter_kit/` untouched in a separate local Git repository and approved the chunk-by-chunk workflow.

### Part A — Tokenizer Audit (A1–A4)
- **AI-assisted:** Antigravity researched ungated datasets (`flores200_dataset.tar.gz` under `CC-BY-SA-4.0`) and tokenizers (`FacebookAI/xlm-roberta-base`, `sarvamai/sarvam-2b-v0.5`), set up `.venv`, wrote and ran `a1-prepare-corpus.py`, `a2-audit-fertility.py`, and `a3-benchmark-tokenizers.py`, and drafted the Part A docs and memo. ChatGPT helped review the technical framing and challenge metric claims.
- **What I questioned and corrected:**
  - **Macro-average classification:** Antigravity initially labeled unweighted macro-averaging as an "aggregation bug." I challenged that because the code computes the exact per-line mean; we reclassified it as a **metric-definition mismatch** for corpus cost.
  - **Lowercasing qualification:** I required qualifying `line.lower()`—it distorts raw-input auditing on case-sensitive `gpt2`, but whether it is a production bug depends on the intended serving pipeline.
  - **8-token Hindi discrepancy:** I caught an 8-token difference between A2 (`200,696`) and A3 (`200,688`) `gpt2` Hindi counts and had Antigravity reconcile it (`lowercase=True` in A2's NFC check vs. `lowercase=False` in A3, across 14 lines with embedded Latin acronyms) while preserving both outputs.
  - **Tokenizer & cost terminology:** I corrected loose "UTF-8 byte fallback" phrasing to poor byte-level BPE compression by an English-centric vocabulary, and separated FLORES-200 benchmark ratios (`tokens per parallel sentence`) from FLAM's unmeasured production cost.
- **Decisions I made:** Approved FLORES-200 `devtest` (`1,012` sentences across `eng`, `hin`, `kan`, `tam`), selected `tokens per parallel sentence` as the benchmark comparison metric, and chose `p50/p95 total tokens per completed turn by detected language` for production monitoring.

---

## 2026-12-11 — Part B: Serving Capacity & Throughput Audit (B1–B4) & Part C: Decision Memo

### Part B — Serving Capacity and Throughput Audit (B1–B4)
- **AI-assisted:** Antigravity derived KV-cache arithmetic, wrote and ran `b1-calculate-kv-cache.py`, `b2-throughput-anomaly.py`, and `b3-goodput-reconciliation.py`, and drafted `b1-kv-cache-capacity.md` and `b2-long-context-throughput-anomaly.md`–`b4-serving-stack-monitoring-counter.md`. ChatGPT helped review the capacity/goodput reasoning and instrumentation logic.
- **What I questioned and corrected:**
  - **KV-cache interpretation & residency:** Antigravity initially claimed all 13 rows validated the 25-sequence limit and called `batch_size - preempted_seqs` "resident sequences." I separated short-context (`768`-token) from long-context (`4,096`-token) validation, required showing both decimal-GB and binary-GiB conventions without assuming one, and qualified `batch_size - preempted_seqs` as consistent with—not defined as—residency.
  - **Burst wall-clock vs. request p95:** I caught that `e2e_ms_p95 ~ 122 s` conflated total two-wave burst time with per-request p95 latency, removed the numerical p95 prediction, and framed recomputation/swapping strictly as a likely mechanism.
  - **Conditional recomputation estimates:** In B4, I rejected treating `preempted_seqs * 3,584` as a guaranteed lower bound, reframing those numbers as conditional estimates, defining identical request/window scope, and adding a prefix-caching limitation.

### Part C — Product Decision Memo
- **AI-assisted:** ChatGPT helped evaluate option trade-offs and challenge assumptions; Antigravity verified the binomial p-value and reviewer-hour arithmetic, rendered `partC-product-decision/c1-conversational-indic-language-strategy.md` to PDF (`1` page), and drafted the memo.
- **What I questioned and corrected:**
  - **A100 vs. L4 separation & option framing:** I removed absolute claims that SFT or a $\le 1$B rewriter are impossible in two weeks and separated confirmed A100-80GB training hardware from unconfirmed serving hardware (labeling Part B's L4 as an assumption).
  - **Training-cost wording, reviewer scheduling & statistics:** I replaced `$0 training` shorthand with stating that no fine-tuning is required on the provided GPU allocation (monetary cost unspecified), made the Day 1–3 reviewer scheduling assumption explicit, clarified that ties count as non-wins, and qualified the $N=50$ binomial p-value as a single-reviewer internal gate.
- **Decisions I made:** Recommended **(c) prompt engineering only**, gating Hindi and Kannada on human review while keeping the other four languages provisional.

---

## Final Reflection

AI tools sped up script writing, arithmetic checks, and drafting, but they repeatedly overclaimed—turning metric mismatches into "bugs," conditional estimates into "lower bounds," and two-week risks into "impossibilities." Treating every AI output as a draft to be verified against the raw files and constraints was essential to keeping the audit defensible.
