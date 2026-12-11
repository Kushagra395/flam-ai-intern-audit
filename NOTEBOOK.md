# Engineering Lab Notebook

This is a chronological log of my work on the FLAM AI Intern Assignment. Each experiment follows the structure: **Hypothesis -> Experiment -> Command -> Result -> Interpretation -> Revision**.

---

## 2026-12-10 — Project Initialization & Starter Kit Inspection

**Goal:** Understand the assignment requirements, inspect the original starter kit without modifying it, and set up a clean workspace.

**Observations from inspecting `starter_kit_original/`:**
- `fertility.py` supports `tiktoken` (`gpt2`) and HuggingFace `AutoTokenizer` (`hf:...`, with `add_special_tokens=False`). It strips lines, applies `NFC` normalization, lowercases text, splits on `" "`, and averages per-line `len(tokens)/len(words)` and `len(tokens)/len(line)`.
- `corpus_sample/eng_sample.txt` and `corpus_sample/hin_sample.txt` contain 10 lines each, and by inspection they do not appear to be parallel translations line-by-line (e.g., line 1 in English is about Bengaluru International Airport, while line 1 in Hindi is about morning tea).
- `REPORT_v0.md` reports Hindi fertility as 5.89x worse than English (7.45 vs 1.27 tok/word) and 7.0x worse per character (1.579 vs 0.226 tok/char) using `gpt2`, and concludes in Section 2 that longer prompts improve GPU utilization and that batch 48 will reach ~3200 tok/s.
- `bench/model_spec.md` describes `FLM-4B-Instruct` (4.2B dense, 28 layers, `d_model=3072`, 24 Q heads, 8 KV heads, `head_dim=128`, fp16 weights and KV cache) running on 1x NVIDIA L4 (24 GB, 300 GB/s) with `max_model_len=4096` and `gpu_memory_utilization=0.92`.
- `bench/bench_log.csv` has 13 rows covering `prompt_len=512` (`gen_len=256`, batch 1–64) and `prompt_len=3584` (`gen_len=512`, batch 4–48).

**Environment check:**
- Local Python is `3.14.3` with `tiktoken 0.14.0`, `torch 2.15.0`, `regex 2026.11.24`, and `numpy 2.4.4` installed. `transformers`, `datasets`, and `pandas` are not currently installed.

**Next:** Begin Chunk A1 (assemble and document the multilingual evaluation corpus).

---

## 2026-12-10 — Chunk A1: Multilingual Evaluation Corpus (FLORES-200)

**Hypothesis:** FLORES-200 `devtest` will give us an ungated, reproducible, 1,012-sentence parallel corpus across English, Hindi, Kannada, and Tamil without the non-parallelism issue in `starter_kit_original/corpus_sample/`.

**Experiment:**
- Checked `openlanguagedata/flores_plus` and `ai4bharat/IN22-Gen` first; both are gated on HuggingFace and require user authentication/terms approval.
- Selected Meta's public FLORES-200 archive (`https://dl.fbaipublicfiles.com/nllb/flores200_dataset.tar.gz`, `CC-BY-SA-4.0`) and wrote `partA-tokenizer-audit/scripts/a1-prepare-corpus.py` to download it to `partA-tokenizer-audit/data/raw/`, verify SHA-256, extract the 4 `devtest` files, apply only `strip()` + `NFC` normalization into `partA-tokenizer-audit/data/processed/`, and compute exact counts + deterministic spot-checks (`seed=42`).

**Command:**
```bash
python3 partA-tokenizer-audit/scripts/a1-prepare-corpus.py
```

**Result:**
- Archive downloaded: `25,585,843` bytes, SHA-256 `b8b0b76783024b85797e5cc75064eb83fc5288b41e9654dabc7be6ae944011f6`.
- Extracted and processed 1,012 aligned lines for each of `eng`, `hin`, `kan`, `tam`.
- `NFC` normalization modified 93 lines in `hin`, 7 in `kan`, 2 in `tam`, and 0 in `eng` (confirming raw Indic text contains non-NFC sequences).
- `strip()` modified 83 lines in `kan` and 18 in `hin`.
- Measured corpus sizes:
  - `eng`: 21,901 words | 131,966 codepoints | 131,966 graphemes | 132,096 UTF-8 bytes
  - `hin`: 25,643 words | 131,180 codepoints | 85,956 graphemes | 337,439 UTF-8 bytes
  - `kan`: 16,100 words | 138,027 codepoints | 90,371 graphemes | 375,341 UTF-8 bytes
  - `tam`: 16,775 words | 154,131 codepoints | 99,724 graphemes | 421,635 UTF-8 bytes
- Five deterministic spot-checks (`seed=42`, indices `25, 114, 281, 654, 759`) showed matching translations across all 4 languages, consistent with FLORES-200's line-by-line parallel structure (note: 5 spot-checks are a sanity check, not an exhaustive semantic audit of all 1,012 sentences).

**Interpretation:**
- The corpus is ready for A2/A3. Notice that Kannada and Tamil have ~25–26% fewer whitespace words than English (16,100 and 16,775 vs 21,901) due to agglutinative morphology, while Hindi has more whitespace words (25,643) and fewer grapheme clusters (85,956 vs 131,966 in English). This already hints why denominator choice in A3 will matter.
- Limitation: FLORES-200 is formal Wikimedia prose (Wikinews/Wikivoyage/Wikijunior), not casual chat or code-mixed Indian-language text.

**Next:** Wait for approval to begin Chunk A2 (audit `fertility.py`).

---

## 2026-12-10 — Chunk A2: Auditing `fertility.py`

**Goal:** Isolate and measure every suspected bug, conceptual flaw, and suspicious-but-harmless pattern in `starter_kit_original/fertility.py` without modifying the original file.

**Experiment:**
- Wrote `partA-tokenizer-audit/scripts/a2-audit-fertility.py` to run the untouched `starter_kit_original/fertility.py` via subprocess and compare single-variable changes on synthetic edge cases, `corpus_sample/`, and FLORES-200 `devtest` using `gpt2`.

**Command:**
```bash
python3 partA-tokenizer-audit/scripts/a2-audit-fertility.py
```

**Results & Interpretation:**
1. **H1 (`line.lower()`, line 60) — Code bug for raw-input auditing (pipeline-dependent):** On `"NASA and ISRO announced a joint mission update."`, lowercasing increases `gpt2` tokens from `10` to `11` (`1.250` -> `1.375` tok/word). On FLORES-200 `eng.txt`, it inflates English fertility from `1.244` to `1.287` (`+3.45%`) while leaving unicameral Indic scripts unchanged, understating `hin/eng` (`6.109x` vs `6.320x`). Whether this is a production bug depends on whether the intended serving pipeline intentionally lowercases user text, but for auditing raw case-sensitive inputs it distorts the English baseline.
2. **H2 (`line.split(" ")`, line 62) — Confirmed bug:** Double spaces create empty word strings. On `"Please keep the books  in the cupboard."`, `split(" ")` counts `8` words (`1.250`) vs `7` words (`1.429`). On FLORES-200 `kan.txt` (which has double-space lines), fertility is understated (`22.570` vs `23.019`, `-1.95%`).
3. **H3 (macro-average vs micro-average, lines 64–67) — Metric-definition mismatch (not a code bug):** The code accurately computes the unweighted mean of per-line ratios (`sum(T_i/W_i)/N`), whereas corpus-level token ratio (`sum(tokens)/sum(words)`) weights by word count (`1.287` vs `1.278` for `eng`; `22.570` vs `22.297` for `kan`).
4. **H4 (conceptual metric flaws) — Confirmed:** On FLORES-200 (no `.lower()`, `split()`, micro-average), `tok/word` says `kan` is `18.48x` English and `tam` is `20.28x`, whereas actual **tokens per parallel sentence** is `13.58x` (`kan`) and `15.54x` (`tam`), and `hin` is `7.42x` (vs `6.34x` in `tok/word`). Also `len(line)` counts Unicode code points rather than grapheme clusters (`\X`), understating per-visual-character density in Indic scripts by ~35%. Crucially, `hin` has *fewer* code points (`131,180`) and *34.9% fewer* graphemes (`85,956`) than `eng` (`131,966`), disproving `REPORT_v0.md`'s claim that Hindi's script has more characters.
5. **S1/S2 (harmless items):** `random.seed(1337)` / `import sys` is dead code with zero effect. `NFC` normalization changed `hin_Deva.devtest` by only `+221` tokens out of `200,475` (`+0.11%`) and is good canonicalization practice.

**Revision (A2 Verification Pass):**
- Reclassified macro-averaging (`sum(T_i/W_i)/N`) from "aggregation bug" to **metric-definition mismatch**: the code computes the unweighted mean of sentence ratios, whereas micro-averaging (`sum(T_i)/sum(W_i)`) measures aggregate tokens per whitespace word across the corpus (while actual serving token consumption is determined by total input and output tokens).
- Independently verified exact `gpt2` token split on `"NASA"` (`['NASA']` vs `['n', 'asa']`), exact empty-token counts from `split(" ")` (`377` in `flores_kan`, `100` in `flores_tam`, `6` in `flores_hin`), UAX #29 grapheme vs codepoint counts (`"प्रकोप"`: 6 codepoints vs 3 graphemes), and the reproducible `+221` token delta from `NFC` on raw `hin_Deva.devtest` (`200,475 -> 200,696`).

**Next:** Wait for approval to begin Chunk A3 (multi-tokenizer, multi-denominator analysis).

---

## 2026-12-10 — Chunk A3: Multi-Tokenizer & Multi-Denominator Analysis

**Hypothesis:** The `7.4x–15.5x` token overhead under `gpt2` stems from `gpt2`'s 50,257-token byte-level BPE vocabulary, whose merges were learned on an English-heavy corpus and therefore rarely merge Indic UTF-8 byte sequences beyond 1–2 bytes (`~0.98–1.00` tokens per UTF-8 byte in Kannada/Tamil). An Indic-aware tokenizer should collapse that gap dramatically, and `tok/word`, `tok/grapheme`, and `tok/byte` will disagree on relative cost because none of them compare approximately equivalent semantic content across languages.

**Experiment:**
- Created `.venv` with `tiktoken==0.14.0`, `transformers==5.27.0`, `tokenizers==0.23.3`, `sentencepiece==0.2.3`, `protobuf==7.37.0`, `regex==2026.12.8`.
- Selected `FacebookAI/xlm-roberta-base` (250,002 vocab, SentencePiece Unigram, 100 languages, MIT) and `sarvamai/sarvam-2b-v0.5` (64,128 vocab, Indic-specialized SentencePiece BPE for English + 10 Indian languages, ungated) alongside `gpt2` (50,257 vocab).
- Wrote and ran `partA-tokenizer-audit/scripts/a3-benchmark-tokenizers.py` on FLORES-200 `devtest` (`eng`, `hin`, `kan`, `tam`) with `NFC`, `lowercase=False`, `str.split()`, `add_special_tokens=False`, and micro-averaging.

**Command:**
```bash
.venv/bin/python partA-tokenizer-audit/scripts/a3-benchmark-tokenizers.py
```

**Result:**
- `gpt2` (`tok/sent` | `vs eng`): `eng=26.72` (`1.00x`), `hin=198.31` (`7.42x`), `kan=363.01` (`13.58x`), `tam=415.19` (`15.54x`).
- `FacebookAI/xlm-roberta-base`: `eng=30.30` (`1.00x`), `hin=37.77` (`1.25x`), `kan=40.97` (`1.35x`), `tam=40.86` (`1.35x`).
- `sarvamai/sarvam-2b-v0.5`: `eng=31.05` (`1.00x`), `hin=35.13` (`1.13x`), `kan=37.70` (`1.21x`), `tam=35.95` (`1.16x`).

**Interpretation:**
- `sarvamai/sarvam-2b-v0.5` cuts token counts by **5.64x** (`hin`), **9.63x** (`kan`), and **11.55x** (`tam`) compared to `gpt2`, despite having a 64k vocabulary (nearly 4x smaller than `xlm-roberta-base`), at a modest `+16.2%` cost on English (`31,421` vs `27,044`).
- `tokens per parallel sentence` is the primary comparison metric for this parallel corpus because parallel sentences provide approximately equivalent semantic content across languages; however, actual production serving cost must be estimated using FLAM's deployed tokenizer and real input/output traffic. Meanwhile, `tok/word` penalizes agglutinative Kannada/Tamil (`1.65x`/`1.51x` vs `1.21x`/`1.16x`), `tok/byte` makes Indic look artificially cheaper (`0.086–0.105` vs `0.238`), and `tok/grapheme` reflects script density rather than cost.

**Revision (A3 Verification Pass):**
- Reconciled the 8-token `gpt2` Hindi difference between A2 (`200,696` in `S2_nfc_normalization`) and A3 (`200,688` in `a3-benchmark-tokenizers.py`): both used identical NFC-normalized Hindi text (`proc == raw_nfc`), but A2's NFC check kept `lowercase=True` while A3 used `lowercase=False`. Fourteen FLORES Hindi lines contain embedded Latin acronyms (`GMT`, `USAF`, `DNA`, `pH`, etc.), producing the exact `+8` token delta.
- Verified HuggingFace commit SHAs (`FacebookAI/xlm-roberta-base`: `e73636d4f797dec63c3081bb6ed5c7b0bb3f2089`; `sarvamai/sarvam-2b-v0.5`: `72d6af25388ac29ae41475001d89bd4d9138ec40`), `0` `<unk>` tokens across all 4 languages, max sequence length `<= 125` (zero truncation), and `add_special_tokens=False`.
- Clarified in `partA-tokenizer-audit/a3-multilingual-tokenizer-benchmark.md` that Sarvam's `1.13x–1.21x` ratios are benchmark results on FLORES-200, not FLAM's actual production cost ratios (which require benchmarking `FLM-4B-Instruct`'s own 128k tokenizer on real traffic).

**Next:** Wait for approval to begin Chunk A4 (recommendation memo).

---

## 2026-12-10 — Chunk A4: Recommendation Memo

**Goal:** Synthesize A1–A3 evidence into a <=1-page memo (`partA-tokenizer-audit/a4-tokenizer-recommendation.md`) for leadership and serving engineering.

**Actions:**
- Wrote `partA-tokenizer-audit/a4-tokenizer-recommendation.md` (~450 words, fits within 1 page) separating measured FLORES-200 facts from recommendations and assumptions.
- Highlighted the `gpt2` vs `xlm-roberta-base` vs `sarvam-2b-v0.5` headline `tok/sent` numbers (`7.42x–15.54x` vs `1.25x–1.35x` vs `1.13x–1.21x`).
- Explicitly noted that `FLM-4B-Instruct`'s actual 128k tokenizer has not been tested here, recommended benchmarking it on FLORES-200 + 1,000 sampled production turns per language, and selected **p50/p95 total tokens per completed turn by detected language** as the production monitoring metric.

**Next:** Wait for approval to begin Part B (Capacity Reconciliation).

---

## 2026-12-11 — Part B1: KV-Cache Capacity Reconciliation

**Hypothesis:** Deriving KV-cache memory per token and per 4,096-token sequence from `starter_kit_original/bench/model_spec.md` will predict the exact concurrency ceiling where `preempted_seqs > 0` begins in `starter_kit_original/bench/bench_log.csv`.

**Method:**
- Derived `KV bytes/token = 2 (K,V) * 28 layers * 8 KV_heads * 128 head_dim * 2 bytes (fp16) = 114,688 bytes/token` (`112 KiB/token`), and `469,762,048 bytes` (`448 MiB`, `0.4375 GiB`, `0.4698 GB`) per 4,096-token sequence.
- Evaluated both decimal-GB (`24e9` VRAM, `8.4e9` weights, `1.6e9` overhead -> `12.08e9` bytes KV budget) and binary-GiB (`24 GiB` VRAM -> `28` or `29` sequences) interpretations in `partB-serving-capacity-throughput/scripts/b1-calculate-kv-cache.py`.

**Command:**
```bash
python3 partB-serving-capacity-throughput/scripts/b1-calculate-kv-cache.py
```

**Result:**
- Decimal-GB budget yields `25.715` 4,096-token sequences (**25** whole concurrent sequences).
- Checking against `bench_log.csv`:
  - Long-context (`prompt_len=3584, gen_len=512`, total `4096`): `batch=4, 8, 16, 24` match predicted `kv_cache_util` (`0.156, 0.311, 0.622, 0.933` vs `0.16, 0.31, 0.62, 0.93`, `preempted_seqs=0`). At `batch=32` and `48`, `kv_cache_util` plateaus at `0.97` and `preempted_seqs` jumps to `7` and `23`.
  - Short-context (`512+256=768`): stays unsaturated up to `batch=64` (`kv_cache_util=0.47` vs predicted `0.467`, `preempted_seqs=0`), so it corroborates the per-token KV size / ~12.08 GB budget in the unsaturated regime but does not test the 4,096-token concurrency limit.

**Interpretation:**
- The long-context rows are consistent with the decimal-GB estimate (**25** max concurrent 4,096-token sequences). Note that `model_spec.md` defines `preempted_seqs` as sequences preempted at least once, so `batch_size - preempted_seqs` (`25` in both `batch=32` and `batch=48`) is not by definition a direct count of simultaneously resident sequences, though it is consistent with a ~25-sequence residency ceiling alongside `kv_cache_util = 0.97` (`25 / 25.715 = 0.972`).

**Next:** Wait for review before starting B2.

---

## 2026-12-11 — Part B2: Long-Context Throughput Anomaly

**Hypothesis:** The throughput drop at `batch=32` and `batch=48` in the `prompt_len=3584, gen_len=512` sweep is driven by KV-cache saturation (`kv_cache_util = 0.97`) and scheduler preemption (`preempted_seqs = 7, 23`), and `reported_tok_s` includes both prompt and generated tokens.

**Method:**
- Wrote `partB-serving-capacity-throughput/scripts/b2-throughput-anomaly.py` to compare `reported_tok_s` against `(num_requests * (prompt_len + gen_len)) / wall_clock_s` and `(num_requests * gen_len) / wall_clock_s` across all 13 rows of `bench_log.csv`, and to inspect latency/preemption columns across the `3584/512` sweep.

**Command:**
```bash
python3 partB-serving-capacity-throughput/scripts/b2-throughput-anomaly.py
```

**Result:**
- Across all 13 rows, `reported_tok_s` matches `(in + out) / wall_clock_s` within `±0.19 tok/s`.
- In the `3584/512` sweep, `reported_tok_s` peaks at `batch=24` (`1,607.4 tok/s`, `preempted_seqs=0`, `kv_cache_util=0.93`, `ttft_ms_p50=500.5 ms`) and drops at `batch=32` (`1,384.0 tok/s`, `-13.9%`, `preempted_seqs=7`, `kv_cache_util=0.97`, `ttft_ms_p50=636.9 ms`) and `batch=48` (`1,298.5 tok/s`, `-19.2%`, `preempted_seqs=23`, `kv_cache_util=0.97`, `ttft_ms_p50=955.4 ms`).

**Interpretation:**
- Exceeding the ~25-sequence KV-cache ceiling is strongly correlated with preemptions and the throughput drop; eviction-driven prefill recomputation or CPU-GPU KV swapping is the likely mechanism (distinguishing them requires a serving-stack counter in B4).
- Capping `max_num_seqs = 24` (queuing excess requests into two clean 24-sequence waves for a 48-request burst) is predicted to cut total burst wall-clock time from `151.41 s` to `~122.32 s` (`-19.2%`), raise combined throughput from `1,298.5` to `~1,607.3 tok/s` (`+23.8%`), and raise output throughput from `162.3` to `~200.9 tok/s` (`+23.8%`), with `0` preemptions. Per-request `e2e_ms_p95` under queueing cannot be reliably predicted from `wall_clock_s` alone (logged `e2e_ms_p95 = 69.22 s` at `batch=24` already exceeds `wall_clock_s = 61.16 s`) and must be measured in a controlled test.

**Next:** Wait for review before starting B3.

---

## 2026-12-11 — Part B3: Goodput Reconciliation

**Hypothesis:** `REPORT_v0.md`'s two claims (longer prompts improve throughput; batch 48 reaches ~3,200 tok/s) both stem from reading `reported_tok_s` (combined input+output tokens/s) as if it were generated output goodput, and linearly extrapolating past the 25-sequence KV-cache ceiling.

**Method:**
- Wrote `partB-serving-capacity-throughput/scripts/b3-goodput-reconciliation.py` to compare batch 16 (`512/256` vs `3584/512`), batch 24 vs batch 48, and derive honest output goodput for `batch=24 (3584/512)` via two independent methods: `(24 * 512) / wall_clock_s` and `reported_tok_s * (512 / (3584 + 512))`.

**Command:**
```bash
python3 partB-serving-capacity-throughput/scripts/b3-goodput-reconciliation.py
```

**Result:**
- Batch 16 output goodput: `294.46 tok/s` (`512/256`) vs `163.94 tok/s` (`3584/512`) -> **`-44.3%`** lower output goodput on long prompts, despite `reported_tok_s` rising `+48.5%` (`883.2 -> 1311.4`).
- Batch 24 (`3584/512`) honest goodput:
  - Method 1: `(24 * 512) / 61.16 = 200.9156 tok/s`
  - Method 2: `1607.4 * (512 / 4096) = 200.9250 tok/s` (0.0047% rounding diff).
- Batch 48 (`3584/512`): `reported_tok_s = 1298.5` (`162.31` output tok/s, `23` preemptions) vs `REPORT_v0.md`'s `~3200 tok/s` claim.

**Interpretation:**
- `reported_tok_s` includes parallel prefill tokens, which inflates long-prompt numbers (`8x` higher than output goodput at `3584/512`). Capacity planning should use `~200.9 output tok/s` at `batch=24` rather than extrapolating `reported_tok_s` linearly.
- *Documentation note:* Qualified `partB-serving-capacity-throughput/b3-throughput-vs-output-goodput.md` to state that lower output goodput (`163.9` vs `294.5 tok/s`) and higher ITL (`77.20` vs `48.33 ms`) in the `3584/512` sweep are consistent with additional KV-cache/decode overhead, without claiming KV-cache size is the sole cause since `prompt_len` and `gen_len` both differ between sweeps.

**Next:** Wait for review before starting B4.

---

## 2026-12-11 — Part B4: Serving-Stack Counter Selection

**Goal:** Identify one primary serving-stack counter to confirm the B2 mechanism and distinguish KV eviction + prefill recomputation from CPU-GPU KV swapping.

**Reasoning:**
- Selected **Recomputed Prefill Tokens** (`engine_processed_prompt_tokens - submitted_prompt_tokens`, unit: `tokens` or ratio to submitted prompt tokens), segmented by `batch_size` and `prompt_len`, with both terms measured over the same request scope and window (`submitted_prompt_tokens` counts each original prompt once; `engine_processed_prompt_tokens` includes repeated prefills). Neither counter is confirmed to exist in FLAM's current stack.
- At `batch=24` (`3584/512`, `preempted_seqs=0`), expected recomputed tokens = `0` (`1.00x` submitted).
- At `batch=32` (`preempted_seqs=7`) and `batch=48` (`preempted_seqs=23`), under the conditional assumption of 1x full `3,584`-token recomputation per preempted sequence, recomputed tokens would be `~25,088` (`~1.22x`) and `~82,432` (`~1.48x`)—though actual values could be higher, lower, or `0` depending on scheduler behavior.
- A zero recomputation count (if properly instrumented) weakens the recomputation hypothesis without automatically proving CPU-GPU swapping; a secondary diagnostic (**KV-cache CPU-GPU swap bytes**, in `bytes`/`GB`) is needed to test for swapping, and if both are `0`, the cause remains unresolved by these counters.

**Next:** Wait for review of B4 (and Part B overall) before starting Part C.

---

## 2026-12-11 — Part C: Decision Memo (Conversational Indian Languages)

**Goal:** Evaluate three paths — (a) SFT on synthetic pairs, (b) $\le 1$B inference-time rewriter, (c) prompt engineering only — under tight constraints (1× A100-80GB for 2 weeks, 1 Hindi+Kannada reviewer at 10 h/week, 3-week launch review, \$0 API budget).

**Analysis & Arithmetic:**
- **Option comparison:** SFT (a) and a $\le 1$B rewriter (b) may be technically possible on 1× A100-80GB in 2 weeks, but carry higher delivery risk under a \$0 API budget and 10 h/week of Hindi+Kannada review (plus extra latency, deployment complexity, and semantic-preservation risk for the rewriter; if production serves on Part B's 24 GB L4, extra VRAM is also a risk). Prompt engineering (c) is preferred for lowest implementation risk, Day-1 feedback, and instant rollback.
- **Eval token estimate (not measured runtime):** `50 prompts/lang * 6 langs * 2 configs * (150 in + 100 out) = 150,000 tokens`.
- **Reviewer capacity:** `100 blind pairs (50 Hin + 50 Kan) * 2 min = 3.33 h` + `1.5 h` calibration (Day 1) + `1.0 h` failure review (Day 3) = `5.83 h` out of Week 1's `10 h` budget (meeting the Day-3 gate assumes the reviewer can schedule those `5.83 h` within Days 1–3).
- **Threshold check:** At $N = 50$, `>= 70%` (`>= 35/50`, where ties count as non-wins, making the test conservative) has one-sided binomial $p = 0.0033$ under 50 independent trials, no ties, and $50\%$ null probability; because there is only one reviewer, this is an internal decision gate rather than population-wide statistical proof. `>= 95%` meaning preservation requires `>= 48/50` intact with `0` critical errors.

**Decision & Revisions:**
- Recommend **(c) Prompt engineering only**, gating **Hindi and Kannada** on passing Day 1–3 human evaluation and keeping **Tamil, Telugu, Bengali, and Marathi** strictly provisional until native-speaker validation is staffed.
- Revised `partC-product-decision/c1-conversational-indic-language-strategy.md` to avoid claiming SFT/rewriter are impossible, separate A100-80GB (dev/training) from unconfirmed serving hardware (L4 from Part B labeled as an assumption), state that no fine-tuning/training is required on the provided GPU allocation (whose monetary cost is unspecified), qualify the single-reviewer binomial gate, structure the Day 1–3 schedule, and verify `<= 1` page via PDF rendering.

**Next:** Wait for review of Part C before committing/pushing.
