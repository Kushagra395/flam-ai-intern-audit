# Part A2 — Audit of `starter_kit_original/fertility.py`

Every claim below was tested in isolation using `partA-tokenizer-audit/scripts/a2-audit-fertility.py` (with `starter_kit_original/fertility.py` kept untouched). Full JSON outputs are saved in `partA-tokenizer-audit/results/a2_audit_results.json`.

---

## 1. How `fertility.py` Works (Line-by-Line Summary)

- **Lines 28–38 (`load_tokenizer`):** Loads either a HuggingFace `AutoTokenizer` (`hf:<repo_id>`, calling `tok.encode(s, add_special_tokens=False)`) or a `tiktoken` encoding (default `gpt2`, calling `enc.encode`).
- **Lines 41–51 (`read_lines`):** Reads UTF-8 lines, strips leading/trailing whitespace (`raw.strip()`), skips empty lines, and applies `unicodedata.normalize("NFC", line)`.
- **Lines 54–67 (`analyze`):** Loops over lines, lowercases each line (`line.lower()`), tokenizes it, splits words on single ASCII space (`line.split(" ")`), sets `chars = len(line)` (Unicode code points), computes `len(tokens) / len(words)` and `len(tokens) / chars` per line, and returns the unweighted arithmetic mean across lines.
- **Lines 70–103 (`main`):** Parses repeatable `--corpus LANG=PATH` arguments, runs `analyze`, and prints fertility ratios relative to the first `--corpus` language.

---

## 2. Confirmed Code Bugs

### Bug 1: `line.lower()` selectively alters English while leaving Indic scripts unchanged (`fertility.py:60`)

| Field | Detail |
|---|---|
| **Hypothesis** | Lowercasing before tokenization distorts case-sensitive BPE tokenizers (like `gpt2`) on Latin text while having zero effect on unicameral Indic scripts. |
| **Evidence** | Line 60 executes `line = line.lower()`. English uses bicameral casing (e.g., `"NASA"`, `"ISRO"`, sentence-initial capitals), whereas Devanagari, Kannada, and Tamil have no case distinction. |
| **Command** | `python3 partA-tokenizer-audit/scripts/a2-audit-fertility.py` (section `H1_lowercasing`) |
| **Original result** | Synthetic (`"NASA and ISRO announced a joint mission update."`): `11` tokens (`1.375` tok/word).<br>`corpus_sample`: `eng = 1.265`, `hin = 7.448`, ratio = `5.887×`.<br>FLORES-200 `devtest`: `eng = 1.287`, `hin = 7.865`, ratio = `6.109×`. |
| **Corrected result** | Synthetic (no `.lower()`): `10` tokens (`1.250` tok/word).<br>`corpus_sample` (no `.lower()`): `eng = 1.229`, `hin = 7.448`, ratio = `6.059×`.<br>FLORES-200 `devtest` (no `.lower()`): `eng = 1.244`, `hin = 7.865`, ratio = `6.320×`. |
| **Delta** | On FLORES-200, `line.lower()` inflates English fertility by `+0.043` (`+3.45%`) and **understates** the `hin/eng` ratio by `-0.211×` (`6.109×` vs `6.320×`). |
| **Conclusion** | **Confirmed code bug for raw-input auditing.** `gpt2` is case-sensitive: `"NASA"` is a single token (`['NASA', ' and', ' IS', 'RO', ...]`, 10 tokens), whereas `"nasa"` splits into `['n', 'asa', ...]` (11 tokens). Unless the production serving pipeline intentionally lowercases all user prompts before tokenization, `.lower()` distorts the English baseline while leaving unicameral Indic scripts untouched. |

### Bug 2: `line.split(" ")` creates empty word tokens on consecutive spaces (`fertility.py:62`)

| Field | Detail |
|---|---|
| **Hypothesis** | Splitting on `" "` instead of `split()` counts empty strings when a sentence contains double spaces, inflating the word denominator and understating fertility. |
| **Evidence** | Line 62 uses `line.split(" ")`. Double spaces exist in `eng_sample.txt` (line 7), `hin_sample.txt` (line 10), and FLORES-200 `kan.txt` (e.g., line 281). |
| **Command** | `python3 partA-tokenizer-audit/scripts/a2-audit-fertility.py` (section `H2_split_space`) |
| **Original result** | Synthetic (`"Please keep the books  in the cupboard."`): `8` words, fertility `1.250`.<br>`corpus_sample`: `eng = 1.265`, `hin = 7.448`.<br>FLORES-200 `devtest`: `eng = 1.287`, `hin = 7.865`, `kan = 22.570`, `tam = 25.127`. |
| **Corrected result** | Synthetic (`split()`): `7` words, fertility `1.429`.<br>`corpus_sample` (`split()`): `eng = 1.283`, `hin = 7.598`.<br>FLORES-200 `devtest` (`split()`): `eng = 1.287`, `hin = 7.867`, `kan = 23.019`, `tam = 25.252`. |
| **Delta** | `split(" ")` **understates** fertility by `-0.179` (`-12.5%`) on the synthetic line, `-0.150` (`-1.97%`) on `hin_sample.txt`, and `-0.449` (`-1.95%`) on FLORES-200 Kannada (`377` empty word tokens: `16,477` vs `16,100` words; Tamil has `100` empty tokens: `16,875` vs `16,775`). |
| **Conclusion** | **Confirmed code bug.** Using `line.split()` eliminates spurious empty tokens from consecutive whitespace. |

---

## 3. Confirmed Conceptual / Metric-Definition Problems

### Metric-Definition Mismatch: Unweighted macro-average of per-line ratios vs corpus-level micro-average (`fertility.py:64–67`)

| Field | Detail |
|---|---|
| **Hypothesis** | Averaging `len(tokens)/len(words)` across sentences weights short and long sentences equally instead of weighting by total tokens/words (`sum(tokens)/sum(words)`). |
| **Evidence** | Lines 64–67 append per-line ratios and divide by `n = len(per_line_fertility)`. |
| **Command** | `python3 partA-tokenizer-audit/scripts/a2-audit-fertility.py` (section `H3_macro_vs_micro`) |
| **Original result** | `corpus_sample` (macro): `eng = 1.265`, `hin = 7.448` (ratio `5.887×`).<br>FLORES-200 `devtest` (macro): `eng = 1.287`, `hin = 7.865`, `kan = 22.570`, `tam = 25.127`. |
| **Corrected result** | `corpus_sample` (micro): `eng = 1.253`, `hin = 7.403` (ratio `5.908×`).<br>FLORES-200 `devtest` (micro): `eng = 1.278`, `hin = 7.825`, `kan = 22.297`, `tam = 24.900`. |
| **Delta** | Macro-averaging differs from micro-averaging by `+0.72%` (`eng`), `+0.52%` (`hin`), `+1.22%` (`kan`), and `+0.91%` (`tam`) on FLORES-200. |
| **Conclusion** | **Metric-definition mismatch (not a code bug).** The code accurately computes the unweighted mean of sentence-level ratios ($\frac{1}{N}\sum T_i/W_i$), which answers "what is the expected fertility of a random sentence?" However, for serving-cost and capacity planning, total tokens across the corpus ($\sum T_i / \sum W_i$, micro-average) is the relevant quantity. |

### Conceptual Flaw 1: `tok/word` (fertility) fails to hold semantic content constant across languages

| Field | Detail |
|---|---|
| **Hypothesis** | Even when computed cleanly (`no .lower()`, `split()`, micro-average), tokens per whitespace word is an unfair cross-language cost metric because languages pack different amounts of meaning into a whitespace-delimited word. |
| **Evidence** | In FLORES-200 `devtest` (1,012 parallel sentences), Kannada (`16,100` words) and Tamil (`16,775` words) have ~25% fewer whitespace words than English (`21,901`), while Hindi has more (`25,643`), due to agglutinative morphology vs. analytic spacing. |
| **Command** | `python3 partA-tokenizer-audit/scripts/a2-audit-fertility.py` (section `H4_conceptual_metrics`) |
| **Original result** | Using `tok/word` ratio vs English on FLORES-200 (`gpt2`): `hin = 6.34×`, `kan = 18.48×`, `tam = 20.28×`. |
| **Corrected result** | Using **tokens per parallel sentence** (holding meaning constant) vs English: `hin = 7.42×` (`198.3` vs `26.7` tok/sent), `kan = 13.58×` (`363.0` tok/sent), `tam = 15.54×` (`415.2` tok/sent). |
| **Delta** | `tok/word` **overstates** Kannada's relative token cost by `+36.03%` (`18.478×` vs `13.584×`) and Tamil's by `+30.56%` (`20.284×` vs `15.537×`), while **understating** Hindi's by `-14.59%` (`6.338×` vs `7.421×`). |
| **Conclusion** | **Confirmed conceptual flaw.** `fertility.py` computes `tok/word` accurately once the two confirmed code bugs are fixed and an aggregation metric is explicitly selected, but `tok/word` is the wrong denominator for cross-language serving cost. |

### Conceptual Flaw 2: `tok/char` uses `len(line)` (Unicode code points), not grapheme clusters, and misdiagnoses the cause of Hindi token inflation

| Field | Detail |
|---|---|
| **Hypothesis** | `len(line)` counts Unicode code points rather than visual characters (grapheme clusters), and `REPORT_v0.md` wrongly concludes from `tok/char` that Hindi simply has more characters per word. |
| **Evidence** | Indic abugidas represent consonant-vowel clusters as multiple code points (base + virama + matra). For example, `"प्रकोप"` has `6` Unicode code points (`len()`) vs `3` grapheme clusters (`regex.findall(r"\X", ...)`), and `"ಸಾಂಕ್ರಾಮಿಕ"` has `10` code points vs `5` grapheme clusters. On FLORES-200 `devtest`, Hindi has `131,180` code points (`85,956` grapheme clusters) vs English's `131,966` code points (`131,966` grapheme clusters). |
| **Command** | `python3 partA-tokenizer-audit/scripts/a2-audit-fertility.py` (section `H4_conceptual_metrics`) |
| **Original result** | `tok/codepoint` (`len(line)`): `eng = 0.205` (`1.00×`), `hin = 1.530` (`7.47×`), `kan = 2.662` (`12.99×`), `tam = 2.726` (`13.30×`). |
| **Corrected result** | `tok/grapheme` (`\X`): `eng = 0.205` (`1.00×`), `hin = 2.335` (`11.39×`), `kan = 4.065` (`19.84×`), `tam = 4.213` (`20.56×`). |
| **Delta** | Using code points instead of grapheme clusters **understates** per-visual-character token density by `-34.47%` in Hindi (`1.530` vs `2.335`), `-34.53%` in Kannada (`2.662` vs `4.065`), and `-35.30%` in Tamil (`2.726` vs `4.213`). |
| **Conclusion** | **Confirmed conceptual flaw.** Contrary to `REPORT_v0.md`, Hindi actually has *fewer* code points and *34.9% fewer* grapheme clusters than English for the same 1,012 sentences; the 7.42× token cost under `gpt2` reflects poor byte-level BPE compression of Indic text by an English-centric vocabulary, not Hindi having more characters. |

---

## 4. Suspicious-Looking Behaviour That Is Harmless / Correct

### Harmless Item 1: `unicodedata.normalize("NFC", line)` (`fertility.py:49`)

| Field | Detail |
|---|---|
| **Hypothesis** | Applying `NFC` normalization might alter Indic script text or distort token counts. |
| **Evidence** | In A1, `NFC` modified 93 lines of raw FLORES-200 `hin_Deva.devtest`. |
| **Command** | `python3 partA-tokenizer-audit/scripts/a2-audit-fertility.py` (section `S2_nfc_normalization`) |
| **Original result** | Raw `hin_Deva.devtest` (no NFC): `200,475` tokens, fertility `7.8564`, `tok/char = 1.5290`. |
| **Corrected result** | With `NFC`: `200,696` tokens, fertility `7.8651`, `tok/char = 1.5293`. |
| **Delta** | `+221` tokens (`+0.11%`), `+0.0087` fertility. |
| **Conclusion** | **Harmless and good practice.** `NFC` canonicalizes visually identical decomposed Unicode sequences so tokenizers treat equivalent strings consistently, with negligible impact on aggregate metrics. |

### Harmless Item 2: Unused `import sys` and `random.seed(1337)` (`fertility.py:21–25`)

- **Observation:** `sys` and `random` are imported and `random.seed(1337)` is called, though no randomness or `sys` calls occur anywhere in `fertility.py`.
- **Conclusion:** **Harmless dead code.** It has zero effect on tokenization, denominators, or reported numbers (verified by deterministic re-runs of `fertility.py`).
