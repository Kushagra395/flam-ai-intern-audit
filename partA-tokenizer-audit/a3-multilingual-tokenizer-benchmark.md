# Part A3 — Corrected Multi-Tokenizer & Multi-Denominator Analysis

## 1. Tokenizer Selection & Justification

To separate **script properties** from **tokenizer vocabulary design**, I evaluated three open, ungated tokenizers on the exact same 1,012-sentence FLORES-200 `devtest` corpus (`eng`, `hin`, `kan`, `tam`):

| Tokenizer | Type | Vocab Size | Commit SHA / Version | Language / Indic Coverage | License & Access | Why Included |
|---|---|---:|---|---|---|---|
| `gpt2` (`tiktoken`) | Byte-level BPE | 50,257 | `tiktoken==0.14.0` | English-centric (no dedicated Indic merges) | MIT / built-in | Baseline from `REPORT_v0.md` |
| `FacebookAI/xlm-roberta-base` | SentencePiece Unigram | 250,002 | `e73636d4f797dec63c3081bb6ed5c7b0bb3f2089` | 100 languages incl. `en`, `hi`, `kn`, `ta` (`0` `<unk>` tokens) | MIT / ungated | General-purpose multilingual baseline (also referenced in `fertility.py`) |
| `sarvamai/sarvam-2b-v0.5` | SentencePiece BPE (`LlamaTokenizer`) | 64,128 | `72d6af25388ac29ae41475001d89bd4d9138ec40` | English + 10 Indian languages incl. `hi`, `kn`, `ta` (`0` `<unk>` tokens) | Custom (`other`) / ungated | Indic-specialized LLM tokenizer |

**Controlled setup:** All runs used `.venv/bin/python partA-tokenizer-audit/scripts/a3-benchmark-tokenizers.py` (`transformers==5.27.0`, `tokenizers==0.23.3`, `sentencepiece==0.2.3`, `regex==2026.12.8`) with `NFC`-normalized text, **no** lowercasing (`lowercase=False`), `str.split()` for whitespace words, `regex.findall(r"\X", line)` for UAX #29 grapheme clusters, `add_special_tokens=False`, no padding, and no truncation (max observed sequence length was `125` tokens on `xlm-roberta-base` `kan` vs `model_max_length=512`, and `122` on `sarvam-2b-v0.5` `kan`). `unk_token` count was `0` across all four languages for both HuggingFace tokenizers.

**Note on A2 vs A3 `gpt2` Hindi token count (`200,696` vs `200,688`):** Both runs used the exact same 1,012 NFC-normalized Hindi sentences (`proc == raw_nfc`). In A2 (`S2_nfc_normalization`), `a2-audit-fertility.py` kept `lowercase=True` (matching `fertility.py`) to isolate *only* the effect of `NFC`, yielding `200,696` tokens. In A3, `a3-benchmark-tokenizers.py` used `lowercase=False` (the fixed pipeline), yielding `200,688` tokens (`-8` tokens). The 8-token difference comes from 14 FLORES Hindi lines containing embedded Latin acronyms/units (`GMT`, `ASUS Eee PC`, `TMZ`, `UTC`, `USAF`, `XVI`, `DNA`, `pH`, `PALM`, `ZMapp`, `Nu`). Both results are valid for their respective configurations and preserved as-is.

---

## 2. Measured Results (FLORES-200 `devtest`, 1,012 Parallel Sentences)

Full machine-readable outputs are in `partA-tokenizer-audit/results/a3_tokenizer_comparison.json` and `partA-tokenizer-audit/results/a3_tokenizer_comparison.csv`.

| Tokenizer | Lang | Total Tokens | Tok / Sentence | Tok / Word | Tok / Grapheme | Tok / UTF-8 Byte | Ratio vs Eng (Sent) | Ratio vs Eng (Word) |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| `gpt2` | `eng` | 27,044 | 26.72 | 1.235 | 0.205 | 0.205 | 1.00× | 1.00× |
| `gpt2` | `hin` | 200,688 | 198.31 | 7.826 | 2.335 | 0.595 | 7.42× | 6.34× |
| `gpt2` | `kan` | 367,366 | 363.01 | 22.818 | 4.065 | 0.979 | 13.58× | 18.48× |
| `gpt2` | `tam` | 420,171 | 415.19 | 25.047 | 4.213 | 0.997 | 15.54× | 20.28× |
| `FacebookAI/xlm-roberta-base` | `eng` | 30,661 | 30.30 | 1.400 | 0.232 | 0.232 | 1.00× | 1.00× |
| `FacebookAI/xlm-roberta-base` | `hin` | 38,221 | 37.77 | 1.490 | 0.445 | 0.113 | 1.25× | 1.06× |
| `FacebookAI/xlm-roberta-base` | `kan` | 41,459 | 40.97 | 2.575 | 0.459 | 0.111 | 1.35× | 1.84× |
| `FacebookAI/xlm-roberta-base` | `tam` | 41,354 | 40.86 | 2.465 | 0.415 | 0.098 | 1.35× | 1.76× |
| `sarvamai/sarvam-2b-v0.5` | `eng` | 31,421 | 31.05 | 1.435 | 0.238 | 0.238 | 1.00× | 1.00× |
| `sarvamai/sarvam-2b-v0.5` | `hin` | 35,554 | 35.13 | 1.387 | 0.414 | 0.105 | 1.13× | 0.97× |
| `sarvamai/sarvam-2b-v0.5` | `kan` | 38,153 | 37.70 | 2.370 | 0.422 | 0.102 | 1.21× | 1.65× |
| `sarvamai/sarvam-2b-v0.5` | `tam` | 36,386 | 35.95 | 2.169 | 0.365 | 0.086 | 1.16× | 1.51× |

### Tokenizer-to-Tokenizer Token Reduction vs `gpt2`
- **Hindi:** `200,688` (`gpt2`) $\to$ `38,221` (`xlm-roberta-base`, **5.25× fewer**) $\to$ `35,554` (`sarvam-2b-v0.5`, **5.64× fewer**).
- **Kannada:** `367,366` (`gpt2`) $\to$ `41,459` (`xlm-roberta-base`, **8.86× fewer**) $\to$ `38,153` (`sarvam-2b-v0.5`, **9.63× fewer**).
- **Tamil:** `420,171` (`gpt2`) $\to$ `41,354` (`xlm-roberta-base`, **10.16× fewer**) $\to$ `36,386` (`sarvam-2b-v0.5`, **11.55× fewer**).
- **English trade-off:** `sarvam-2b-v0.5` uses `+16.2%` more English tokens than `gpt2` (`31,421` vs `27,044`), plausibly because a 64k vocabulary shared across 11 languages allocates fewer merges to English than an English-only 50k vocabulary (though we did not inspect Sarvam's merge table directly).

---

## 3. Denominator Comparison

| Denominator | What It Holds Constant | Why It Misleads Cross-Language Cost Decisions |
|---|---|---|
| **Tokens per parallel sentence** | **Semantic content** (approximately equivalent meaning across languages) | Best proxy for per-request cost; requires a parallel corpus and can vary by domain. |
| **Tokens per whitespace word** | Whitespace-delimited word boundaries | Fails across morphological types: under `sarvam-2b-v0.5`, Kannada (`2.370`) looks `1.65×` worse than English (`1.435`), even though Kannada only needs `1.21×` as many tokens per sentence (`37.70` vs `31.05`). |
| **Tokens per grapheme cluster** | Visual character units (`\X`) | Indic scripts pack more semantic content into fewer grapheme clusters (`85.9k–99.7k` vs `132.0k` in English), making Indic `tok/grapheme` look `1.53×–1.77×` higher under `sarvam-2b-v0.5` when actual sentence token cost is only `1.13×–1.21×`. |
| **Tokens per UTF-8 byte** | Raw byte length | Indic code points take 3 UTF-8 bytes vs 1 byte for ASCII, making Indic `tok/byte` (`0.086–0.105`) look *2.3×–2.8× better* than English (`0.238`) even though Indic sentences still use `1.13×–1.21×` more tokens. |

---

## 4. Which Single Metric Should Drive Routing and Cost Decisions?

**Recommendation (for cross-language benchmark comparison): `tokens per parallel sentence` (semantic-equivalent token count).**

- **Holds meaning approximately constant:** Unlike words, graphemes, or UTF-8 bytes, parallel sentences express approximately equivalent semantic content across languages.
- **Refutes `REPORT_v0.md`'s script claim:** Under an Indic-aware tokenizer (`sarvamai/sarvam-2b-v0.5`), the cross-language token multiplier on FLORES-200 is **`1.13×` for Hindi, `1.16×` for Tamil, and `1.21×` for Kannada** — proving that `REPORT_v0.md`'s `6×` figure was an artifact of poor byte-level BPE compression of Indic text by `gpt2`'s English-centric vocabulary, not an inherent property of Indian scripts.
- **Distinction from actual production serving cost:** `tokens per parallel sentence` on FLORES-200 is the right **controlled benchmark metric**, but it is **not** FLAM's actual production cost ratio. Production serving cost must be estimated using **FLAM's deployed model tokenizer** (e.g., `FLM-4B-Instruct`, 128k vocab in `bench/model_spec.md`, which is not available in this audit) and **real production input + output token distributions** (including chat templates, system prompts, and casual/code-mixed user text). Thus, Sarvam's `1.13×–1.21×` ratios illustrate what an Indic-aware tokenizer achieves on FLORES-200, not FLAM's unmeasured production cost.
- **Key limitation:** Offline parallel benchmarks (FLORES-200 formal Wikimedia prose) do not exist for live production traffic. In production, FLAM should log **mean tokens per completed request/turn by detected language** using the deployed tokenizer and periodically calibrate against a domain-matched parallel sample.
