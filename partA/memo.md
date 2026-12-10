# Part A4 — Tokenizer Audit Recommendation Memo

**To:** Leadership & Serving Engineering  
**Subject:** Do Not Budget 6× Indic Cost or Route Traffic Based on `REPORT_v0.md`

---

## 1. Problem

`REPORT_v0.md` recommends budgeting **6× serving cost** for Hindi and routing all Indic traffic to a separate model based on `fertility.py` (`gpt2` on 10 non-parallel sample sentences). That conclusion is unreliable for two reasons:

1. **Measurement & code flaws:** The 10-sentence starter samples are not parallel translations, `line.lower()` selectively inflates English `gpt2` tokens (`+3.45%` on FLORES-200) while leaving Indic scripts untouched, `line.split(" ")` creates empty word tokens on double spaces (`377` in FLORES Kannada), and unweighted macro-averaging differs from corpus token ratios (`sum(tokens) / sum(words)`).
2. **Wrong metrics & wrong tokenizer:** `tok/word` penalizes agglutinative languages (Kannada/Tamil have ~25% fewer words than English for the same meaning), `tok/char` counts Unicode code points rather than visual graphemes, and `gpt2` is an English-centric byte-level BPE tokenizer—so its token inflation reflects `gpt2`'s vocabulary, not an inherent property of Indian scripts.

## 2. Measured Evidence (FLORES-200 `devtest`, 1,012 Parallel Sentences)

| Tokenizer | `eng` tok/sent | `hin` tok/sent (vs `eng`) | `kan` tok/sent (vs `eng`) | `tam` tok/sent (vs `eng`) |
|---|---:|---:|---:|---:|
| `gpt2` (`50k` vocab) | 26.72 | 198.31 (**7.42×**) | 363.01 (**13.58×**) | 415.19 (**15.54×**) |
| `xlm-roberta-base` (`250k` vocab) | 30.30 | 37.77 (**1.25×**) | 40.97 (**1.35×**) | 40.86 (**1.35×**) |
| `sarvamai/sarvam-2b-v0.5` (`64k` vocab) | 31.05 | 35.13 (**1.13×**) | 37.70 (**1.21×**) | 35.95 (**1.16×**) |

- On `sarvamai/sarvam-2b-v0.5`, **tokens per parallel sentence** (comparing approximately equivalent semantic content) drops **5.64×** in Hindi, **9.63×** in Kannada, and **11.55×** in Tamil compared to `gpt2`, with zero `<unk>` tokens.
- Under `sarvamai/sarvam-2b-v0.5`, `tok/word` still makes Kannada look `1.65×` worse than English (`2.370` vs `1.435`) even though actual sentence token consumption is `1.21×` (`37.70` vs `31.05`).

## 3. Recommendation

- **Freeze the 6× budget and language-routing change** until we measure FLAM's actual deployed tokenizer (`FLM-4B-Instruct`, 128k vocab in `bench/model_spec.md`, which I could not benchmark here).
- **Use `tokens per parallel sentence` for offline cross-language tokenizer evaluation**, and do **not** route solely by language name—base routing on the deployed tokenizer's measured token ratio, latency, and output quality on real traffic.
- If `FLM-4B-Instruct` shows poor byte-level BPE compression of Indic text (like `gpt2`'s English-centric vocabulary), then adopting or routing Indic traffic to an Indic-aware tokenizer/model is justified; if it behaves like `sarvam-2b-v0.5` or `xlm-roberta-base` (~`1.1×–1.4×`), a separate Indic routing stack is unnecessary for token-cost reasons alone.

## 4. Limitations & Caveats

- **Domain mismatch:** FLORES-200 is formal Wikimedia prose (Wikinews/Wikivoyage/Wikijunior), not casual assistant chat or code-mixed Hinglish/Kanglish/Tanglish.
- **Tokenizer gap:** Sarvam's `1.13×–1.21×` ratios are benchmark results for Sarvam's tokenizer on FLORES-200, **not** FLAM's actual production cost ratios.
- **Output length:** Real serving cost depends on both input **and** generated output tokens (plus chat-template overhead), which an offline parallel corpus does not capture.

## 5. Next Steps & Production Monitoring Metric

- **Day-1 validation experiment:** Run `FLM-4B-Instruct`'s actual tokenizer on (a) our 1,012-sentence FLORES-200 corpus and (b) privacy-safe, approved samples of 1,000 production prompts + responses per language (`eng`, `hin`, `kan`, `tam`), comparing token distributions across similar task categories so language effects are not confounded with task-type or response-length differences.
- **One production metric to watch:** Track **p50 and p95 total tokens per completed turn (input + output) segmented by detected language**. As a proposed initial threshold requiring calibration against real traffic, if Hindi, Kannada, or Tamil turns exceed `1.5×–2.0×` English tokens per turn within comparable task categories, either the deployed tokenizer lacks Indic coverage or Indic responses are systematically over-generating—immediately flagging that this FLORES-200 benchmark underpredicted production cost.
