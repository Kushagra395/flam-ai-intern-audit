# Part A1 — Multilingual Evaluation Corpus Notes

## 1. Dataset Selection & Provenance

- **Dataset:** FLORES-200 (`devtest` split)
- **Source URL:** `https://dl.fbaipublicfiles.com/nllb/flores200_dataset.tar.gz`
- **Archive Size:** 25,585,843 bytes (~24.4 MiB)
- **Archive SHA-256:** `b8b0b76783024b85797e5cc75064eb83fc5288b41e9654dabc7be6ae944011f6`
- **License:** Creative Commons Attribution-ShareAlike 4.0 International (`CC-BY-SA-4.0`, https://creativecommons.org/licenses/by-sa/4.0/)
- **Attribution:** Meta AI / No Language Left Behind (NLLB) team, *FLORES-200* evaluation benchmark (`facebookresearch/flores`). Because `CC-BY-SA-4.0` requires attribution and ShareAlike on redistributed derivatives, the raw 25.6 MB archive is excluded from Git via `.gitignore` and can be re-fetched deterministically with `partA-tokenizer-audit/scripts/a1-prepare-corpus.py`, while the 4 extracted `devtest` files and metadata carry full attribution here.

### Why FLORES-200 `devtest`?
- **True sentence alignment:** Unlike `starter_kit_original/corpus_sample/`, where `eng_sample.txt` and `hin_sample.txt` are not parallel translations, FLORES-200 `devtest` provides 1,012 human-translated sentences aligned line-by-line across all target languages.
- **Language coverage:** Includes English (`eng_Latn`), Hindi (`hin_Deva`), and two Dravidian languages — Kannada (`kan_Knda`) and Tamil (`tam_Taml`).
- **Ungated reproducibility:** The official Meta archive is public without HuggingFace gating/tokens (unlike `openlanguagedata/flores_plus` or `ai4bharat/IN22-Gen`), so anyone can reproduce the exact download.
- **Corpus size (1,012 sentences per language):** ~100× larger than the 10-sentence starter samples, large enough to stabilize per-sentence and corpus-level ratios while remaining fast to tokenize locally.

## 2. Preprocessing

Raw files are preserved untouched in `partA-tokenizer-audit/data/raw/flores200_devtest/`. Minimal preprocessing was applied into `partA-tokenizer-audit/data/processed/{eng,hin,kan,tam}.txt`:
1. Strip leading/trailing whitespace (`line.strip()`).
2. Normalize Unicode to `NFC` (`unicodedata.normalize("NFC", line)`).
3. **No** lowercasing and **no** internal whitespace collapsing were applied to the stored files so that Part A2 can independently measure the effect of those operations in `fertility.py`.

Lines modified during preprocessing:
- `eng`: 0 stripped, 0 changed by NFC
- `hin`: 18 stripped, 93 changed by NFC
- `kan`: 83 stripped, 7 changed by NFC
- `tam`: 0 stripped, 2 changed by NFC

## 3. Measured Corpus Statistics

All statistics below were measured directly on `partA-tokenizer-audit/data/processed/*.txt` via `partA-tokenizer-audit/scripts/a1-prepare-corpus.py` (`corpus_metadata.json`):

| Lang | FLORES Code | Lines | Whitespace Words | Unicode Codepoints | Grapheme Clusters | UTF-8 Bytes | Avg Words/Line | Avg Graphemes/Line |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| `eng` | `eng_Latn` | 1,012 | 21,901 | 131,966 | 131,966 | 132,096 | 21.641 | 130.401 |
| `hin` | `hin_Deva` | 1,012 | 25,643 | 131,180 | 85,956 | 337,439 | 25.339 | 84.937 |
| `kan` | `kan_Knda` | 1,012 | 16,100 | 138,027 | 90,371 | 375,341 | 15.909 | 89.299 |
| `tam` | `tam_Taml` | 1,012 | 16,775 | 154,131 | 99,724 | 421,635 | 16.576 | 98.542 |

## 4. Alignment Verification

Five sampled sentence indices (`seed=42`, 0-based indices `25, 114, 281, 654, 759`) were manually inspected and found semantically aligned across all 4 languages (saved in `partA-tokenizer-audit/data/corpus_metadata.json`). This is a sanity check, not a full-corpus alignment validation of all 1,012 sentences. For example, line `281` translates *"Although three people were inside the house when the car impacted it, none of them were hurt."* across English, Hindi, Kannada, and Tamil. (Note: line `281` in Kannada also contains double spaces in the source translation, which we intentionally preserved.)

## 5. Domain & Limitations (What This Corpus Cannot Tell Us)

FLORES-200 sentences are sampled from Wikimedia sources (**Wikinews**, **Wikivoyage**, and **Wikijunior**) and translated into formal, edited, standard-register prose. As a result, this corpus **cannot** tell us how tokenizers behave on:
- **Casual conversational chat:** Slang, ellipsis, informal second-person forms, and short fragmented turns typical of an assistant.
- **Code-mixed text:** Hinglish, Kanglish, or Tanglish (mixing Romanized Indic words with English or native scripts), which is common in real Indian user traffic.
- **Domain-specific prompts:** Code snippets, JSON/Markdown formatting, product names, or noisy user typos.
- **Sample-size nuance:** While 1,012 sentences is solid for comparing aggregate script/tokenizer fertility, rare vocabulary or specialized domains (legal, medical, financial) are underrepresented.
