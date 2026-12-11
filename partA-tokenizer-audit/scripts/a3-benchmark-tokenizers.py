#!/usr/bin/env python3
"""
a3-benchmark-tokenizers.py -- Corrected multi-tokenizer, multi-denominator
evaluation on the FLORES-200 devtest parallel corpus.

Usage:
    python partA-tokenizer-audit/scripts/a3-benchmark-tokenizers.py
"""

import argparse
import csv
import json
import sys
import unicodedata
from datetime import datetime, timezone
from pathlib import Path

import regex
import sentencepiece
import tiktoken
import tokenizers
import transformers

REPO_ROOT = Path(__file__).resolve().parents[2]
DATA_DIR = REPO_ROOT / "partA-tokenizer-audit" / "data" / "processed"
RESULTS_DIR = REPO_ROOT / "partA-tokenizer-audit" / "results"

LANGS = ["eng", "hin", "kan", "tam"]
DEFAULT_TOKENIZERS = [
    "gpt2",
    "FacebookAI/xlm-roberta-base",
    "sarvamai/sarvam-2b-v0.5",
]


def load_encoder(spec: str):
    if spec == "gpt2":
        enc = tiktoken.get_encoding("gpt2")
        return {
            "spec": spec,
            "backend": "tiktoken",
            "class": type(enc).__name__,
            "vocab_size": enc.n_vocab,
            "encode": enc.encode,
        }
    tok = transformers.AutoTokenizer.from_pretrained(spec)
    return {
        "spec": spec,
        "backend": "transformers",
        "class": type(tok).__name__,
        "vocab_size": len(tok),
        "encode": lambda s: tok.encode(s, add_special_tokens=False),
    }


def load_corpus(lang: str) -> list[str]:
    path = DATA_DIR / f"{lang}.txt"
    lines = []
    with path.open("r", encoding="utf-8") as f:
        for raw in f:
            line = unicodedata.normalize("NFC", raw.strip())
            if line:
                lines.append(line)
    return lines


def evaluate(lines: list[str], encode_fn) -> dict:
    total_tokens = 0
    total_words = 0
    total_graphemes = 0
    total_codepoints = 0
    total_bytes = 0

    for line in lines:
        total_tokens += len(encode_fn(line))
        total_words += len(line.split())
        total_graphemes += len(regex.findall(r"\X", line))
        total_codepoints += len(line)
        total_bytes += len(line.encode("utf-8"))

    n = len(lines)
    return {
        "sentences": n,
        "total_tokens": total_tokens,
        "total_words": total_words,
        "total_graphemes": total_graphemes,
        "total_codepoints": total_codepoints,
        "total_utf8_bytes": total_bytes,
        "tok_per_sentence": total_tokens / n,
        "tok_per_word": total_tokens / total_words,
        "tok_per_grapheme": total_tokens / total_graphemes,
        "tok_per_codepoint": total_tokens / total_codepoints,
        "tok_per_utf8_byte": total_tokens / total_bytes,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Multi-tokenizer FLORES-200 benchmark.")
    parser.add_argument("--tokenizers", nargs="+", default=DEFAULT_TOKENIZERS)
    args = parser.parse_args()

    corpora = {lang: load_corpus(lang) for lang in LANGS}
    counts = {lang: len(lines) for lang, lines in corpora.items()}
    if len(set(counts.values())) != 1:
        raise ValueError(f"Non-aligned sentence counts: {counts}")

    results = {
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "python_version": sys.version.split()[0],
        "packages": {
            "tiktoken": tiktoken.__version__,
            "transformers": transformers.__version__,
            "tokenizers": tokenizers.__version__,
            "sentencepiece": sentencepiece.__version__,
            "regex": regex.__version__,
        },
        "preprocessing": {
            "nfc": True,
            "lowercase": False,
            "word_split": "str.split()",
            "add_special_tokens": False,
            "aggregation": "micro (corpus sum(tokens) / sum(denominator))",
        },
        "tokenizers": {},
    }

    csv_rows = []

    for spec in args.tokenizers:
        enc_info = load_encoder(spec)
        encode_fn = enc_info.pop("encode")
        lang_metrics = {}
        for lang in LANGS:
            lang_metrics[lang] = evaluate(corpora[lang], encode_fn)

        eng = lang_metrics["eng"]
        for lang in LANGS:
            m = lang_metrics[lang]
            m["ratio_vs_eng_sentence"] = m["tok_per_sentence"] / eng["tok_per_sentence"]
            m["ratio_vs_eng_word"] = m["tok_per_word"] / eng["tok_per_word"]
            m["ratio_vs_eng_grapheme"] = m["tok_per_grapheme"] / eng["tok_per_grapheme"]
            m["ratio_vs_eng_utf8_byte"] = m["tok_per_utf8_byte"] / eng["tok_per_utf8_byte"]

            csv_rows.append({
                "tokenizer": spec,
                "vocab_size": enc_info["vocab_size"],
                "lang": lang,
                "sentences": m["sentences"],
                "total_tokens": m["total_tokens"],
                "tok_per_sentence": round(m["tok_per_sentence"], 4),
                "tok_per_word": round(m["tok_per_word"], 4),
                "tok_per_grapheme": round(m["tok_per_grapheme"], 4),
                "tok_per_utf8_byte": round(m["tok_per_utf8_byte"], 4),
                "ratio_vs_eng_sentence": round(m["ratio_vs_eng_sentence"], 4),
                "ratio_vs_eng_word": round(m["ratio_vs_eng_word"], 4),
                "ratio_vs_eng_grapheme": round(m["ratio_vs_eng_grapheme"], 4),
                "ratio_vs_eng_utf8_byte": round(m["ratio_vs_eng_utf8_byte"], 4),
            })

        results["tokenizers"][spec] = {
            "info": enc_info,
            "languages": lang_metrics,
        }

    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    json_path = RESULTS_DIR / "a3_tokenizer_comparison.json"
    csv_path = RESULTS_DIR / "a3_tokenizer_comparison.csv"

    json_path.write_text(json.dumps(results, indent=2), encoding="utf-8")
    with csv_path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(csv_rows[0].keys()))
        writer.writeheader()
        writer.writerows(csv_rows)

    print(f"Saved JSON to {json_path}")
    print(f"Saved CSV  to {csv_path}\n")
    print(f"{'tokenizer':<30} {'lang':<5} {'tokens':>8} {'tok/sent':>9} {'tok/word':>9} {'tok/grap':>9} {'tok/byte':>9} {'vs_eng(sent)':>13}")
    print("-" * 98)
    for row in csv_rows:
        print(
            f"{row['tokenizer']:<30} {row['lang']:<5} {row['total_tokens']:>8} "
            f"{row['tok_per_sentence']:>9.2f} {row['tok_per_word']:>9.3f} "
            f"{row['tok_per_grapheme']:>9.3f} {row['tok_per_utf8_byte']:>9.3f} "
            f"{row['ratio_vs_eng_sentence']:>12.2f}x"
        )


if __name__ == "__main__":
    main()
