#!/usr/bin/env python3
"""
a2-audit-fertility.py -- Controlled, single-variable experiments to audit
starter_kit_original/fertility.py under the Evidence Rule.

Does NOT modify starter_kit_original/fertility.py.
"""

import json
import subprocess
import sys
import tempfile
import unicodedata
from pathlib import Path

import regex
import tiktoken

REPO_ROOT = Path(__file__).resolve().parents[2]
ORIG_SCRIPT = REPO_ROOT / "starter_kit_original" / "fertility.py"
SAMPLE_ENG = REPO_ROOT / "starter_kit_original" / "corpus_sample" / "eng_sample.txt"
SAMPLE_HIN = REPO_ROOT / "starter_kit_original" / "corpus_sample" / "hin_sample.txt"
FLORES_DIR = REPO_ROOT / "partA-tokenizer-audit" / "data" / "processed"
FLORES_RAW_DIR = REPO_ROOT / "partA-tokenizer-audit" / "data" / "raw" / "flores200_devtest"


def run_original_cli(eng_path: Path, hin_path: Path) -> str:
    cmd = [
        sys.executable,
        str(ORIG_SCRIPT),
        "--corpus", f"eng={eng_path}",
        "--corpus", f"hin={hin_path}",
        "--tokenizer", "gpt2",
    ]
    res = subprocess.run(cmd, capture_output=True, text=True, check=True)
    return res.stdout


def load_lines(path: Path, nfc: bool = True) -> list[str]:
    lines = []
    with path.open("r", encoding="utf-8") as f:
        for raw in f:
            line = raw.strip()
            if not line:
                continue
            if nfc:
                line = unicodedata.normalize("NFC", line)
            lines.append(line)
    return lines


def compute_metrics(
    lines: list[str],
    enc,
    *,
    lowercase: bool = True,
    split_mode: str = "space",  # "space" -> split(" "), "whitespace" -> split()
    aggregation: str = "macro",  # "macro" -> mean of per-line, "micro" -> sum(tok)/sum(denom)
    char_mode: str = "codepoint",  # "codepoint" -> len(line), "grapheme" -> \X
) -> dict:
    per_line_fert = []
    per_line_tpc = []
    total_tokens = 0
    total_words = 0
    total_chars = 0

    for line in lines:
        if lowercase:
            line = line.lower()
        tokens = enc.encode(line)
        words = line.split(" ") if split_mode == "space" else line.split()
        chars = len(line) if char_mode == "codepoint" else len(regex.findall(r"\X", line))

        n_tok = len(tokens)
        n_word = len(words)
        per_line_fert.append(n_tok / n_word)
        per_line_tpc.append(n_tok / chars)

        total_tokens += n_tok
        total_words += n_word
        total_chars += chars

    n = len(lines)
    if aggregation == "macro":
        fert = sum(per_line_fert) / n
        tpc = sum(per_line_tpc) / n
    else:
        fert = total_tokens / total_words
        tpc = total_tokens / total_chars

    return {
        "lines": n,
        "total_tokens": total_tokens,
        "total_words": total_words,
        "total_chars": total_chars,
        "fertility": fert,
        "tok_per_char": tpc,
        "tok_per_line": total_tokens / n,
    }


def main() -> None:
    enc = tiktoken.get_encoding("gpt2")
    results = {}

    # 0. Exact reproduction of REPORT_v0.md via original script
    orig_sample_out = run_original_cli(SAMPLE_ENG, SAMPLE_HIN)
    print("=== 0. Original fertility.py on corpus_sample ===")
    print(orig_sample_out)

    eng_sample = load_lines(SAMPLE_ENG, nfc=True)
    hin_sample = load_lines(SAMPLE_HIN, nfc=True)
    eng_flores = load_lines(FLORES_DIR / "eng.txt", nfc=True)
    hin_flores = load_lines(FLORES_DIR / "hin.txt", nfc=True)
    kan_flores = load_lines(FLORES_DIR / "kan.txt", nfc=True)
    tam_flores = load_lines(FLORES_DIR / "tam.txt", nfc=True)

    # Baseline (matches original fertility.py logic)
    base_sample_eng = compute_metrics(eng_sample, enc)
    base_sample_hin = compute_metrics(hin_sample, enc)
    base_flores = {
        "eng": compute_metrics(eng_flores, enc),
        "hin": compute_metrics(hin_flores, enc),
        "kan": compute_metrics(kan_flores, enc),
        "tam": compute_metrics(tam_flores, enc),
    }

    # H1: line.lower() vs preserving case
    nocase_sample_eng = compute_metrics(eng_sample, enc, lowercase=False)
    nocase_sample_hin = compute_metrics(hin_sample, enc, lowercase=False)
    nocase_flores_eng = compute_metrics(eng_flores, enc, lowercase=False)
    nocase_flores_hin = compute_metrics(hin_flores, enc, lowercase=False)

    # Minimal synthetic example for H1
    with tempfile.TemporaryDirectory() as tmp:
        p_syn_eng = Path(tmp) / "syn_eng.txt"
        p_syn_hin = Path(tmp) / "syn_hin.txt"
        p_syn_eng.write_text("NASA and ISRO announced a joint mission update.\n", encoding="utf-8")
        p_syn_hin.write_text("नासा और इसरो ने एक संयुक्त मिशन की घोषणा की।\n", encoding="utf-8")
        syn_h1_orig = compute_metrics(load_lines(p_syn_eng), enc, lowercase=True)
        syn_h1_fixed = compute_metrics(load_lines(p_syn_eng), enc, lowercase=False)

    results["H1_lowercasing"] = {
        "synthetic_eng_sentence": {"orig_lower": syn_h1_orig, "no_lower": syn_h1_fixed},
        "corpus_sample": {
            "eng_orig": base_sample_eng["fertility"],
            "eng_no_lower": nocase_sample_eng["fertility"],
            "hin_orig": base_sample_hin["fertility"],
            "hin_no_lower": nocase_sample_hin["fertility"],
            "ratio_orig": base_sample_hin["fertility"] / base_sample_eng["fertility"],
            "ratio_no_lower": nocase_sample_hin["fertility"] / nocase_sample_eng["fertility"],
        },
        "flores_devtest": {
            "eng_orig": base_flores["eng"]["fertility"],
            "eng_no_lower": nocase_flores_eng["fertility"],
            "hin_orig": base_flores["hin"]["fertility"],
            "hin_no_lower": nocase_flores_hin["fertility"],
            "ratio_orig": base_flores["hin"]["fertility"] / base_flores["eng"]["fertility"],
            "ratio_no_lower": nocase_flores_hin["fertility"] / nocase_flores_eng["fertility"],
        },
    }

    # H2: line.split(" ") vs line.split()
    split_sample_eng = compute_metrics(eng_sample, enc, split_mode="whitespace")
    split_sample_hin = compute_metrics(hin_sample, enc, split_mode="whitespace")
    split_flores = {
        lang: compute_metrics(lines, enc, split_mode="whitespace")
        for lang, lines in [("eng", eng_flores), ("hin", hin_flores), ("kan", kan_flores), ("tam", tam_flores)]
    }
    # Synthetic double-space test
    syn_space_line = ["Please keep the books  in the cupboard."]
    results["H2_split_space"] = {
        "synthetic_double_space": {
            "split_space_words": len(syn_space_line[0].split(" ")),
            "split_ws_words": len(syn_space_line[0].split()),
            "fert_split_space": compute_metrics(syn_space_line, enc, split_mode="space")["fertility"],
            "fert_split_ws": compute_metrics(syn_space_line, enc, split_mode="whitespace")["fertility"],
        },
        "corpus_sample": {
            "eng_orig": base_sample_eng["fertility"],
            "eng_split_ws": split_sample_eng["fertility"],
            "hin_orig": base_sample_hin["fertility"],
            "hin_split_ws": split_sample_hin["fertility"],
        },
        "flores_devtest": {
            lang: {
                "orig": base_flores[lang]["fertility"],
                "split_ws": split_flores[lang]["fertility"],
            }
            for lang in ["eng", "hin", "kan", "tam"]
        },
    }

    # H3: macro-average (mean of per-line ratios) vs micro-average (total_tokens / total_words)
    micro_sample_eng = compute_metrics(eng_sample, enc, aggregation="micro")
    micro_sample_hin = compute_metrics(hin_sample, enc, aggregation="micro")
    micro_flores = {
        lang: compute_metrics(lines, enc, aggregation="micro")
        for lang, lines in [("eng", eng_flores), ("hin", hin_flores), ("kan", kan_flores), ("tam", tam_flores)]
    }
    results["H3_macro_vs_micro"] = {
        "corpus_sample": {
            "eng_macro": base_sample_eng["fertility"],
            "eng_micro": micro_sample_eng["fertility"],
            "hin_macro": base_sample_hin["fertility"],
            "hin_micro": micro_sample_hin["fertility"],
            "ratio_macro": base_sample_hin["fertility"] / base_sample_eng["fertility"],
            "ratio_micro": micro_sample_hin["fertility"] / micro_sample_eng["fertility"],
        },
        "flores_devtest": {
            lang: {
                "macro": base_flores[lang]["fertility"],
                "micro": micro_flores[lang]["fertility"],
            }
            for lang in ["eng", "hin", "kan", "tam"]
        },
    }

    # H4: Conceptual metric problem (non-parallel sample + codepoints vs graphemes vs parallel sentence)
    grapheme_flores = {
        lang: compute_metrics(lines, enc, lowercase=False, split_mode="whitespace", aggregation="micro", char_mode="grapheme")
        for lang, lines in [("eng", eng_flores), ("hin", hin_flores), ("kan", kan_flores), ("tam", tam_flores)]
    }
    codepoint_flores = {
        lang: compute_metrics(lines, enc, lowercase=False, split_mode="whitespace", aggregation="micro", char_mode="codepoint")
        for lang, lines in [("eng", eng_flores), ("hin", hin_flores), ("kan", kan_flores), ("tam", tam_flores)]
    }
    results["H4_conceptual_metrics"] = {
        lang: {
            "tok_per_word_micro": codepoint_flores[lang]["fertility"],
            "tok_per_codepoint_micro": codepoint_flores[lang]["tok_per_char"],
            "tok_per_grapheme_micro": grapheme_flores[lang]["tok_per_char"],
            "tok_per_parallel_sentence": codepoint_flores[lang]["tok_per_line"],
            "ratio_vs_eng_word": codepoint_flores[lang]["fertility"] / codepoint_flores["eng"]["fertility"],
            "ratio_vs_eng_codepoint": codepoint_flores[lang]["tok_per_char"] / codepoint_flores["eng"]["tok_per_char"],
            "ratio_vs_eng_grapheme": grapheme_flores[lang]["tok_per_char"] / grapheme_flores["eng"]["tok_per_char"],
            "ratio_vs_eng_sentence": codepoint_flores[lang]["tok_per_line"] / codepoint_flores["eng"]["tok_per_line"],
        }
        for lang in ["eng", "hin", "kan", "tam"]
    }

    # S2: Suspicious-looking NFC normalization on raw FLORES hin_Deva (where 93 lines changed)
    raw_hin_flores = load_lines(FLORES_RAW_DIR / "hin_Deva.devtest", nfc=False)
    nfc_hin_flores = load_lines(FLORES_RAW_DIR / "hin_Deva.devtest", nfc=True)
    s2_raw = compute_metrics(raw_hin_flores, enc)
    s2_nfc = compute_metrics(nfc_hin_flores, enc)
    results["S2_nfc_normalization"] = {
        "hin_raw_no_nfc": s2_raw,
        "hin_with_nfc": s2_nfc,
        "token_diff": s2_nfc["total_tokens"] - s2_raw["total_tokens"],
        "fertility_diff": s2_nfc["fertility"] - s2_raw["fertility"],
    }

    out_path = REPO_ROOT / "partA-tokenizer-audit" / "results" / "a2_audit_results.json"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(results, indent=2), encoding="utf-8")
    print(f"Saved detailed audit results to {out_path}")
    print(json.dumps(results, indent=2))


if __name__ == "__main__":
    main()
