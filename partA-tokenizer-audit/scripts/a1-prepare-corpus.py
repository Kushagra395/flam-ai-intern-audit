#!/usr/bin/env python3
"""
a1-prepare-corpus.py -- Download, verify, and preprocess FLORES-200 devtest
for English, Hindi, Kannada, and Tamil.

Preserves the raw downloaded archive and extracted files under partA-tokenizer-audit/data/raw/
and writes minimally preprocessed files (strip + NFC) to partA-tokenizer-audit/data/processed/.
"""

import argparse
import hashlib
import json
import random
import tarfile
import unicodedata
import urllib.request
from datetime import datetime, timezone
from pathlib import Path

import regex

REPO_ROOT = Path(__file__).resolve().parents[2]
FLORES_URL = "https://dl.fbaipublicfiles.com/nllb/flores200_dataset.tar.gz"
DATASET_VERSION = "FLORES-200 (NLLB public release)"
LICENSE_NAME = "CC-BY-SA-4.0"
LICENSE_URL = "https://creativecommons.org/licenses/by-sa/4.0/"

LANG_MAP = {
    "eng": "eng_Latn",
    "hin": "hin_Deva",
    "kan": "kan_Knda",
    "tam": "tam_Taml",
}


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def download_archive(url: str, dest: Path, force: bool = False) -> None:
    dest.parent.mkdir(parents=True, exist_ok=True)
    if dest.exists() and not force:
        print(f"[skip] Archive already exists at {dest}")
        return
    print(f"[download] Fetching {url} -> {dest}")
    urllib.request.urlretrieve(url, dest)
    print(f"[download] Done ({dest.stat().st_size} bytes)")


def extract_selected_files(archive_path: Path, raw_extract_dir: Path) -> dict:
    """Extract only the 4 target devtest files (plus any top-level README/LICENSE)."""
    raw_extract_dir.mkdir(parents=True, exist_ok=True)
    target_suffixes = {f"devtest/{code}.devtest": short for short, code in LANG_MAP.items()}
    extracted = {}
    doc_files = []

    with tarfile.open(archive_path, "r:gz") as tar:
        members = tar.getmembers()
        for member in members:
            if not member.isfile():
                continue
            # Normalize relative path inside tar (e.g. flores200_dataset/devtest/eng_Latn.devtest)
            parts = Path(member.name).parts
            rel_tail = "/".join(parts[-2:]) if len(parts) >= 2 else member.name
            if rel_tail in target_suffixes:
                short = target_suffixes[rel_tail]
                out_path = raw_extract_dir / f"{LANG_MAP[short]}.devtest"
                with tar.extractfile(member) as src, out_path.open("wb") as dst:
                    dst.write(src.read())
                extracted[short] = {
                    "archive_member": member.name,
                    "raw_path": str(out_path.relative_to(REPO_ROOT)),
                    "raw_bytes": out_path.stat().st_size,
                }
            elif parts[-1].upper().startswith(("README", "LICENSE")):
                doc_out = raw_extract_dir / parts[-1]
                with tar.extractfile(member) as src, doc_out.open("wb") as dst:
                    dst.write(src.read())
                doc_files.append({
                    "archive_member": member.name,
                    "raw_path": str(doc_out.relative_to(REPO_ROOT)),
                })

    return {"languages": extracted, "doc_files": doc_files}


def preprocess_and_stats(raw_path: Path, processed_path: Path) -> dict:
    """Apply strip() and NFC normalization; compute exact corpus statistics."""
    processed_path.parent.mkdir(parents=True, exist_ok=True)
    raw_lines = raw_path.read_text(encoding="utf-8").splitlines()

    processed_lines = []
    empty_lines = 0
    changed_by_strip = 0
    changed_by_nfc = 0

    for raw_line in raw_lines:
        stripped = raw_line.strip()
        if not stripped:
            empty_lines += 1
            continue
        if stripped != raw_line:
            changed_by_strip += 1
        nfc_line = unicodedata.normalize("NFC", stripped)
        if nfc_line != stripped:
            changed_by_nfc += 1
        processed_lines.append(nfc_line)

    processed_path.write_text("\n".join(processed_lines) + "\n", encoding="utf-8")

    total_words = sum(len(line.split()) for line in processed_lines)
    total_codepoints = sum(len(line) for line in processed_lines)
    total_graphemes = sum(len(regex.findall(r"\X", line)) for line in processed_lines)
    total_utf8_bytes = sum(len(line.encode("utf-8")) for line in processed_lines)

    return {
        "raw_line_count": len(raw_lines),
        "processed_line_count": len(processed_lines),
        "empty_lines_skipped": empty_lines,
        "lines_changed_by_strip": changed_by_strip,
        "lines_changed_by_nfc": changed_by_nfc,
        "whitespace_words": total_words,
        "unicode_codepoints": total_codepoints,
        "grapheme_clusters": total_graphemes,
        "utf8_bytes": total_utf8_bytes,
        "avg_words_per_line": round(total_words / len(processed_lines), 3),
        "avg_codepoints_per_line": round(total_codepoints / len(processed_lines), 3),
        "avg_graphemes_per_line": round(total_graphemes / len(processed_lines), 3),
        "avg_utf8_bytes_per_line": round(total_utf8_bytes / len(processed_lines), 3),
        "processed_path": str(processed_path.relative_to(REPO_ROOT)),
    }


def spot_check_alignment(processed_files: dict, seed: int = 42, k: int = 5) -> list:
    rng = random.Random(seed)
    loaded = {
        lang: Path(path).read_text(encoding="utf-8").splitlines()
        for lang, path in processed_files.items()
    }
    counts = {lang: len(lines) for lang, lines in loaded.items()}
    if len(set(counts.values())) != 1:
        raise ValueError(f"Line count mismatch across languages: {counts}")

    n = next(iter(counts.values()))
    indices = sorted(rng.sample(range(n), k))
    samples = []
    for idx in indices:
        samples.append({
            "line_index_0_based": idx,
            "texts": {lang: loaded[lang][idx] for lang in LANG_MAP},
        })
    return samples


def main() -> None:
    parser = argparse.ArgumentParser(description="Prepare FLORES-200 devtest corpus.")
    parser.add_argument(
        "--data-dir",
        type=Path,
        default=Path(__file__).resolve().parents[1] / "data",
        help="Base data directory (default: partA-tokenizer-audit/data)",
    )
    parser.add_argument("--force-download", action="store_true")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    raw_dir = args.data_dir / "raw"
    raw_extract_dir = raw_dir / "flores200_devtest"
    processed_dir = args.data_dir / "processed"
    archive_path = raw_dir / "flores200_dataset.tar.gz"

    download_archive(FLORES_URL, archive_path, force=args.force_download)
    archive_sha256 = sha256_file(archive_path)
    archive_size = archive_path.stat().st_size
    print(f"[verify] Archive SHA-256: {archive_sha256}")

    extract_info = extract_selected_files(archive_path, raw_extract_dir)
    if len(extract_info["languages"]) != len(LANG_MAP):
        raise RuntimeError(f"Expected {len(LANG_MAP)} languages, extracted {extract_info['languages']}")

    stats = {}
    processed_files = {}
    for short, info in extract_info["languages"].items():
        raw_path = REPO_ROOT / info["raw_path"]
        proc_path = processed_dir / f"{short}.txt"
        lang_stats = preprocess_and_stats(raw_path, proc_path)
        lang_stats["flores_code"] = LANG_MAP[short]
        lang_stats["raw_path"] = info["raw_path"]
        lang_stats["archive_member"] = info["archive_member"]
        stats[short] = lang_stats
        processed_files[short] = str(proc_path)

    spot_checks = spot_check_alignment(processed_files, seed=args.seed, k=5)

    metadata = {
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "dataset": {
            "name": DATASET_VERSION,
            "split": "devtest",
            "source_url": FLORES_URL,
            "archive_filename": archive_path.name,
            "archive_size_bytes": archive_size,
            "archive_sha256": archive_sha256,
            "license": LICENSE_NAME,
            "license_url": LICENSE_URL,
            "archive_doc_files": extract_info["doc_files"],
        },
        "preprocessing": {
            "steps": ["strip leading/trailing whitespace", "Unicode NFC normalization"],
            "lowercasing": False,
            "whitespace_collapsing": False,
        },
        "languages": stats,
        "alignment_spot_checks": {
            "seed": args.seed,
            "samples": spot_checks,
        },
    }

    meta_path = args.data_dir / "corpus_metadata.json"
    meta_path.write_text(json.dumps(metadata, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(f"[done] Wrote metadata to {meta_path}")

    print("\n=== Corpus Summary ===")
    header = f"{'lang':<6} {'lines':>6} {'words':>8} {'codepts':>9} {'graphemes':>10} {'utf8_bytes':>11} {'nfc_chg':>8}"
    print(header)
    print("-" * len(header))
    for short in LANG_MAP:
        s = stats[short]
        print(
            f"{short:<6} {s['processed_line_count']:>6} {s['whitespace_words']:>8} "
            f"{s['unicode_codepoints']:>9} {s['grapheme_clusters']:>10} "
            f"{s['utf8_bytes']:>11} {s['lines_changed_by_nfc']:>8}"
        )


if __name__ == "__main__":
    main()
