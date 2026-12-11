#!/usr/bin/env python3
"""
b3-goodput-reconciliation.py -- Part B3: Audit REPORT_v0.md Section 2 throughput claims
and derive honest output goodput for batch=24 (prompt_len=3584, gen_len=512)
using two independent methods.
"""

import csv
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
BENCH_CSV = REPO_ROOT / "starter_kit_original" / "bench" / "bench_log.csv"


def main() -> None:
    with BENCH_CSV.open("r", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))

    by_key = {(int(r["batch_size"]), int(r["prompt_len"])): r for r in rows}

    # 1. Compare batch=16 short (512/256) vs long (3584/512)
    r16_s = by_key[(16, 512)]
    r16_l = by_key[(16, 3584)]
    out16_s = (16 * int(r16_s["gen_len"])) / float(r16_s["wall_clock_s"])
    out16_l = (16 * int(r16_l["gen_len"])) / float(r16_l["wall_clock_s"])

    print("=== 1. REPORT_v0 Claim 1: Batch 16 Short vs Long Prompts ===")
    print(
        f"Short (512/256):  reported={r16_s['reported_tok_s']} tok/s, "
        f"wall={r16_s['wall_clock_s']}s, output_goodput={out16_s:.2f} tok/s "
        f"(gen_frac={256/768:.4f})"
    )
    print(
        f"Long (3584/512):  reported={r16_l['reported_tok_s']} tok/s, "
        f"wall={r16_l['wall_clock_s']}s, output_goodput={out16_l:.2f} tok/s "
        f"(gen_frac={512/4096:.4f})"
    )
    print(
        f"Output goodput change (long vs short): {(out16_l - out16_s)/out16_s*100:+.1f}% "
        f"(reported_tok_s changed {(float(r16_l['reported_tok_s']) - float(r16_s['reported_tok_s']))/float(r16_s['reported_tok_s'])*100:+.1f}%)"
    )

    # 2. Compare batch=24 vs batch=48 (long prompt) vs REPORT_v0's ~3200 tok/s claim
    r24 = by_key[(24, 3584)]
    r48 = by_key[(48, 3584)]
    out48 = (48 * int(r48["gen_len"])) / float(r48["wall_clock_s"])
    print("\n=== 2. REPORT_v0 Claim 2: Batch 48 ~3,200 tok/s ===")
    print(f"Batch 24 (long): reported={r24['reported_tok_s']} tok/s, wall={r24['wall_clock_s']}s")
    print(
        f"Batch 48 (long): reported={r48['reported_tok_s']} tok/s, wall={r48['wall_clock_s']}s, "
        f"preempted={r48['preempted_seqs']}, output_goodput={out48:.2f} tok/s"
    )
    print(f"Naive linear projection (2 * 1607.4): {2 * float(r24['reported_tok_s']):.1f} tok/s vs actual {r48['reported_tok_s']} tok/s")

    # 3. Two independent methods for Batch 24 honest goodput
    n24 = int(r24["num_requests"])
    p24 = int(r24["prompt_len"])
    g24 = int(r24["gen_len"])
    w24 = float(r24["wall_clock_s"])
    rep24 = float(r24["reported_tok_s"])

    # Method 1: total generated tokens / wall_clock_s
    total_gen_tokens = n24 * g24
    goodput_m1 = total_gen_tokens / w24

    # Method 2: reported_tok_s * (gen_len / (prompt_len + gen_len))
    out_frac = g24 / (p24 + g24)
    goodput_m2 = rep24 * out_frac

    print("\n=== 3. Batch-24 Long-Context Honest Goodput (Two Independent Methods) ===")
    print(f"Method 1: ({n24} * {g24}) / {w24} = {total_gen_tokens} / {w24} = {goodput_m1:.4f} tok/s")
    print(f"Method 2: {rep24} * ({g24} / ({p24} + {g24})) = {rep24} * {out_frac:.4f} = {goodput_m2:.4f} tok/s")
    print(f"Difference: {abs(goodput_m1 - goodput_m2):.4f} tok/s ({abs(goodput_m1 - goodput_m2)/goodput_m1*100:.4f}%)")


if __name__ == "__main__":
    main()
