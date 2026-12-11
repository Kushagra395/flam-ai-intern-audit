#!/usr/bin/env python3
"""
b2-throughput-anomaly.py -- Part B2: Inspect bench_log.csv long-context throughput
anomaly (prompt_len=3584, gen_len=512) and verify what reported_tok_s measures.
"""

import csv
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
BENCH_CSV = REPO_ROOT / "starter_kit_original" / "bench" / "bench_log.csv"


def main() -> None:
    with BENCH_CSV.open("r", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))

    print("=== 1. Verifying What reported_tok_s Measures (All 13 Rows) ===")
    print(
        f"{'batch':>5} {'prompt':>6} {'gen':>4} {'wall_s':>7} "
        f"{'reported':>9} {'(in+out)/s':>10} {'diff':>7} {'out/s':>8}"
    )
    print("-" * 66)
    for r in rows:
        b = int(r["batch_size"])
        p = int(r["prompt_len"])
        g = int(r["gen_len"])
        n = int(r["num_requests"])
        w = float(r["wall_clock_s"])
        rep = float(r["reported_tok_s"])
        all_tok_s = (n * (p + g)) / w
        gen_tok_s = (n * g) / w
        print(
            f"{b:>5} {p:>6} {g:>4} {w:>7.2f} "
            f"{rep:>9.1f} {all_tok_s:>10.1f} {rep - all_tok_s:>+7.2f} {gen_tok_s:>8.2f}"
        )

    print("\n=== 2. Long-Context Sweep (prompt_len=3584, gen_len=512) ===")
    print(
        f"{'batch':>5} {'wall_s':>7} {'rep_tok_s':>10} {'out_tok_s':>10} "
        f"{'ttft_p50':>9} {'itl_p50':>8} {'e2e_p95':>10} {'preempt':>8} {'kv_util':>8}"
    )
    print("-" * 86)
    long_rows = [r for r in rows if int(r["prompt_len"]) == 3584]
    for r in long_rows:
        b = int(r["batch_size"])
        g = int(r["gen_len"])
        n = int(r["num_requests"])
        w = float(r["wall_clock_s"])
        gen_tok_s = (n * g) / w
        print(
            f"{b:>5} {w:>7.2f} {float(r['reported_tok_s']):>10.1f} {gen_tok_s:>10.2f} "
            f"{float(r['ttft_ms_p50']):>9.1f} {float(r['itl_ms_p50']):>8.2f} "
            f"{float(r['e2e_ms_p95']):>10.1f} {int(r['preempted_seqs']):>8} {float(r['kv_cache_util']):>8.2f}"
        )

    # 3. Quantitative prediction for capping max_num_seqs / admission control at 24
    # Compare batch=24 (no preemption) vs batch=32 and batch=48 (with preemption)
    r24 = next(r for r in long_rows if int(r["batch_size"]) == 24)
    r32 = next(r for r in long_rows if int(r["batch_size"]) == 32)
    r48 = next(r for r in long_rows if int(r["batch_size"]) == 48)

    w24, rep24 = float(r24["wall_clock_s"]), float(r24["reported_tok_s"])
    w32, rep32 = float(r32["wall_clock_s"]), float(r32["reported_tok_s"])
    w48, rep48 = float(r48["wall_clock_s"]), float(r48["reported_tok_s"])
    gen24 = (24 * 512) / w24
    gen32 = (32 * 512) / w32
    gen48 = (48 * 512) / w48

    print("\n=== 3. Batch 24 vs 32 vs 48 Comparison ===")
    print(f"Batch 24: wall={w24:.2f}s, reported={rep24:.1f} tok/s, out={gen24:.2f} tok/s, preempt=0")
    print(f"Batch 32: wall={w32:.2f}s, reported={rep32:.1f} tok/s ({(rep32-rep24)/rep24*100:+.1f}% vs b24), out={gen32:.2f} tok/s ({(gen32-gen24)/gen24*100:+.1f}% vs b24), preempt=7")
    print(f"Batch 48: wall={w48:.2f}s, reported={rep48:.1f} tok/s ({(rep48-rep24)/rep24*100:+.1f}% vs b24), out={gen48:.2f} tok/s ({(gen48-gen24)/gen24*100:+.1f}% vs b24), preempt=23")

    # Predicted effect of admission cap max_num_seqs=24 (or queueing excess requests)
    # 48 requests run as two sequential waves of 24 (assuming ~w24=61.16s per wave)
    # vs 48 requests submitted into a 25-slot KV cache with preemption (151.41s):
    pred_48_two_waves_s = 2 * w24
    pred_48_rep_tok_s = (48 * 4096) / pred_48_two_waves_s
    pred_48_out_tok_s = (48 * 512) / pred_48_two_waves_s
    print("\n=== 4. Predicted Effect: Cap max_num_seqs=24 (vs Batch 48 with Preemption) ===")
    print(f"Two clean 24-seq waves: wall ~ {pred_48_two_waves_s:.2f}s (vs {w48:.2f}s, {(pred_48_two_waves_s - w48)/w48*100:+.1f}%)")
    print(f"Predicted reported_tok_s: ~ {pred_48_rep_tok_s:.1f} tok/s (vs {rep48:.1f}, {(pred_48_rep_tok_s - rep48)/rep48*100:+.1f}%)")
    print(f"Predicted output tok/s:   ~ {pred_48_out_tok_s:.2f} tok/s (vs {gen48:.2f}, {(pred_48_out_tok_s - gen48)/gen48*100:+.1f}%)")


if __name__ == "__main__":
    main()
