#!/usr/bin/env python3
"""
b1-calculate-kv-cache.py -- Part B1: Derive KV-cache bytes/token, memory per
4096-token sequence, and max concurrent sequences from model_spec.md, then
check predictions against bench_log.csv.
"""

import csv
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
BENCH_CSV = REPO_ROOT / "starter_kit_original" / "bench" / "bench_log.csv"

# Model architecture constants from starter_kit_original/bench/model_spec.md
PARAMS_B = 4.2
LAYERS = 28
KV_HEADS = 8
HEAD_DIM = 128
FP16_BYTES = 2
KV_TENSORS_PER_LAYER = 2  # Key and Value
MAX_MODEL_LEN = 4096

# Hardware & serving config from model_spec.md
GPU_MEM_GB_LABEL = 24.0
GPU_MEM_UTIL = 0.92
RUNTIME_OVERHEAD_GB_LABEL = 1.6

KIB = 1024
MIB = 1024 ** 2
GIB = 1024 ** 3
GB_DEC = 10 ** 9
MB_DEC = 10 ** 6


def main() -> None:
    # 1. KV-cache bytes per token
    kv_bytes_per_token = (
        KV_TENSORS_PER_LAYER * LAYERS * KV_HEADS * HEAD_DIM * FP16_BYTES
    )
    kv_kib_per_token = kv_bytes_per_token / KIB

    print("=== 1. KV-Cache Bytes per Token ===")
    print(
        f"2 (K,V) * {LAYERS} layers * {KV_HEADS} KV_heads * "
        f"{HEAD_DIM} head_dim * {FP16_BYTES} bytes = {kv_bytes_per_token:,} bytes/token"
    )
    print(f"In KiB: {kv_bytes_per_token:,} / 1024 = {kv_kib_per_token:.2f} KiB/token")

    # 2. Memory per 4096-token sequence
    seq_kv_bytes = kv_bytes_per_token * MAX_MODEL_LEN
    print("\n=== 2. Memory per 4096-Token Sequence ===")
    print(f"Bytes: {kv_bytes_per_token:,} * {MAX_MODEL_LEN} = {seq_kv_bytes:,} bytes")
    print(f"MiB:   {seq_kv_bytes / MIB:.2f} MiB")
    print(f"GiB:   {seq_kv_bytes / GIB:.6f} GiB")
    print(f"MB:    {seq_kv_bytes / MB_DEC:.6f} MB (decimal)")
    print(f"GB:    {seq_kv_bytes / GB_DEC:.9f} GB (decimal)")

    # 3. Approximate max concurrent 4096-token sequences
    # Weights: 4.2B parameters * 2 bytes (fp16) = 8.4e9 bytes (decimal)
    weights_bytes = int(PARAMS_B * 1e9 * FP16_BYTES)

    scenarios = [
        (
            "Decimal GB (24e9 VRAM, 8.4e9 weights, 1.6e9 overhead)",
            int(GPU_MEM_GB_LABEL * GB_DEC),
            weights_bytes,
            int(RUNTIME_OVERHEAD_GB_LABEL * GB_DEC),
        ),
        (
            "Binary GiB VRAM + Decimal weights + Decimal 1.6 GB overhead",
            int(GPU_MEM_GB_LABEL * GIB),
            weights_bytes,
            int(RUNTIME_OVERHEAD_GB_LABEL * GB_DEC),
        ),
        (
            "Binary GiB VRAM + Decimal weights + Binary 1.6 GiB overhead",
            int(GPU_MEM_GB_LABEL * GIB),
            weights_bytes,
            int(RUNTIME_OVERHEAD_GB_LABEL * GIB),
        ),
    ]

    print("\n=== 3. Max Concurrent 4096-Token Sequences ===")
    decimal_kv_budget = None
    for label, total_vram, w_bytes, ovh_bytes in scenarios:
        usable_vram = GPU_MEM_UTIL * total_vram
        kv_budget = usable_vram - w_bytes - ovh_bytes
        exact_seqs = kv_budget / seq_kv_bytes
        max_whole_seqs = int(kv_budget // seq_kv_bytes)
        if decimal_kv_budget is None:
            decimal_kv_budget = kv_budget
        print(f"\n[{label}]")
        print(f"  Usable VRAM (0.92 * {total_vram:,}): {usable_vram:,.0f} bytes ({usable_vram / GIB:.4f} GiB)")
        print(f"  Weights:                             {w_bytes:,} bytes ({w_bytes / GIB:.4f} GiB)")
        print(f"  Runtime overhead:                    {ovh_bytes:,} bytes ({ovh_bytes / GIB:.4f} GiB)")
        print(f"  Remaining KV-cache budget:           {kv_budget:,.0f} bytes ({kv_budget / GB_DEC:.4f} GB / {kv_budget / GIB:.4f} GiB)")
        print(f"  4096-tok sequences (exact):          {exact_seqs:.4f}")
        print(f"  Max whole concurrent sequences:      {max_whole_seqs}")

    # 4. Check against bench_log.csv
    print("\n=== 4. Comparison Against bench_log.csv (Decimal GB KV Budget) ===")
    print(f"{'regime':<11} {'batch':>5} {'tot_len':>7} {'pred_util':>10} {'log_util':>9} {'preempted':>10} {'batch-preempt':>14}")
    print("-" * 72)
    with BENCH_CSV.open("r", encoding="utf-8") as f:
        for row in csv.DictReader(f):
            b = int(row["batch_size"])
            p = int(row["prompt_len"])
            g = int(row["gen_len"])
            tot = p + g
            regime = "short(768)" if tot == 768 else "long(4096)"
            preempt = int(row["preempted_seqs"])
            log_util = float(row["kv_cache_util"])
            pred_util = (b * tot * kv_bytes_per_token) / decimal_kv_budget
            diff_bp = b - preempt
            print(
                f"{regime:<11} {b:>5} {tot:>7} {pred_util:>10.3f} "
                f"{log_util:>9.2f} {preempt:>10} {diff_bp:>14}"
            )


if __name__ == "__main__":
    main()
