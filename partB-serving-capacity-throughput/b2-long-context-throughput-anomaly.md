# Part B2 — Long-Context Throughput Anomaly Analysis

All measurements below come from `starter_kit_original/bench/bench_log.csv` and `starter_kit_original/bench/model_spec.md`, reproduced via `partB-serving-capacity-throughput/scripts/b2-throughput-anomaly.py`.

---

## 1. What `reported_tok_s` Actually Measures

Before interpreting the anomaly, I checked `reported_tok_s` against `(num_requests * (prompt_len + gen_len)) / wall_clock_s` across all 13 rows of `bench_log.csv`. Across every row, `reported_tok_s` matches **combined input + output tokens per second** within `±0.19 tok/s` (the rounding precision of `wall_clock_s`):

- Short-context `batch=64` (`512 + 256 = 768` tok, `21.68 s`): $(64 \times 768) / 21.68 = 2267.2\text{ tok/s}$ vs `reported_tok_s = 2267.3`.
- Long-context `batch=24` (`3584 + 512 = 4096` tok, `61.16 s`): $(24 \times 4096) / 61.16 = 1607.3\text{ tok/s}$ vs `reported_tok_s = 1607.4`.
- Long-context `batch=48` (`3584 + 512 = 4096` tok, `151.41 s`): $(48 \times 4096) / 151.41 = 1298.5\text{ tok/s}$ vs `reported_tok_s = 1298.5`.

Actual generated output throughput (`num_requests * gen_len / wall_clock_s`) is `8×` lower in the `3584/512` sweep (`200.92 tok/s` at batch 24, `162.31 tok/s` at batch 48).

---

## 2. The Long-Context Throughput Anomaly (`prompt_len=3584, gen_len=512`)

| `batch_size` | `wall_clock_s` | `reported_tok_s` | Output `tok/s` | `ttft_ms_p50` | `itl_ms_p50` | `e2e_ms_p95` | `preempted_seqs` | `kv_cache_util` |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 4 | 28.98 | 565.4 | 70.67 | 483.2 | 51.33 | 32,673.3 | 0 | 0.16 |
| 8 | 36.30 | 902.6 | 112.84 | 519.0 | 62.26 | 39,982.9 | 0 | 0.31 |
| 16 | 49.97 | 1,311.4 | 163.94 | 498.3 | 77.20 | 54,602.1 | 0 | 0.62 |
| **24** | **61.16** | **1,607.4** | **200.92** | **500.5** | **96.07** | **69,221.3** | **0** | **0.93** |
| **32** | **94.71** | **1,384.0** (`-13.9%`) | **172.99** | **636.9** | **101.79** | **97,465.7** | **7** | **0.97** |
| **48** | **151.41** | **1,298.5** (`-19.2%`) | **162.31** | **955.4** | **100.00** | **105,427.5** | **23** | **0.97** |

**Anomaly:** Contrary to naive "throughput scales with batch size" expectations, `reported_tok_s` peaks at **`batch_size=24` (`1,607.4 tok/s`)** and **drops** at `batch_size=32` (`1,384.0 tok/s`, **`-13.9%`**) and `batch_size=48` (`1,298.5 tok/s`, **`-19.2%`**). Meanwhile, `wall_clock_s` jumps `+54.9%` from batch 24 to 32 (for `+33.3%` more requests) and `+147.6%` from batch 24 to 48 (for `+100%` more requests).

---

## 3. Mechanism & Connection to B1 KV-Cache Capacity

1. **Below the B1 capacity ceiling (`batch <= 24`):** From B1, the L4 holds at most **25** full `4,096`-token sequences in its `12.08 GB` KV-cache budget. Up to `batch=24` (`kv_cache_util = 0.93`), all submitted requests fit without eviction (`preempted_seqs = 0`), `ttft_ms_p50` remains stable (`483–519 ms`), and batching amortizes weight reads across more sequences, raising throughput from `565.4` to `1,607.4 tok/s`.
2. **Above the B1 capacity ceiling (`batch = 32, 48`):** Total KV demand exceeds capacity (`1.244×` at batch 32; `1.867×` at batch 48). Once KV blocks saturate at `kv_cache_util = 0.97`, the scheduler preempts sequences (`preempted_seqs = 7` at batch 32; `23` at batch 48).
3. **Likely mechanism:** Preempting active sequences frees KV blocks by evicting (or swapping) their accumulated KV state; when those sequences resume, the engine likely must re-run their `3,584`-token prefill (or pay CPU-GPU swap/re-queue stalls), consuming GPU compute and memory bandwidth without producing new output tokens. This is consistent with `ttft_ms_p50` jumping from `500.5 ms` (`batch=24`) to `636.9 ms` (`batch=32`) and `955.4 ms` (`batch=48`), and `wall_clock_s` expanding faster than `num_requests`.
4. **Scope of evidence:** `bench_log.csv` establishes a strong correlation between `kv_cache_util = 0.97`, `preempted_seqs > 0`, and the throughput drop, so preemption-driven recomputation or swap overhead is a likely mechanism rather than a proven fact. A serving-stack counter (addressed in B4) is required to distinguish recomputation from swapping.

---

## 4. Proposed Config Change & Predicted Quantitative Effect

- **Proposed change:** Set scheduler admission cap **`max_num_seqs = 24`** (matching the highest preemption-free `4,096`-token batch in `bench_log.csv`, `kv_cache_util = 0.93`, `preempted_seqs = 0`) and queue excess incoming requests rather than admitting 32 or 48 sequences into the KV cache concurrently. *(This is a config/deployment prediction, not a tested run.)*
- **Assumptions for 48 simultaneous `3584/512` requests:**
  - The 48 requests execute as two clean `24`-request waves with `preempted_seqs = 0`, each taking `~61.16 s` (the measured `batch=24` wall clock), with negligible inter-wave scheduling overhead.
- **Predicted quantitative effect vs. measured `batch=48` (`151.41 s`, `1,298.5 tok/s`):**
  - **Wall clock:** $2 \times 61.16\text{ s} = \mathbf{122.32\text{ s}}$ (vs `151.41 s` $\implies$ **$-19.2\%$** total completion time).
  - **Predicted `reported_tok_s`:** $(48 \times 4096) / 122.32 = \mathbf{1,607.3\text{ tok/s}}$ (vs `1,298.5 tok/s` $\implies$ **$+23.8\%$**).
  - **Predicted output `tok/s`:** $(48 \times 512) / 122.32 = \mathbf{200.9\text{ tok/s}}$ (vs `162.3 tok/s` $\implies$ **$+23.8\%$**).
  - **Preemptions:** **`0`** (down from `23`).
  - **Latency caveat (burst wall-clock vs. per-request `e2e_ms_p95`):** `122.32 s` is the estimated *total burst completion time* for all 48 requests, not per-request `e2e_ms_p95`. Predicting `e2e_ms_p95` under queueing requires knowing exact arrival/admission timing, scheduler fairness, and why logged `e2e_ms_p95` (`69.22 s` at `batch=24`) exceeds `wall_clock_s` (`61.16 s`). Because `bench_log.csv` and `model_spec.md` do not specify those harness details, per-request `e2e_ms_p95` under `max_num_seqs = 24` cannot be reliably predicted here and must be measured in a controlled test.
