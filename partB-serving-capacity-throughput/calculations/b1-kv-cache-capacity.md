# Part B1 — KV-Cache Memory & Concurrent Sequence Capacity

All hardware and model parameters below come from `starter_kit_original/bench/model_spec.md`, and all load-test measurements come from `starter_kit_original/bench/bench_log.csv`. Arithmetic is reproduced by `partB-serving-capacity-throughput/scripts/b1-calculate-kv-cache.py`.

---

## 1. KV-Cache Bytes per Token

From `model_spec.md` (`FLM-4B-Instruct`):
- `layers` ($L$) = `28`
- `KV heads (GQA)` ($n_{\text{kv}}$) = `8`
- `head_dim` ($d_{\text{head}}$) = `128`
- `KV cache precision` = `fp16` (`2` bytes per element)
- Tensors per layer = `2` (Key and Value)

$$\text{KV bytes per token} = 2 \times L \times n_{\text{kv}} \times d_{\text{head}} \times 2$$
$$= 2 \times 28 \times 8 \times 128 \times 2 = \mathbf{114,688\text{ bytes/token}}$$

In binary KiB ($1\text{ KiB} = 1,024\text{ bytes}$):
$$\frac{114,688}{1,024} = \mathbf{112.00\text{ KiB/token}}$$

---

## 2. KV-Cache Memory per 4,096-Token Sequence

At `max_model_len = 4096`:
$$\text{KV bytes per seq} = 114,688 \times 4,096 = \mathbf{469,762,048\text{ bytes}}$$

Unit conversions:
- **MiB ($1024^2$):** $469,762,048 / 1,048,576 = \mathbf{448.00\text{ MiB}}$
- **GiB ($1024^3$):** $469,762,048 / 1,073,741,824 = \mathbf{0.4375\text{ GiB}}$
- **MB ($10^6$, decimal):** $\mathbf{469.762048\text{ MB}}$
- **GB ($10^9$, decimal):** $\mathbf{0.469762048\text{ GB}}$

---

## 3. Approximate Maximum Concurrent 4,096-Token Sequences

From `model_spec.md`:
- GPU capacity: `24 GB` (`gpu_memory_utilization = 0.92`)
- Model weights: `4.2 B` parameters in `fp16` (`2` bytes) = $4.2 \times 10^9 \times 2 = \mathbf{8.4 \times 10^9\text{ bytes}}$ ($8.4000\text{ GB}$ / $7.8231\text{ GiB}$)
- Non-KV runtime overhead: `assume ~1.6 GB`

### GB vs. GiB Ambiguity

`model_spec.md` writes `24 GB` for the NVIDIA L4 and `~1.6 GB` for runtime overhead without explicitly establishing whether those `GB` figures use decimal ($10^9$) or binary GiB ($1024^3$) units (whereas `4.2 B` parameters is decimal, $4.2 \times 10^9$). Rather than assuming one convention, the table below shows both interpretations:

| Interpretation | Usable VRAM ($0.92\times$) | Weights | Overhead | KV Budget | Exact 4096-tok Seqs | Max Whole Seqs |
|---|---:|---:|---:|---:|---:|---:|
| **Decimal GB** (`24e9` VRAM, `1.6e9` overhead) | 22.0800 GB | 8.4000 GB | 1.6000 GB | **12.0800 GB** (11.2504 GiB) | 25.7151 | **25** |
| **Binary GiB VRAM + Decimal overhead** (`24 GiB`, `1.6e9`) | 22.0800 GiB (23.7082 GB) | 7.8231 GiB | 1.4901 GiB | **13.7082 GB** (12.7668 GiB) | 29.1812 | **29** |
| **Binary GiB VRAM + Binary overhead** (`24 GiB`, `1.6 GiB`) | 22.0800 GiB (23.7082 GB) | 7.8231 GiB | 1.6000 GiB | **13.5902 GB** (12.6569 GiB) | 28.9300 | **28** |

---

## 4. Verification Against `bench_log.csv`

### Long-Context Rows (`prompt_len=3584, gen_len=512`, total `4,096` tokens)

Only these 6 rows test the 4,096-token concurrency ceiling against the decimal-GB KV budget ($12.08\text{ GB} \implies 25.715$ full sequences, max **25** whole concurrent sequences):

| `batch_size` | `prompt_len` | `gen_len` | Predicted Util ($\frac{\text{batch} \times 4096 \times 114688}{12.08\times 10^9}$) | `kv_cache_util` (log) | `preempted_seqs` (log) | `batch_size - preempted_seqs` |
|---:|---:|---:|---:|---:|---:|---:|
| 4 | 3584 | 512 | 0.156 | **0.16** | 0 | 4 |
| 8 | 3584 | 512 | 0.311 | **0.31** | 0 | 8 |
| 16 | 3584 | 512 | 0.622 | **0.62** | 0 | 16 |
| 24 | 3584 | 512 | 0.933 | **0.93** | 0 | 24 |
| 32 | 3584 | 512 | 1.244 (>1.0) | **0.97** | **7** | 25 |
| 48 | 3584 | 512 | 1.867 (>1.0) | **0.97** | **23** | 25 |

### Short-Context Rows (`prompt_len=512, gen_len=256`, total `768` tokens)

The 7 short-context rows (`batch_size` 1–64) remain unsaturated (`kv_cache_util` rises from `0.01` at batch 1–2 to `0.47` at batch 64, with `preempted_seqs = 0` throughout; predicted utilization at batch 64 is `0.467`). Because they use 768-token sequences and never saturate the KV cache, they **cannot** validate the 25-sequence ceiling for 4,096-token sequences—they only corroborate the per-token KV-cache size (`114,688` bytes/token) and total KV budget (~`12.08 GB`) in the unsaturated regime.

### What the Log Supports

1. **Per-token & budget match:** Both regimes match the decimal-GB `12.08 GB` KV budget (`kv_cache_util` matches predicted utilization to two decimal places across unsaturated rows).
2. **Preemption onset at 4,096 tokens:** At `batch_size = 24`, all 24 sequences complete with `preempted_seqs = 0` (`kv_cache_util = 0.93`). Preemptions appear only above 25 (`batch_size = 32` and `48`), where `kv_cache_util` plateaus at `0.97` ($\approx 25 / 25.715$).
3. **Careful interpretation of `preempted_seqs`:** `model_spec.md` defines `preempted_seqs` strictly as *"sequences the scheduler preempted at least once"*, not as an exact count of non-resident sequences (`batch_size - preempted_seqs` is not guaranteed by definition to equal simultaneously resident sequences, since preempted requests can later resume). Even so, `32 - 7 = 25` and `48 - 23 = 25`, together with `kv_cache_util = 0.97`, are **consistent with** a ~25-sequence residency limit for 4,096-token sequences.
