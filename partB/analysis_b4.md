# Part B4 — Serving-Stack Counter to Confirm the B2 Mechanism

## 1. Facts vs. Proposed Instrumentation

- **Established from `starter_kit_original/bench/`:** `model_spec.md` and `bench_log.csv` do not specify which serving engine FLAM runs or which internal scheduler/memory counters are currently exported. Neither counter proposed below is confirmed to exist in FLAM's current stack.
- **Proposed primary counter:** **Recomputed Prefill Tokens**, defined as:
  $$\text{recomputed\_prefill\_tokens} = \text{engine\_processed\_prompt\_tokens} - \text{submitted\_prompt\_tokens}$$
  (or as a dimensionless ratio $\frac{\text{engine\_processed\_prompt\_tokens}}{\text{submitted\_prompt\_tokens}}$), measured in **tokens** per benchmark run and segmented by **`batch_size`** and **`prompt_len`**.
- **Exact measurement scope:** Both terms must cover the **exact same request set and measurement window**. `submitted_prompt_tokens` counts each client-submitted prompt exactly once (`num_requests * prompt_len`), whereas `engine_processed_prompt_tokens` must count **all** prompt-processing tokens executed by the engine's forward pass—including any repeated prefill work triggered after preemption.
- **Prefix-caching limitation:** In `bench_log.csv`, all `num_requests` in a run submit identical prompts (`model_spec.md`). If the serving engine enables automatic prefix caching (shared-prompt KV reuse), later requests skip prefilling cached prefix tokens—which can make `engine_processed_prompt_tokens` *lower* than `submitted_prompt_tokens` and mask recomputation. To prevent cached tokens from distorting the counter, either disable prefix caching during the diagnostic run or instrument `recomputed_prefill_tokens` strictly as **post-preemption re-prefilled tokens** (or subtract only *uncached* initial prompt tokens from *uncached* engine-processed prefill tokens).
- **Why this beats GPU utilization:** GPU utilization alone cannot distinguish productive decode from redundant prefill recomputation.

---

## 2. Conditional Estimates at `batch_size` 24 vs. 32 and 48 (`prompt_len=3584, gen_len=512`)

Because `model_spec.md` defines `preempted_seqs` only as *"sequences the scheduler preempted at least once"*, it does not prove how many times a sequence was preempted or whether preemption triggered full recomputation. The non-zero values below are **conditional estimates** under the explicit assumption that each sequence in `preempted_seqs` triggers **one** complete `3,584`-token prefill recomputation:

| `batch_size` | `preempted_seqs` (logged) | `submitted_prompt_tokens` (`batch × 3584`) | Conditional Estimate if 1× Full Recomputation/Preempted Seq | Expected if No Recomputation (e.g. Swap) |
|---:|---:|---:|---:|---:|
| **24** | 0 | `86,016` | **`0`** (`1.00×` submitted) | **`0`** (`1.00×` submitted) |
| **32** | 7 | `114,688` | **`~25,088` tokens** (`7 × 3,584`, `~1.22×` submitted) | **`0`** (`1.00×` submitted) |
| **48** | 23 | `172,032` | **`~82,432` tokens** (`23 × 3,584`, `~1.48×` submitted) | **`0`** (`1.00×` submitted) |

Actual measured recomputation could be **higher** (if sequences are preempted multiple times or already-generated tokens are also recomputed), **lower** (if only partial/prefix state is recomputed), or **`0`** (if the scheduler uses CPU-GPU KV swapping or another non-recomputing mechanism).

---

## 3. Interpreting the Results & Secondary Diagnostic

- **Supports recomputation:** If `recomputed_prefill_tokens` is `0` at `batch=24` (and across the unsaturated `prompt_len=512` sweep) and jumps into the tens of thousands at `batch=32` and `batch=48`, it directly confirms preemption-driven prefill recomputation.
- **Weakens recomputation:** If the counter is correctly instrumented and stays `0` at `batch=32` and `48` despite `preempted_seqs = 7` and `23`, the recomputation hypothesis is weakened. However, a zero recomputation count **does not automatically prove CPU-GPU swapping**.
- **Secondary diagnostic (to test for swapping):** Pull **KV-cache CPU-GPU swap bytes** (`kv_swap_bytes_total`, in **bytes** or **GB**, segmented by `batch_size` and `prompt_len`, also not confirmed to exist in the current stack). Since each `4,096`-token sequence holds `~0.47 GB` of KV cache, CPU-GPU swapping would appear as `0` at `batch=24` and multi-GB PCIe transfer volume at `batch=32` and `48`. If both `recomputed_prefill_tokens` and `kv_swap_bytes_total` remain `0`, neither mechanism explains the slowdown and further profiling is required (the current benchmark does not identify other causes).
