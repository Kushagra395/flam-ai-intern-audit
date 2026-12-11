# Part B3 — Goodput Reconciliation

All source rows come from `starter_kit_original/bench/bench_log.csv` and `starter_kit_original/REPORT_v0.md`. Calculations are reproduced by `partB-serving-capacity-throughput/scripts/b3-goodput-reconciliation.py`.

---

## 1. Auditing `REPORT_v0.md` Section 2 Claims

### Claim 1: "Longer prompts clearly give better GPU utilization" (`1311` vs `883 tok/s` at batch 16)
- **Source rows (`bench_log.csv`):**
  - Short prompt (`batch=16, prompt_len=512, gen_len=256, wall_clock_s=13.91`): `reported_tok_s = 883.2`
  - Long prompt (`batch=16, prompt_len=3584, gen_len=512, wall_clock_s=49.97`): `reported_tok_s = 1311.4`
- **What `reported_tok_s` actually measures:** Combined `(prompt_len + gen_len) * num_requests / wall_clock_s` (both input prompt tokens and generated output tokens).
- **Reality when measuring actual output goodput (`num_requests * gen_len / wall_clock_s`):**
  - Short prompt: $(16 \times 256) / 13.91 = \mathbf{294.46\text{ output tok/s}}$ (`33.3%` of `reported_tok_s`)
  - Long prompt: $(16 \times 512) / 49.97 = \mathbf{163.94\text{ output tok/s}}$ (`12.5%` of `reported_tok_s`)
  - **Result:** Long prompts delivered **`44.3%` lower** output goodput (`163.94` vs `294.46 tok/s`), even though `reported_tok_s` rose `+48.5%`!

### Claim 2: "Assume ~1600 tok/s per L4 (best observed) and scale linearly... batch 48 should give us ~3200 tok/s"
- **Source rows (`bench_log.csv`, `prompt_len=3584, gen_len=512`):**
  - `batch=24`: `reported_tok_s = 1607.4`, `wall_clock_s = 61.16`, `preempted_seqs = 0`
  - `batch=48`: `reported_tok_s = 1298.5`, `wall_clock_s = 151.41`, `preempted_seqs = 23`
- **Two errors in this projection:**
  1. `1,607.4 tok/s` is combined input + output `reported_tok_s`, not output goodput (`200.92 tok/s`).
  2. Doubling `batch=24` (`2 × 1607.4 = 3,214.8 tok/s`) assumes linear scaling past the ~25-sequence KV-cache ceiling from B1. In reality, `batch=48` triggers `23` preemptions and drops `reported_tok_s` to **`1,298.5 tok/s`** (`162.31` output tok/s) — **2.48× lower** than `3,214.8 tok/s`.

---

## 2. Honest Goodput for `batch_size=24, prompt_len=3584, gen_len=512`

From `bench_log.csv` row 12: `num_requests = 24`, `prompt_len = 3584`, `gen_len = 512`, `wall_clock_s = 61.16`, `reported_tok_s = 1607.4`.

### Method 1: Direct from generated output tokens and wall-clock time
$$\text{Total generated tokens} = 24 \times 512 = 12,288\text{ tokens}$$
$$\text{Output goodput} = \frac{12,288}{61.16\text{ s}} = \mathbf{200.9156\text{ tok/s}} \approx \mathbf{200.92\text{ tok/s}}$$

### Method 2: From `reported_tok_s` and the output-token fraction
$$\text{Output-token fraction} = \frac{\text{gen\_len}}{\text{prompt\_len} + \text{gen\_len}} = \frac{512}{3584 + 512} = \frac{512}{4096} = \frac{1}{8} = 0.125$$
$$\text{Output goodput} = 1607.4 \times 0.125 = \mathbf{200.9250\text{ tok/s}} \approx \mathbf{200.93\text{ tok/s}}$$

**Agreement:** Both independent methods agree within `0.0094 tok/s` (`0.0047%`), with the tiny difference due solely to 2-decimal rounding of `wall_clock_s` (`61.16`) and 1-decimal rounding of `reported_tok_s` (`1607.4`).

---

## 3. Throughput vs. Goodput (Why Prompt Tokens Inflate `reported_tok_s`)

- **Combined throughput (`reported_tok_s`):** Counts every token touched by the model — both the prompt tokens you send in (prefill) and the new tokens the model generates (decode).
- **Goodput (output tokens/s):** Counts only the **newly generated tokens** delivered to users per second (`num_requests * gen_len / wall_clock_s`).
- **Why long prompts look deceptively fast:** Prefill uses parallel computation across the `3,584` prompt token positions (`ttft_ms_p50 = 500.5 ms` at batch 24), which is compute-bound and achieves high token throughput. By contrast, autoregressive decoding generates tokens sequentially, with each step reading the model weights and accumulated KV cache (`itl_ms_p50 = 96.07 ms` at batch 24). Adding `3,584` fast prefill tokens into the same numerator as `512` slower decode tokens inflates `reported_tok_s` by `8×` (`1,607.4` vs `200.92 tok/s`), masking the fact that the `3584/512` sweep delivers lower output goodput than the `512/256` sweep (`163.94` vs `294.46 tok/s` at batch 16).

## 4. What `REPORT_v0.md` Should Have Said

- The `3584/512` sweep shows lower output goodput (`163.9 tok/s` vs `294.5 tok/s` at batch 16) and higher inter-token latency (`77.20 ms` vs `48.33 ms`), consistent with additional KV-cache/decode overhead—though KV-cache size is not proven to be the sole cause because both `prompt_len` (`3584` vs `512`) and `gen_len` (`512` vs `256`) differ between the two sweeps.
- For `4,096`-token requests on one L4, peak output goodput is **`~200.9 tok/s`** at `batch_size = 24` (`1,607.4` combined tok/s); pushing batch size to `32` or `48` saturates the 25-sequence KV cache, triggers preemptions, and **degrades** output goodput to `173.0` and `162.3 tok/s`.
