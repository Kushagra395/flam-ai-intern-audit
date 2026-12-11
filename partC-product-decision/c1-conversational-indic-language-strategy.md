# Part C — Decision Memo: Conversational Indian-Language Responses

**To:** Product & Engineering Leadership | **Recommendation:** **(c) Prompt engineering only** (gate **Hindi & Kannada** on human review; keep **Tamil, Telugu, Bengali, Marathi** provisional).

## 1. Option Comparison (1× A100-80GB / 2 wks dev; 1 Hin+Kan reviewer 10 h/wk; 3-wk launch; \$0 API)

*Note: Part C does not specify production serving hardware (if served on Part B's 24 GB L4, KV cache is already tight).*

| Criterion | (a) SFT on Synthetic Pairs | (b) $\le 1$B Inference Rewriter | (c) Prompt Engineering Only |
|---|---|---|---|
| **Delivery & data risk** | Possible in 2 wks, but \$0 API requires self-generated data; high QA & regression risk | Possible, but still needs paired data + adds a second model component | **Lowest risk**; zero training data or weight changes |
| **Serving & latency** | Same serving footprint | Adds rewrite latency, drift risk, & extra VRAM (risky if on L4) | **Zero** extra models; tiny prompt overhead |
| **3-wk feasibility** | Tight (data + SFT + eval) | Tight (data + train + dual-model serving) | **Fastest loop** (Day-1 testable) & **instant rollback** |

## 2. Explicit Assumptions (Proposed, Not Measured)

- Responses average `~150` input + `~100` output tokens (`250` tok/response, excluding template overhead).
- Blind human review takes `2 min/pair`, plus `1.5 h` rubric calibration and `1.0 h` edge-case review.

## 3. Back-of-Envelope Arithmetic

- **Eval volume & tokens:** $50\text{ prompts/lang} \times 6\text{ langs} = 300\text{ prompts}$; $\times 2\text{ configs (baseline vs. casual)} = \mathbf{600\text{ responses}}$; $600 \times (150 + 100) = \mathbf{150,000\text{ tokens}}$ (estimated token volume, not measured GPU runtime).
- **Training/serving cost:** No fine-tuning or additional model training is required; the provided A100-80GB allocation is used only for evaluation (monetary cost unspecified), and **0** extra serving models are added.
- **Reviewer load:** $100\text{ blind pairs (50 Hin + 50 Kan)} \times 2\text{ min} = 200\text{ min} = \mathbf{3.33\text{ h}}$ + `1.5 h` calibration + `1.0 h` review = **$\mathbf{5.83\text{ h}}$**, planned out of Week 1's `10 h` budget (leaving `4.17 h` buffer). Meeting the Day-3 gate assumes the reviewer can schedule these `5.83 h` within Days 1–3.

## 4. Success Metric & Kill Criterion (Internal Decision Gate)

- **Success metric ($N=50$ blind A/B pairs each in Hindi & Kannada):**
  1. **$\ge 70\%$** preference ($\ge 35/50$ wins; ties count as non-wins, making this test conservative) in **both** languages. Under 50 independent pairwise trials, no ties, and $50\%$ null probability, $P(X \ge 35) = 0.0033$. Because **one** reviewer scores all pairs, this is a practical internal gate—not population-wide proof.
  2. **$\ge 95\%$** meaning preservation ($\ge 48/50$ intact) and `0` critical errors, **separately in both Hindi and Kannada**.
- **Kill criterion:** By **end of Day 3**, if **either** Hindi or Kannada scores $< 70\%$ preference, $< 95\%$ meaning preservation, or $\ge 1$ critical error after one bounded iteration, **stop Option (c)** and pivot (narrow scope or extend timeline for scoped LoRA/SFT).

## 5. Day-1 to Day-3 Execution Plan

- **Day 1:** Freeze baseline model/decoding, finalize `300` prompts (`50` × 6 langs), generate `600` responses, and run `1.5 h` rubric calibration.
- **Day 2:** Conduct blind randomized Hindi (`50` pairs) and Kannada (`50` pairs) review (`~3.33 h`).
- **Day 3:** Inspect failures (`1.0 h`), run at most one bounded prompt iteration, and apply the kill gate. Hindi and Kannada proceed only if they pass; the other four languages remain **provisional** until native-speaker validation is staffed.
