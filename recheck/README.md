# When is CCE worth enabling on a 12 GB GPU?

[AReno #588](https://github.com/inclusionAI/AReno/issues/588) · [PR #737](https://github.com/inclusionAI/AReno/pull/737) · [Reproduce](PROTOCOL.md) · [Tables](tables.md) · [Numeric records](raw/) · [Original study](../evidence/README.md)

**At 4096 tokens, enable CCE if memory is the constraint.** On Qwen3-0.6B, [HGinkgo's #701](https://github.com/inclusionAI/AReno/pull/701) and [diplomatK's #707](https://github.com/inclusionAI/AReno/pull/707) each reduced peak allocation by **2,664.74 MiB** across [all 13 pairs per implementation](tables.md#every-complete-cce-attempt-including-flagged-blocks), including seven blocks flagged for device load. The two savings agree to 0.01 MiB. Under a [6 GiB PyTorch allocator cap](tables.md#4096-tokens-with-a-6-gib-worker-allocator-cap), **both failed on update 1 with CCE off and both completed all 12 updates with CCE on**. This cap applies to the training worker on the same 12 GB GPU. The failed requests do not count toward the recorded peaks. The result does not establish a minimum device size.

## What changed during a full training step?

[The #701 author](https://github.com/inclusionAI/AReno/pull/701) measured a 4B model on an RTX 3090. [The #707 author](https://github.com/inclusionAI/AReno/pull/707) measured a 0.6B model on an RTX 4090. The table below holds the model, GPU and optimizer placement fixed across both implementations.

| Context | #701 saved | #707 saved | #701 paired / pooled throughput | #707 paired / pooled throughput |
|---:|---:|---:|---:|---:|
| 256 | 220.38 MiB | 218.83 MiB | +1.00% / +0.50% | +0.73% / −2.07% |
| 1024 | 897.25 MiB | 897.96 MiB | +0.82% / +8.61% | −0.13% / −4.36% |
| 4096 | 2,664.74 MiB | 2,664.74 MiB | +4.01% / +3.11% | +4.03% / −1.38% |

These [full updates](tables.md#same-commit-cce-comparisons-from-the-first-archive) used one RTX 5070 Ti Laptop, BF16, rank-8 LoRA, one sequence with 64 supervised positions, native attention and no optimizer offload. Both sides of a pair use the same commit. At 4096, #701 already saves **296.75 MiB** with CCE disabled because its embedding and head share storage. The table shows the additional savings from switching on CCE.

* **Tight budget at 4096.** Try #701 first at the measured revisions. Both candidates saved the same amount per full step. Only #701 passed all 84 high-confidence projection cases and kept every nonzero LoRA tensor within 2% on the first instrumented update. #707 had 47 stress failures and three outlying tensors. These constructed cases cannot estimate failure rates in training.
* **Room to spare.** At 256 or 1024 tokens each pooled speed result can change sign when one pair is removed. At 4096 both won five of six pairs. The paired column takes the median of six throughput ratios. The pooled column divides total off time by total on time over 60 steps per path and subtracts one. [Round 2](tables.md#all-six-archived-pairs-at-4096-tokens) alone flips the pooled sign for #707.
* **Variable load.** Sixteen of 34 original six-path blocks failed the memory screen. All remain [available](../evidence/sensitivity.md). Using every first attempt changes pooled throughput at 4096 to −8.23% for #701 and +4.47% for #707. Dropping one accepted round at a time gives +2.27% to +5.00% and −2.30% to +3.14%, respectively. Counting all 13 attempts gives −7.63% and +8.94%. This last comparison gives extra weight to retried rounds. Recheck speed under local load before choosing a default.
* **Two power levels.** In the [first two rounds](tables.md#earlier-and-later-4096-token-rounds) at 4096 tokens, pooled throughput changed by +1.40% and −7.63%. In the last four rounds it changed by +4.56% and +4.32%. Device readings moved from about 45 W to 65 W between these periods. Both candidates won all four later pairs. This comparison cannot separate power, run order and competing activity.

![At 4096 tokens the allocated savings hold in all 13 pairs. The pooled throughput change reverses sign for both candidates when including the flagged attempts.](sensitivity.svg)

## What happens in the output head alone?

The [trainable BF16 projection and backward](../evidence/tables.md#projection-and-backward-4096-tokens-and-1024-hidden-units) used 4096 tokens and 1024 hidden units. Cells give extra allocated MiB above resident inputs and median milliseconds. Both tiled candidates stayed below one dense logits tensor (256 or 512 MiB). The dispatcher also recorded no output that large for either candidate. These checks cover PyTorch-visible allocations. The dense fallback still receives logits.

| Vocabulary | Materialized FP32 log-softmax | Original dense | #701 on | #707 on |
|---:|---:|---:|---:|---:|
| 32768 | 1536.02 / 29.53 | 896.08 / 48.12 | 208.05 / 29.97 | 216.03 / 57.85 |
| 65536 | 3072.02 / 64.81 | 1408.08 / 83.46 | 272.05 / 54.20 | 408.03 / 102.17 |

On the [frozen Qwen3 head](../evidence/README.md#how-much-of-the-saving-comes-from-the-output-head) with 1024 real hidden states, #707 used less extra memory (11.29 vs 69.96 MiB) and took longer (27.57 vs 24.17 ms). Vocabulary, token count and trainability all differ between these tests. The [revised dense measurements](tables.md#4096--1024-projection-and-backward) were taken separately.

## Why recheck the dense fallback?

The original scorer rounded away 30 of 64 target derivatives in the [first real training example](../evidence/raw/replay-base.jsonl). The first patch kept the normalizer separate from the maximum and formed the target residual in FP32. It preserved all 64. Yet one query LoRA tensor still missed a stricter per-tensor threshold. Its absolute L2 error was 0.00013109 against a 0.00012257 budget. The tensor contributed just 0.034% of total squared error.

For example, on seed 588 the [first supervised position](raw/replay-revised.jsonl) has reference probability about 0.99995554. With upstream gradient −1/64, the positive term 0.01562431 rounds to 0.015625 in BF16 and cancels the negative term. The [BF16 midpoint](tables.md#when-early-rounding-cancels-the-target-gradient) is reached at probability **0.998046875** for this scale. All 30 positions above it lost the target derivative on the base. All 34 below it retained one. The revision matches the reference at position 959, including the small derivative −6.92904e−7.

The [same tensor](tables.md#pre-clip-gradients-on-the-first-sft-update), layer 0 query LoRA B, exceeded 2% on **all three** seeds with the first patch. There are 392 LoRA tensors. On the first update 196 have nonzero reference norms.

| Seed | Original global / worst | First patch global / worst | Revised global / worst | Tensors over 2% in original → first → revised |
|---:|---:|---:|---:|---:|
| 588 | 1.257% / 2.758% | 0.908% / 2.139% | 0 / 0 | 3 → 1 → 0 |
| 589 | 1.182% / 2.650% | 0.838% / 2.849% | 0 / 0 | 5 → 1 → 0 |
| 590 | 1.262% / 2.706% | 0.912% / 2.630% | 0 / 0 | 3 → 1 → 0 |

Each seed also has [two independent 12-step trajectories](tables.md#independent-revised-and-oracle-trajectories). One used the materialized reference and the other used the revised fallback. All 36 pre-update adapter digests, selected-score digests and pre-clip gradient digests matched their counterparts, as did the three final adapters. The **14,112** tensor comparisons included 13,524 nonzero references. Every absolute L2 error was zero. These runs reuse 12 SFT examples across three adapter initializations.

## What changed in the fallback?

The [frozen-head intervention](tables.md#target-entry-intervention-on-64-supervised-sites) located the discrepancy. With the first patch, 50 of 64 log denominators differed from native FP32 and 14 target gradients changed. Replacing only the target entries in the logit gradient reduced the hidden-state gradient error from 3.323e-8 to zero. No training update uses that intervention.

The [revision](https://github.com/cai-56/AReno/commit/46471709393224988d59b121473656d7bcadc0e5) uses the native FP32 log-softmax reduction on complete rows in a reusable buffer. At an argmax the negative log probability is the shifted log denominator. Backward recomputes probabilities in tiles. Both the single-sequence and packed [Qwen3 replays](tables.md#frozen-qwen3-replay) matched the reference for selected scores, loss and hidden-state gradient. Standard projection and high-confidence checks passed 18/18 and 84/84. For the standard FP32 cases the largest relative L2 errors were 4.07e-8 for dX and 4.04e-8 for dW.

**Costs.** Explicit vocabulary chunks, sharded inputs and rows wider than the 16 MiB cap retain tiled sums. At 151,936 columns, [extra forward allocation](tables.md#forward-scratch-above-live-qwen3-logits) for one row rose from 0.065 to 0.583 MiB because one full FP32 row must fit. At 256 rows it fell from 16.005 to 15.656 MiB. [Full Trainer runs](tables.md#public-trainer-updates) at 4096 tokens peaked at 7,546.00 MiB versus 7,545.97 for the base. The revised path won four of six pairs, median +0.20%, but pooled throughput moved from 584.77 to 583.80 tokens/s (−0.17%). The synchronized worker changed by −0.40%. This is a numerical fix with no demonstrated speedup.

At 1024 tokens, the pooled change of +11.51% falls to +0.86% [without round 1](tables.md#sensitivity-to-complete-block-replacement-in-the-new-dense-timings) and becomes −32.10% using first attempts before screening. At 256 tokens, pooled wall and worker changes have opposite signs. The new timings retained 12 complete three-path blocks and archived all seven flagged attempts. Every attempt at a given length and revision gave the same [12-step loss and gradient-norm trace](tables.md#all-dense-trials-including-flagged-blocks).

**Limits.** In 240 [long-tail cases](tables.md#long-tails-of-small-logits), the original, first and revised versions exceeded the gradient tolerance on 192, 54 and 0 rows. At vocabulary 8193, margin 25 and upstream 0.25, both the revision and the FP32 reference produced a zero target derivative where the [analytic value](tables.md#how-closely-do-individual-target-derivatives-match-the-analytic-value) is about 2.84e-8. On 36 of 105 active FP32 rows the first patch was closer to the analytic target. This revision targets consistency with the specified FP32 reference.

## Can this change coexist with either candidate?

Yes, on the [two temporary combinations](tables.md#temporary-combinations-with-the-revised-fallback) tested separately. Applying the six files to each pinned tree passed 70 focused tests with #701 and 45 with #707. At 1024 tokens on seed 588 both **disabled** paths went from 1.257% global gradient error and three tensors over 2% to zero error. This held with either shared or separate head storage.

With CCE **enabled**, #701's worst tensor measured 1.866% and #707's 2.276%, matching the original observations to three decimal places. The fallback change leaves their CCE kernels alone. This is a one-step compatibility test. All CCE timings and budget tests use the unmodified candidate commits.

## How much does a repeated backward pass vary?

The [frozen head](tables.md#frozen-head-repeatability) returned identical scores on ten repeats of each path. Only #707 had multiple dX digests, eight at 256 tokens and two at 1024. Here dX is the gradient with respect to the input of the output head.

A [fresh series on #707](tables.md#repeat-backward-through-one-fixed-model-graph) propagated each dX through the same model graph. At 256 tokens, at most three entries changed relative to the first call. The largest dX difference was 9.75e−8 of the oracle norm. The LoRA gradients varied by as much as **1.2785%** of their oracle norm, with four distinct digests. Their largest error against the oracle was 1.3553%. At 1024 tokens the two dX patterns gave identical LoRA gradients. Reusing the same dX as a control gave identical gradients at both lengths.

A [single-value intervention](tables.md#swapping-one-observed-hidden-gradient-value) used ten more calls. At 256 tokens there were seven distinct substitutions. With the rest of dX held at call 1, two changed the LoRA gradient. Call 5 differed at five positions. Changing only row 249, feature 448 by 5.82e−11 reproduced its full LoRA gradient digest. The absolute gradient gap was 0.01937, or **1.119%** of the reference norm. On a materialized dX background the same change gave 0.949%. Row 237, feature 107 had no effect on the first background but gave 0.951% on the second. All repeats of identical values matched. At 1024 tokens this series had no differing values to swap.

This identifies sensitivity in one fixed backward pass. Which entries change can vary across series. These substitutions never enter training, and they cannot establish the cause of a previous run’s timing or reward.

## Training diagnostics and limits

[All 11 new adapter reloads](tables.md#adapter-reload-and-held-out-loss) matched the saved weights and greedy tokens with zero logp discrepancy, as did the [original 14](../evidence/README.md#does-a-saved-adapter-survive-reload). Six of the 11 came from flagged timing blocks. Each reload made a further update with a fresh optimizer. In [runs without gradient capture](tables.md#independent-runs-without-gradient-capture), all 36 losses and gradient norms matched the captured runs and the three saved adapters matched the oracle.

Across three seeds and eight held-out examples, the mean loss **rose** from 0.885447 on the base to 0.886103 on the revision (+0.074%). The first patch measured 0.885054. Matching a reference gradient does not imply better validation loss.

The [original addition task](tables.md#original-addition-grpo-diagnostic) reached a ceiling. The mean native `train/logp_abs_diff_mean` over four seeds rose from 0.012853 on the base to 0.014201 on the revision. All four [first token batches](tables.md#grpo-token-batch-agreement-by-seed) matched with an initial metric gap below 4e-7. By the measured updates only 31 of 40 batches matched. The native metric includes rollout behavior. We retain every update in its specified measurement window.

The second [mixed arithmetic task](tables.md#mixed-arithmetic-grpo-diagnostic) included subtraction and multiplication. Here the mean native difference **fell** from 0.021538 to 0.020244. There were 19 and 20 nonzero-gradient updates out of 48 on the base and revision, compared with eight each on addition. Only 29 of the 40 measured batches matched. The last four updates yielded 51/64 correct first integers for both dense paths and 52/64 for each CCE implementation. One additional correct response changes this ranking. See [all twelve rewards](tables.md#mixed-arithmetic-mean-reward-by-update) before interpreting a final-window score. Neither task establishes a general quality advantage.

## Check the evidence

Run `python3 -B recheck/verify.py` from the artifact checkout. It verifies both manifests, regenerates the tables and figure and checks paired inputs, step counters, rewards, tensor norms and digests with only the Python standard library. The [protocol](PROTOCOL.md) includes source revisions, model checksums, commands and fields retained. [Test counts](checks.json) cover the revised checkout and compatibility suites. The [original archive](../evidence/README.md) remains unchanged. Its `fixed` rows refer to the **first** patch.
