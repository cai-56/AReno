# Can four rows share one training step within 6 GiB?

[AReno #588](https://github.com/inclusionAI/AReno/issues/588) · [Fallback fix #737](https://github.com/inclusionAI/AReno/pull/737) · [Commands and pins](PROTOCOL.md) · [Tables](tables.md) · [Measurements](raw/) · [Single sequences and GRPO](../recheck/README.md)

**Yes. Enable either tested CCE path to fit all four rows at once, or keep the corrected dense scorer and process two successive packs of two rows.** Each path receives the same 12 batches in order until completion or a recorded allocation failure. A public Trainer update takes four fresh 1024-token rows, 256 supervised tokens and one optimizer step. We change how many rows enter each forward/backward pass. The 6 GiB limit applies to the PyTorch worker allocator on a 12 GB RTX 5070 Ti Laptop. No CPU offload, model compilation or quantization was used. The allocator cap excludes the CUDA context and allocations outside PyTorch.

**Update to #707.** [diplomatK reproduced the FP32 example on a 4090](https://github.com/inclusionAI/AReno/issues/588#issuecomment-8089237941) and addressed it in [35b20f3](https://github.com/inclusionAI/AReno/pull/707/commits/35b20f31207a627170a88f9b364219823134ac23). On the 5070 Ti Laptop, FP32 CCE passed 60/60 calls on the reproducer, up from 0/60. In the unshifted example, dW relative L2 fell from 1.37e−2 to 5.24e−8. The [BF16 +32 case](crosscheck.md#the-same-shifted-input-in-two-dtypes) still missed the gradient limit on both commits. In the [combined test](crosscheck.md#can-both-fixes-run-together), adding #737 to 35b20f3 reduced the fallback’s global LoRA gradient error from 2.54% to zero on the uneven batch. With CCE on, score and gradient digests were unchanged. The updated CCE also finished 12/12 capped four-row updates and produced the same adapter digest as 503e0af. In [four separate pairs](crosscheck.md#four-rows-per-bf16-update-at-35b20f3) at 35b20f3 it saved 4,040.65 MiB every time and ran faster in all four (pooled +6.46%, leave-one-out +5.67% to +7.62%). This measures the switch within 35b20f3. It cannot attribute a speed change to the new code across sessions. The six-round study, its figure and the model gradient tables below use **503e0af**.

![Allocated and reserved memory, all individual rates and separate OOM outcomes for each of 18 training choices](choices.svg)

## How to choose

| Goal | Measured outcome |
| ---- | ---- |
| Keep the dense path | With #737, two rows per pack finished all 12 capped updates at 5,070.69 MiB peak allocated. Four rows at once failed on the first update. |
| Fit a single four-row pack | Both off paths and both standalone dense scorers failed at step 1. Both enabled paths finished all 12 updates. Peak allocation reached 3,208.57 MiB on #701 and 3,505.32 MiB on #707, below the 3,822.35 MiB that #737 needed even at one row per pack. |
| Increase throughput | With all four rows in one pack, #701 reached 944 and #707 reached 811 tokens/s pooled. Each won only three of six pairs. Use the memory result to choose what fits, then time your workload locally. |

[HGinkgo’s #701](https://github.com/inclusionAI/AReno/pull/701) ties the head to the input embedding even with CCE disabled. [diplomatK’s #707](https://github.com/inclusionAI/AReno/pull/707) has its own runtime switch. Neither checkout contains #737. The [switch pairs](tables.md#switch-effects-within-each-commit) hold the commit and layout fixed. Comparing the original with #701 enabled also counts weight sharing. Comparing different packs changes accumulation as well.

**The number of rows scored together mattered.** At the same 4096 tokens per update, switching on CCE saved about 897–898 MiB for four one-row passes, 1,966–1,968 MiB for two two-row passes, and **4,040.65 MiB in every pair** for one four-row pass. On [one sequence of length 4096](../recheck/README.md) the saving was 2,664.74 MiB. That earlier workload had different inputs and 64 supervised sites, so the difference cannot be attributed solely to sequence length.

**Speed was much less repeatable.** On the four-row pack, #701 showed a speedup in each forward/reverse block and #707 changed sign. Even with the same dense scorer, all 72 loss and gradient norm pairs and all six allocation peaks agreed, yet rate changes ranged from −68.97% to +231.71%. Median device power readings for those trials ranged from 16.93 to 64.27 W. We retained all 108 trials, including 15 flagged for possible concurrent use. One [trial with one row per pass](raw/benchmark-m1-701-3.jsonl) included a 133.23 s step and a 195.12 s telemetry gap. A quiet start did not guarantee a quiet run. The [dense controls](tables.md#how-much-could-the-measured-speed-vary) show how much throughput varied with the original scorer on both paths. The [order check](tables.md#reversing-the-run-order) reverses all 18 configurations in every second round. The [individual pairs](tables.md#every-paired-cce-result) include every completed trial. The [separate output-head test](../evidence/tables.md#projection-and-backward-4096-tokens-and-1024-hidden-units) measures projection and backward without the rest of Trainer. Its peak cannot be subtracted directly from the training peak.

**The three saved adapters loaded across checkouts.** All nine [readbacks](tables.md#adapter-interchange) matched the saved tensor digest and produced the same eight greedy tokens as their same-checkout control. The largest rollout logp difference was 1.37e−6. After one update with a **fresh optimizer**, all six cross-checkout readers had different adapter digests from their controls. For exact continuation, changing scorer and resetting the optimizer would invalidate the comparison. The [repeated scalar traces](tables.md#repeated-scalar-traces) check twelve losses and gradient norms, including warmups. Matching those scalars alone would not establish adapter equality.

## Equal loss hid a gradient discrepancy

In a separate update, sequence lengths were 511, 1001, 1047 and 1537. The four loss masks select 1, 7, 49 and 64 tokens. The incoming gradient at each active site is −1/121. The reference materializes the BF16 projection, applies native FP32 log-softmax and gathers the labels.

| Seed | Original vs reference Δloss | Global relative L2 | Worst tensor | Absolute / reference L2 | Over 2% | #737 global / worst |
| ---- | ---- | ---- | ---- | ---- | ---- | ---- |
| [588](raw/audit-uneven-base-588.jsonl) | 0 | 2.540% | 10.077% | 0.0027439 / 0.027231 | 168/392 | [0 / 0](raw/audit-uneven-revised-588.jsonl) |
| [589](raw/audit-uneven-base-589.jsonl) | 0 | 2.475% | 10.726% | 0.0039499 / 0.036825 | 168/392 | [0 / 0](raw/audit-uneven-revised-589.jsonl) |
| [590](raw/audit-uneven-base-590.jsonl) | 0 | 2.470% | 9.911% | 0.0023223 / 0.023431 | 170/392 | [0 / 0](raw/audit-uneven-revised-590.jsonl) |

The largest relative error was on `layers.27.self_attn.q_proj.lora_B.weight` at seed 589. Across five layouts and three initializations, #737 matched all 61,389 selected logps and 5,880 pre-clip tensor comparisons, including 2,940 nonzero references. The [five layouts](tables.md#first-update-from-identical-weights) include the three equal-row packs, the uneven pack and one 4096-token sequence. Each comparison holds inputs, starting adapter and layout fixed.

With CCE on, the largest global errors across those layouts were 1.379% on #701 and 1.263% on #707. The worst individual tensors reached 3.749% and 3.617%. Changing just the reference normalization to FP64 also moved a tensor by 3.526% on these BF16 logits. Per-tensor comparisons help locate disagreements. The [issue](https://github.com/inclusionAI/AReno/issues/588) gives a gradient tolerance, and these extra model-level diagnostics do not define an additional acceptance rule.

### A two-logit check

Use BF16 logits `[0, −5.53125]` and select class 0. With the same probabilities p, the original path rounds −p·g and g separately to BF16. If the two magnitudes round to the same value, the selected gradient vanishes. With g = −1/128, the [two-entry gradient error](tables.md#two-logits-on-cpu) is 0.55%. At −1/121 it is 70.71%. The revised scorer matches both gradients. [Run it on CPU](two_logits.py) without model weights.

### Does this explain the model result?

At the native scale, 63/121 target derivatives vanished and another 46 were wrong but nonzero. The 63 lost entries account for only **7.35% of squared target error at the logits**. Restoring just those entries left 2.29–2.37% global LoRA error. Replacing all 121 target entries with the reference values was sufficient for an exact match on all three initializations. Replacing just the non-target entries left 2.47–2.54% error.

Computing only the residual in FP32 with the original normalizer still left **1.22–1.26%** global error and 21–22 tensors over 2% on each seed. This explains the second change in #737, which also matches the native FP32 row reduction. The seeds have different initial adapter and gradient hashes but the same initial score and target records. These are three backward passes on one batch, with one set of probabilities. The [intervention](tables.md#changing-the-gradient-scale-on-the-same-121-tokens) changes entries of the logit gradient before replaying the same backbone. No intervention reaches the optimizer. The [offline predictor](metrics.py) uses FP32 bit patterns and round-to-nearest-even to check which entries cancel. This analysis started after the first uneven batch, separately from the [original plan](design.md).

## Limits of the comparison

* **Packing alone changes the answer.** In the materialized controls, all 4092 selected scores matched when four one-row passes were combined into one four-row pass. The accumulated LoRA gradient still differed by 0.256–0.260% in relative L2. The single-pass gradient was representable in BF16, while 81.6–81.8% of nonzero entries in the accumulated gradient were not. Rounding to the nearest possible BF16 values gives a lower bound of 40.1–42.3% of the observed squared distance across seeds. See the [BF16 storage bound](tables.md#a-lower-bound-from-bf16-storage).
* **The reference rounds too.** On 252 [one-row probes](tables.md#when-the-reference-also-rounds) per path, all logps passed. Gradient misses versus materialized PyTorch were 193 on the original, zero on #737, 39 on #701 and 124 on #707. In 30 of #701’s misses its dW was closer to the analytical derivative. One [BF16 example](tables.md#two-examples-with-opposite-interpretations) has 5.88% relative dW error but just 1.86e−9 absolute error. The earlier [84 stress cases](../recheck/README.md) used a different input family. The [new #707 checkout](crosscheck.md#coverage-beyond-the-reproducer) reduced misses to 67. In 31 of those, dW was closer to the analytical derivative than the reference was.
* **First-step accuracy does not predict validation loss.** For native `train/logp_abs_diff_mean`, rewards, held-out loss and repeated 12-update trajectories, use the [independent earlier diagnostics](../recheck/README.md#training-diagnostics-and-limits). All results here use one Qwen3-0.6B revision, rank-8 LoRA and native attention.

## Check the evidence

Run `python3 -B packed/verify.py` at the artifact root. It checks file hashes, the experimental design, actual route and update records, reference digests and the numerical controls, then rebuilds all tables, the #707 follow-up and the figure. It requires Python 3.10+ and no third-party packages. [The protocol](PROTOCOL.md) includes the separate GPU reproduction commands.
