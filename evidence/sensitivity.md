# Thresholds, repeatability and hardware interference

## How can one parameter exceed 2% when the concatenated gradient passes?

The global ratio divides the L2 norm of the concatenated error by that of the concatenated reference. Its square is a weighted average of squared relative errors, with weights proportional to the squared reference norms. The worst tensor is a separate test.

| path | highest relative error, parameter | ref L2 | abs L2 | 2% of ref | rel % | share of squared error % |
|---|---|---|---|---|---|---|
| base | layers.27.self_attn.q_proj.lora_B.weight | 0.01313396 | 0.0003622062 | 0.0002626793 | 2.75778 | 0.13359 |
| fixed | layers.0.self_attn.q_proj.lora_B.weight | 0.006128365 | 0.0001310881 | 0.0001225673 | 2.13904 | 0.03357 |
| 701off | layers.27.self_attn.q_proj.lora_B.weight | 0.01313396 | 0.0003622062 | 0.0002626793 | 2.75778 | 0.13359 |
| 701 | layers.0.self_attn.q_proj.lora_B.weight | 0.006128365 | 0.0001143649 | 0.0001225673 | 1.86616 | 0.02130 |
| 707off | layers.27.self_attn.q_proj.lora_B.weight | 0.01313396 | 0.0003622062 | 0.0002626793 | 2.75778 | 0.13359 |
| 707 | layers.0.self_attn.q_proj.lora_B.weight | 0.006128365 | 0.0001395025 | 0.0001225673 | 2.27634 | 0.02830 |

Absolute error is derived from the recorded relative L2 and reference norm. The largest relative error in the fix exceeds its local budget by 8.52074e-06 L2 units. That parameter was not among the original three violations. Its small share of total squared error explains why both observations can hold. It does not waive a per-tensor threshold.

### Reproduction check on the first update

Seed 588, one BF16 1024-token sequence, 64 supervised targets, rank-8 LoRA. The independent capture uses the original projection followed by FP32 log_softmax and gather. It compares 392 FP32 accumulated LoRA gradients before clipping. Use the calibrate command in [PROTOCOL.md](PROTOCOL.md) to recapture them. These tensors are temporary. The archive keeps the scalar errors, names and reference norms.

SHA-256 of the input token IDs at step 1 is f6a9cb83ec4c9f69f2664785afe78d31116bbec116212c6d758d2fe253a37864.

| path | matched input IDs | loss max delta | grad norm max delta |
|---|---|---|---|
| base | 6/6 | 0 | 0 |
| fixed | 6/6 | 0 | 0 |
| 701off | 6/6 | 0 | 0 |
| 701 | 6/6 | 0 | 0 |
| 707off | 6/6 | 0 | 0 |
| 707 | 6/6 | 0 | 0 |

The table compares the untimed capture with the first update of every accepted timing round. Loss and norm agreement is a scalar cross-check. It cannot demonstrate per-element identity. The full per-parameter comparison is one instrumented update per path.

## Would the conclusion change without the device-memory screen?

Each path is paired with its own control in the same round. Percentages are input throughput changes. First uses all originally scheduled trials, including flags. Accepted uses the first full six-path block passing the memory screen. The range spans rounds. A sign change is a reason for caution.

| ctx | comparison | first % [min, max] | accepted % [min, max] | sign changed |
|---|---|---|---|---|
| 256 | fixed vs base | -1.7 [-15.2, +9.0] | +1.6 [-12.3, +22.4] | yes |
| 256 | 701 vs 701off | +2.7 [-19.1, +123.7] | +1.0 [-19.1, +8.4] | no |
| 256 | 707 vs 707off | +7.7 [-41.8, +25.4] | +0.7 [-15.9, +10.8] | no |
| 1024 | fixed vs base | +4.2 [-8.2, +12.3] | +4.2 [-4.1, +12.3] | no |
| 1024 | 701 vs 701off | +0.8 [-20.3, +70.4] | +0.8 [-13.1, +70.4] | no |
| 1024 | 707 vs 707off | -2.5 [-57.9, +2.2] | -0.1 [-23.8, +3.2] | no |
| 4096 | fixed vs base | -0.8 [-43.1, +1.0] | +0.5 [-2.2, +24.6] | yes |
| 4096 | 701 vs 701off | +3.5 [-34.8, +6.5] | +4.0 [-2.9, +6.5] | no |
| 4096 | 707 vs 707off | +4.5 [+3.7, +5.5] | +4.0 [-14.6, +4.7] | no |

### Accepted pairs by round, throughput change in percent

| ctx | comparison | round 1 | round 2 | round 3 | round 4 | round 5 | round 6 |
|---|---|---|---|---|---|---|---|
| 256 | fixed vs base | -2.48 | +22.39 | +11.21 | +2.68 | -12.29 | +0.45 |
| 256 | 701 vs 701off | -2.26 | +8.43 | +1.06 | +7.22 | -19.08 | +0.95 |
| 256 | 707 vs 707off | +2.51 | +10.32 | -15.86 | +10.80 | -1.04 | -5.66 |
| 1024 | fixed vs base | -2.13 | +6.82 | -4.13 | +5.21 | +12.33 | +3.19 |
| 1024 | 701 vs 701off | +70.44 | +1.78 | -13.14 | +1.29 | +0.35 | -9.84 |
| 1024 | 707 vs 707off | -0.11 | +2.16 | +3.23 | -0.14 | -23.80 | -4.85 |
| 4096 | fixed vs base | +24.60 | +0.91 | +1.27 | +0.01 | -2.21 | -1.32 |
| 4096 | 701 vs 701off | +6.11 | -2.94 | +3.79 | +6.52 | +3.69 | +4.22 |
| 4096 | 707 vs 707off | +0.37 | -14.56 | +4.53 | +4.67 | +4.39 | +3.67 |

### Interference flags and retained slow steps

The measured window runs from the start of step 3 through the end of step 12. Every flagged attempt triggers replacement of its complete block. Device usage covers all activity on this GPU. The cause of a large gap cannot be identified from these samples alone. Even one sample over the 1536 MiB margin is enough to flag a trial.

| flagged trial | over limit / sampled | max device minus reserved MiB | raw input tok/s | slowest step (s) |
|---|---|---|---|---|
| excluded-1-sft-701-256-2.jsonl | 9/9 | 1954.0 | 343.3 | 0.800 |
| excluded-1-sft-701-4096-1.jsonl | 2/77 | 1578.0 | 592.2 | 7.126 |
| excluded-1-sft-701-4096-2.jsonl | 109/109 | 5877.0 | 382.4 | 11.328 |
| excluded-1-sft-701-4096-3.jsonl | 157/171 | 6601.0 | 245.0 | 27.302 |
| excluded-1-sft-701off-1024-3.jsonl | 3/20 | 1591.0 | 575.1 | 2.133 |
| excluded-1-sft-701off-4096-2.jsonl | 7/116 | 1741.0 | 373.8 | 11.361 |
| excluded-1-sft-707-1024-3.jsonl | 50/50 | 5426.0 | 203.9 | 5.443 |
| excluded-1-sft-707-256-6.jsonl | 9/9 | 1762.0 | 313.6 | 0.906 |
| excluded-1-sft-707-4096-3.jsonl | 8/111 | 1709.0 | 383.6 | 11.066 |
| excluded-1-sft-707off-1024-3.jsonl | 3/22 | 1800.0 | 484.6 | 2.265 |
| excluded-1-sft-707off-256-3.jsonl | 17/20 | 1903.0 | 128.4 | 2.171 |
| excluded-1-sft-707off-4096-2.jsonl | 9/113 | 1732.0 | 379.4 | 11.667 |
| excluded-1-sft-base-256-1.jsonl | 3/11 | 3659.0 | 274.8 | 1.014 |
| excluded-1-sft-base-4096-1.jsonl | 9/82 | 2131.0 | 565.6 | 7.655 |
| excluded-1-sft-base-4096-2.jsonl | 8/111 | 1849.0 | 378.9 | 11.535 |
| excluded-1-sft-fixed-1024-3.jsonl | 2/24 | 2237.0 | 431.3 | 2.640 |
| excluded-1-sft-fixed-256-2.jsonl | 4/12 | 1756.0 | 250.0 | 1.171 |
| excluded-1-sft-fixed-4096-3.jsonl | 97/196 | 3600.0 | 215.4 | 58.329 |
| excluded-2-sft-701off-1024-3.jsonl | 10/22 | 1788.0 | 460.6 | 2.325 |
| excluded-2-sft-701off-4096-2.jsonl | 52/97 | 3052.0 | 462.0 | 11.636 |
| excluded-2-sft-707-1024-3.jsonl | 10/20 | 1806.0 | 455.5 | 2.626 |
| excluded-2-sft-707-256-2.jsonl | 6/17 | 1777.0 | 164.7 | 1.692 |
| excluded-2-sft-707off-256-1.jsonl | 2/10 | 5311.0 | 266.6 | 1.154 |
| excluded-2-sft-707off-4096-1.jsonl | 117/170 | 3824.0 | 256.7 | 22.762 |
| excluded-2-sft-707off-4096-3.jsonl | 1/78 | 1884.0 | 612.3 | 6.826 |
| excluded-2-sft-base-1024-3.jsonl | 5/26 | 1784.0 | 391.6 | 3.113 |
| excluded-2-sft-fixed-1024-3.jsonl | 9/22 | 1788.0 | 468.4 | 2.472 |
| excluded-2-sft-fixed-4096-1.jsonl | 145/197 | 4024.0 | 182.2 | 68.852 |
| excluded-3-sft-701off-1024-3.jsonl | 15/29 | 3322.0 | 346.2 | 3.406 |
| excluded-3-sft-base-4096-2.jsonl | 29/102 | 1563.0 | 437.8 | 11.356 |
| excluded-3-sft-fixed-4096-2.jsonl | 14/105 | 2928.0 | 393.2 | 11.604 |

### Sensitivity across every complete attempt

This additional reduction includes the original schedule and every repeated block, even retries that failed the hardware screen. Each change uses a matched control from that attempt. A block that ran more often gets extra weight in this descriptive view. The main results weight each scheduled round once.

| ctx | comparison | attempts | median gain % [min, max] |
|---|---|---|---|
| 256 | fixed vs base | 12 | +1.2 [-15.2, +22.4] |
| 256 | 701 vs 701off | 12 | +1.0 [-19.1, +123.7] |
| 256 | 707 vs 707off | 12 | +3.8 [-41.8, +25.4] |
| 1024 | fixed vs base | 9 | +3.2 [-8.7, +19.6] |
| 1024 | 701 vs 701off | 9 | +1.3 [-20.3, +70.4] |
| 1024 | 707 vs 707off | 9 | -0.1 [-57.9, +5.4] |
| 4096 | fixed vs base | 13 | +0.0 [-66.2, +24.6] |
| 4096 | 701 vs 701off | 13 | +3.3 [-38.8, +6.5] |
| 4096 | 707 vs 707off | 13 | +4.4 [-14.6, +110.5] |

The longest retained step at each context is shown to make long-tail latency visible.

| ctx | trial | step | public s | worker s | trial median public s | peak reserved MiB |
|---|---|---|---|---|---|---|
| 256 | sft-base-256-2.jsonl | 6 | 3.6502 | 1.0349 | 2.0806 | 3004 |
| 1024 | sft-701off-1024-1.jsonl | 8 | 5.4432 | 4.0565 | 1.3289 | 3800 |
| 4096 | sft-base-4096-1.jsonl | 5 | 15.8501 | 10.3117 | 13.7495 | 7896 |

## What changes with both CCE switches off?

The original, 701off and 707off call the same dense scoring route. These comparisons include all twelve updates per trial. The counts require both the SFT loss and the pre-clip gradient norm to match the original at the same step. Throughput retains the usual ten measured updates. A speed difference with 707off, which also has separate embedding and head storage, gives a useful indication of timing variation without a change in scoring algorithm. It is not a measurement of CCE.

| ctx | path | scalar matches | base minus path peak MiB [min, max] | paired gain vs base % [min, max] |
|---|---|---|---|---|
| 256 | 701off | 72/72 | [296.95, 296.95] | +5.4 [-6.0, +22.5] |
| 256 | 707off | 72/72 | [0.00, 0.00] | -5.2 [-18.9, +20.9] |
| 1024 | 701off | 72/72 | [298.50, 298.50] | +1.7 [-46.5, +9.7] |
| 1024 | 707off | 72/72 | [0.00, 0.00] | -1.1 [-5.6, +5.5] |
| 4096 | 701off | 72/72 | [296.75, 296.75] | -0.9 [-3.5, +25.2] |
| 4096 | 707off | 72/72 | [0.00, 0.00] | +0.3 [-2.4, +26.7] |

At 1024 tokens, seed 588 and round 1, the three dense controls have the following adapter digests. The hashes cover tensor names and contents. The updated adapter has taken one step on the held-out batch.

| path | initial | saved | reloaded | updated |
|---|---|---|---|---|
| base | `f1f1dfb12cd4` | `ea0b291348ae` | `ea0b291348ae` | `90c7ef2acdd4` |
| 701off | `f1f1dfb12cd4` | `ea0b291348ae` | `ea0b291348ae` | `90c7ef2acdd4` |
| 707off | `f1f1dfb12cd4` | `ea0b291348ae` | `ea0b291348ae` | `90c7ef2acdd4` |

### Variation at a fixed seed

Each curve consists of twelve pairs of scalar loss and gradient norm. The first differing step compares all accepted repeats of the same path and context, at seed 588 with identical input hashes. The spans are maximum minus minimum across repeats at a fixed step. The last two columns take the maximum such span over steps. Scalar equality cannot establish elementwise identity. The [pinned #707 implementation](https://github.com/inclusionAI/AReno/blob/503e0afb18a58924ba5dbc5990056af4ae367c66/areno/accel/cce.py#L85-L100) documents order variation with FP32 atomic reductions. These traces alone cannot establish a cause.

| ctx | path | distinct curves | first difference | step 1 loss span | step 1 norm span | max loss span | max norm span |
|---|---|---|---|---|---|---|---|
| 256 | base | 1 | — | 0 | 0 | 0 | 0 |
| 256 | fixed | 1 | — | 0 | 0 | 0 | 0 |
| 256 | 701off | 1 | — | 0 | 0 | 0 | 0 |
| 256 | 701 | 1 | — | 0 | 0 | 0 | 0 |
| 256 | 707off | 1 | — | 0 | 0 | 0 | 0 |
| 256 | 707 | 6 | 1 | 0 | 0.011919 | 0.014454 | 0.94139 |
| 1024 | base | 1 | — | 0 | 0 | 0 | 0 |
| 1024 | fixed | 1 | — | 0 | 0 | 0 | 0 |
| 1024 | 701off | 1 | — | 0 | 0 | 0 | 0 |
| 1024 | 701 | 1 | — | 0 | 0 | 0 | 0 |
| 1024 | 707off | 1 | — | 0 | 0 | 0 | 0 |
| 1024 | 707 | 3 | 9 | 0 | 0 | 0.003358 | 0.20949 |
| 4096 | base | 1 | — | 0 | 0 | 0 | 0 |
| 4096 | fixed | 1 | — | 0 | 0 | 0 | 0 |
| 4096 | 701off | 1 | — | 0 | 0 | 0 | 0 |
| 4096 | 701 | 1 | — | 0 | 0 | 0 | 0 |
| 4096 | 707off | 1 | — | 0 | 0 | 0 | 0 |
| 4096 | 707 | 1 | — | 0 | 0 | 0 | 0 |

### Dependence on any one round

For each comparison, compute per-round changes, omit each whole paired round in turn and recompute the median. The interval spans these medians. It is a sensitivity check, not a confidence interval. Positive memory savings mean the path used less peak allocated memory than its control.

| ctx | comparison | paired savings MiB [min, max] | median gain % | gain % omitting one round [min, max] |
|---|---|---|---|---|
| 256 | fixed vs base | [7.967, 7.967] | +1.57 | [+0.45, +2.68] |
| 256 | 701 vs 701off | [220.380, 220.380] | +1.00 | [+0.95, +1.06] |
| 256 | 707 vs 707off | [218.834, 218.834] | +0.73 | [-1.04, +2.51] |
| 1024 | fixed vs base | [-0.004, -0.004] | +4.20 | [+3.19, +5.21] |
| 1024 | 701 vs 701off | [897.251, 897.251] | +0.82 | [+0.35, +1.29] |
| 1024 | 707 vs 707off | [897.964, 897.964] | -0.13 | [-0.14, -0.11] |
| 4096 | fixed vs base | [-0.027, -0.027] | +0.46 | [+0.01, +0.91] |
| 4096 | 701 vs 701off | [2664.742, 2664.742] | +4.01 | [+3.79, +4.22] |
| 4096 | 707 vs 707off | [2664.744, 2664.744] | +4.03 | [+3.67, +4.39] |

### Sustained device load at 4096 tokens

The laptop can change power and frequency during a run. These are medians of whole-device samples at 90% GPU utilization or above during the accepted 4096-token windows. The threshold selects readings only. All training steps remain in the timing tables. Each cell on the right is the median public step time in seconds.

| round | samples | GPU W | SM MHz | peak °C | base | fixed | 701off | 701 | 707off | 707 |
|---|---|---|---|---|---|---|---|---|---|---|
| 1 | 500 | 45.3 | 922.0 | 62.3 | 13.749 | 11.100 | 11.026 | 10.452 | 10.868 | 10.845 |
| 2 | 597 | 45.3 | 922.0 | 64.0 | 10.826 | 10.725 | 10.961 | 10.315 | 10.733 | 12.692 |
| 3 | 395 | 64.6 | 1522.0 | 70.0 | 6.677 | 6.746 | 6.637 | 6.467 | 6.688 | 6.341 |
| 4 | 402 | 64.6 | 1537.0 | 70.0 | 6.669 | 6.652 | 6.898 | 6.338 | 6.769 | 6.431 |
| 5 | 393 | 64.6 | 1560.0 | 68.3 | 6.657 | 6.846 | 6.732 | 6.503 | 6.612 | 6.344 |
| 6 | 387 | 64.6 | 1582.0 | 68.7 | 6.622 | 6.712 | 6.598 | 6.334 | 6.631 | 6.397 |
