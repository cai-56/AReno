# Supplemental measurements

## Pre-clip gradients on the first SFT update

| Seed | Path | Max logp abs | Loss abs | Grad abs L2 | Ref L2 | Global % | Worst nonzero % | Over limit | Layer 0 query B abs L2 |
|---|---|---|---|---|---|---|---|---|---|
| 588 | base | 1.90735e-06 | 2.38419e-07 | 0.00990985 | 0.78829 | 1.257133 | 2.757782 | 3 | 0.0001223 |
| 588 | prior | 1.60933e-06 | 0 | 0.0071551 | 0.78829 | 0.907674 | 2.139038 | 1 | 0.000131088 |
| 588 | revised | 0 | 0 | 0 | 0.78829 | 0.000000 | 0.000000 | 0 | 0 |
| 589 | base | 1.90735e-06 | 2.38419e-07 | 0.00906576 | 0.767246 | 1.181597 | 2.649694 | 5 | 0.000118482 |
| 589 | prior | 1.60933e-06 | 0 | 0.00643104 | 0.767246 | 0.838198 | 2.848724 | 1 | 0.000151431 |
| 589 | revised | 0 | 0 | 0 | 0.767246 | 0.000000 | 0.000000 | 0 | 0 |
| 590 | base | 1.90735e-06 | 2.38419e-07 | 0.00974653 | 0.772418 | 1.261820 | 2.706303 | 3 | 0.000133381 |
| 590 | prior | 1.60933e-06 | 0 | 0.0070456 | 0.772418 | 0.912148 | 2.630430 | 1 | 0.000194484 |
| 590 | revised | 0 | 0 | 0 | 0.772418 | 0.000000 | 0.000000 | 0 | 0 |

## Independent revised and oracle trajectories

| Seed | Same starting weights | Same score hash | Same gradient hash | Same-point tensors | Nonzero references | Over limit | Max global % | Max tensor % | Same final adapter |
|---|---|---|---|---|---|---|---|---|---|
| 588 | 12/12 | 12/12 | 12/12 | 4704 | 4508 | 0 | 0 | 0 | yes |
| 589 | 12/12 | 12/12 | 12/12 | 4704 | 4508 | 0 | 0 | 0 | yes |
| 590 | 12/12 | 12/12 | 12/12 | 4704 | 4508 | 0 | 0 | 0 | yes |

Only comparisons with matching pre-update adapter digests enter the tensor counts. A zero reference requires an exactly zero error. Gradient hashes cover the entire set of 392 tensors for each step. The score hash covers all 1023 selected log probabilities.

## 4096 tokens with a 6 GiB worker allocator cap

| Commit / CCE | Updates completed | Failed update | Max allocated MiB | Max reserved MiB | Device free at failure MiB |
|---|---|---|---|---|---|
| #701 off | 0 | 1 | 4987.93 | 5198.00 | 5854.00 |
| #701 on | 12 | – | 4584.48 | 4816.00 | – |
| #707 off | 0 | 1 | 5284.71 | 5674.00 | 5602.00 |
| #707 on | 12 | – | 4881.22 | 5108.00 | – |

Includes warmups. The cap applies to the PyTorch allocator in one process on the same larger GPU. This does not establish the minimum GPU capacity.

## Same-commit CCE comparisons from the first archive

| Tokens | CCE | Allocated MiB saved min to max | Median paired % | Wins | Pooled % | Pooled % leaving out one pair | Pooled worker % | Pooled % on first attempts |
|---|---|---|---|---|---|---|---|---|
| 256 | #701 | 220.38 to 220.38 | +1.00 | 4/6 | +0.50 | -2.07 to +3.58 | +2.97 | +12.88 |
| 256 | #707 | 218.83 to 218.83 | +0.73 | 3/6 | -2.07 | -5.46 to +4.36 | +1.28 | +2.48 |
| 1024 | #701 | 897.25 to 897.25 | +0.82 | 4/6 | +8.61 | -3.36 to +12.82 | +19.33 | +4.46 |
| 1024 | #707 | 897.96 to 897.96 | -0.13 | 2/6 | -4.36 | -6.49 to +0.33 | -8.79 | -27.56 |
| 4096 | #701 | 2664.74 to 2664.74 | +4.01 | 5/6 | +3.11 | +2.27 to +5.00 | +5.41 | -8.23 |
| 4096 | #707 | 2664.74 to 2664.74 | +4.03 | 5/6 | -1.38 | -2.30 to +3.14 | -0.85 | +4.47 |

Each paired change compares 10-step throughput within one round. Pooled changes use all 60 measured steps per path. The omission range drops a different complete pair each time. It is a sensitivity check, not a confidence interval. The last column uses the six original attempts before applying the device-memory screen.

## All six archived pairs at 4096 tokens

| CCE | Round | Off wall s | On wall s | Wall s saved | Worker s saved | Device minus reserved MiB off / on |
|---|---|---|---|---|---|---|
| #701 | 1 | 110.71 | 104.34 | +6.38 | +5.30 | 279 / 279 |
| #701 | 2 | 109.87 | 113.20 | -3.33 | +6.46 | 362 / 362 |
| #701 | 3 | 67.14 | 64.69 | +2.45 | +2.29 | 394 / 386 |
| #701 | 4 | 69.02 | 64.80 | +4.22 | +3.86 | 394 / 394 |
| #701 | 5 | 67.24 | 64.85 | +2.40 | +2.40 | 394 / 394 |
| #701 | 6 | 66.60 | 63.90 | +2.70 | +3.10 | 393 / 391 |
| #707 | 1 | 109.47 | 109.07 | +0.40 | +3.52 | 279 / 271 |
| #707 | 2 | 107.37 | 125.67 | -18.30 | -18.32 | 362 / 1504 |
| #707 | 3 | 67.06 | 64.15 | +2.91 | +2.13 | 394 / 394 |
| #707 | 4 | 68.26 | 65.21 | +3.05 | +3.22 | 394 / 386 |
| #707 | 5 | 66.91 | 64.10 | +2.81 | +3.26 | 394 / 394 |
| #707 | 6 | 66.34 | 63.99 | +2.35 | +2.32 | 386 / 386 |

Times sum ten synchronized updates per path. Device minus reserved compares two peaks within the measured window. They need not occur at the same time.

## Earlier and later 4096 token rounds

| CCE | Rounds | Updates per state | Wins | Pooled % | Pooled worker % |
|---|---|---|---|---|---|
| #701 | 1–2 | 20 | 1/2 | +1.40 | +6.08 |
| #701 | 3–6 | 40 | 4/4 | +4.56 | +4.88 |
| #707 | 1–2 | 20 | 1/2 | -7.63 | -6.85 |
| #707 | 3–6 | 40 | 4/4 | +4.32 | +4.59 |

The two periods follow a change in the [recorded laptop telemetry](../evidence/sensitivity.md). Round medians across all six paths were 45.3 W and 922 MHz for rounds 1–2, then 64.6 W and 1522–1582 MHz for rounds 3–6. Telemetry medians use readings at or above 90% device utilization. This post-hoc partition keeps every accepted step and both time intervals. The order, external load and clocks were not controlled independently.

## Every complete CCE attempt including flagged blocks

| Tokens | CCE | Pairs | Allocated MiB saved min to max | Reserved MiB saved min to max | Median paired % | Wins | Pooled % |
|---|---|---|---|---|---|---|---|
| 256 | #701 | 12 | 220.38 to 220.38 | 76.00 to 76.00 | +1.00 | 8/12 | +6.98 |
| 256 | #707 | 12 | 218.83 to 218.83 | 314.00 to 314.00 | +3.79 | 8/12 | +0.57 |
| 1024 | #701 | 9 | 897.25 to 897.25 | 1128.00 to 1128.00 | +1.29 | 6/9 | +3.65 |
| 1024 | #707 | 9 | 897.96 to 897.96 | 1124.00 to 1124.00 | -0.14 | 3/9 | -20.13 |
| 4096 | #701 | 13 | 2664.74 to 2664.74 | 2772.00 to 2772.00 | +3.32 | 9/13 | -7.63 |
| 4096 | #707 | 13 | 2664.74 to 2664.74 | 2788.00 to 2788.00 | +4.39 | 12/13 | +8.94 |

This post-hoc view includes every complete on/off pair from the first archive. A round that required retries contributes more than once. It tests whether the decision depends on the load screen. The main results use each scheduled round once.

## Temporary combinations with the revised fallback

| Path | CCE | Shared storage | Max logp abs | Loss abs | Grad abs L2 | Global % before → after | Worst % before → after | Above 2% before → after |
|---|---|---|---|---|---|---|---|---|
| #701 | off | yes | 0 | 0 | 0 | 1.25713 → 0.00000 | 2.75778 → 0.00000 | 3 → 0 |
| #701 | on | yes | 1.3113e-06 | 0 | 0.00783624 | 0.99408 → 0.99408 | 1.86616 → 1.86616 | 0 → 0 |
| #707 | off | no | 0 | 0 | 0 | 1.25713 → 0.00000 | 2.75778 → 0.00000 | 3 → 0 |
| #707 | on | no | 2.38419e-06 | 2.98023e-07 | 0.00829278 | 1.05200 → 1.05200 | 2.27634 → 2.27634 | 3 → 3 |

Before uses the original candidate. After applies just the six-file change to that candidate. Each number is a comparison against a separate materialized first update, not a measurement of the difference between checkouts. No combination was used for timings.

## Frozen-head repeatability

| Tokens | Path | Distinct score hashes | Distinct dX hashes | Most changed elements vs first | Largest dX deviation vs first | Largest dX error vs oracle |
|---|---|---|---|---|---|---|
| 256 | base | 1/10 | 1/10 | 0 | 0 | 0.00280717 |
| 256 | revised | 1/10 | 1/10 | 0 | 0 | 0 |
| 256 | 701 | 1/10 | 1/10 | 0 | 0 | 0.00165707 |
| 256 | 707 | 1/10 | 8/10 | 3 | 9.753e-08 | 0.00133659 |
| 1024 | base | 1/10 | 1/10 | 0 | 0 | 0.00299779 |
| 1024 | revised | 1/10 | 1/10 | 0 | 0 | 0 |
| 1024 | 701 | 1/10 | 1/10 | 0 | 0 | 0.00106551 |
| 1024 | 707 | 1/10 | 2/10 | 1 | 2.43925e-11 | 0.000866631 |

Two warmups precede ten calls in one process per path. Both deviations are L2 ratios with the same oracle dX norm in the denominator. The first measured call is the anchor. Hash counts track bit patterns, while changed elements use numeric inequality.

## Repeat backward through one fixed model graph

| Tokens | Distinct dX / 10 | Distinct LoRA gradients / 10 | Changed dX elements | Max dX spread | Max LoRA spread | Max control spread | LoRA norm range | Max LoRA error vs oracle |
|---|---|---|---|---|---|---|---|---|
| 256 | 7 | 4 | 3 | 9.753e-08 | 0.0127849 | 0 | 1.73007 to 1.73969 | 0.0135534 |
| 1024 | 2 | 1 | 1 | 2.43925e-11 | 0 | 0 | 0.78868 to 0.78868 | 0.01052 |

This follow-up uses a fresh series on the pinned #707. The anchor is the first of ten calls. Each dX and then the unchanged anchor are propagated through the same backbone graph. Spread is the largest L2 distance to the first call divided by the corresponding oracle norm. The last column instead compares each result with the materialized oracle. The control column uses the ten repeated anchor passes. These extra derivatives do not enter the optimizer.

## Swapping one observed hidden gradient value

| Tokens | First donor | Row, feature | First → alternate | dX gap, absolute / relative | LoRA gap on call 1, absolute / relative | Full donor gradient recovered | LoRA gap on oracle background, relative |
|---|---|---|---|---|---|---|---|
| 256 | 2 | 206, 507 | -5.997717e-07 → -5.960464e-07 | 3.72529e-09 / 9.75181e-08 | 0.01281 / 0.007403 | Yes | 0.00648137 |
| 256 | 2 | 219, 456 | -9.778887e-08 → -9.732321e-08 | 4.65661e-10 / 1.21898e-08 | 0 / 0 | No | 0 |
| 256 | 2 | 237, 107 | -1.222361e-08 → -1.228182e-08 | 5.82077e-11 / 1.52372e-09 | 0 / 0 | No | 0.00951228 |
| 256 | 2 | 238, 240 | -2.799538e-12 → -2.785328e-12 | 1.42109e-14 / 3.72002e-13 | 0 / 0 | No | 0 |
| 256 | 3 | 243, 321 | -3.547029e-10 → -3.528839e-10 | 1.81899e-12 / 4.76162e-11 | 0 / 0 | Yes | 0 |
| 256 | 3 | 244, 433 | 2.017941e-12 → 2.003731e-12 | 1.42109e-14 / 3.72002e-13 | 0 / 0 | Yes | 0 |
| 256 | 5 | 249, 448 | -1.461012e-08 → -1.455192e-08 | 5.82077e-11 / 1.52372e-09 | 0.0193656 / 0.0111916 | Yes | 0.00948637 |
| 1024 | None | — | — | — | — | — | — |

Each row uses one distinct substitution from ten new calls. Row and feature start at zero. The first donor is the earliest call supplying that value. All other entries stay fixed at call 1 or at the materialized reference. Relative gaps use the full oracle norms. For every pair, both unchanged replays had identical gradient hashes. Recovery compares the substituted gradient digest with the one from the entire donor dX. These are sensitivity measurements on a frozen graph, not errors against the oracle.

## Public Trainer updates

| Tokens | Path | Rounds | Peak allocated / reserved MiB | Median wall ms | Pooled input tok/s | Median paired change % [range] | Wins | Pooled change % | Worker change % |
|---|---|---|---|---|---|---|---|---|---|
| 256 | base | 3 | 2889.60 / 3004.00 | 921.22 | 265.84 | +0.00 [+0.00, +0.00] | – | +0.00 | +0.00 |
| 256 | prior | 3 | 2881.63 / 3004.00 | 830.74 | 285.43 | +7.72 [+3.52, +10.72] | 3 | +7.37 | +9.10 |
| 256 | revised | 3 | 2881.63 / 3004.00 | 845.19 | 270.66 | +3.71 [-1.93, +5.46] | 2 | +1.81 | -0.78 |
| 1024 | base | 3 | 3803.10 / 4104.00 | 1216.61 | 741.46 | +0.00 [+0.00, +0.00] | – | +0.00 | +0.00 |
| 1024 | prior | 3 | 3803.10 / 4104.00 | 1223.52 | 805.47 | -1.84 [-4.35, +29.10] | 1 | +8.63 | +19.17 |
| 1024 | revised | 3 | 3803.10 / 4104.00 | 1214.13 | 826.81 | +2.61 [-0.83, +29.38] | 2 | +11.51 | +18.79 |
| 4096 | base | 6 | 7545.97 / 7896.00 | 6994.86 | 584.77 | +0.00 [+0.00, +0.00] | – | +0.00 | +0.00 |
| 4096 | prior | 6 | 7546.00 / 7896.00 | 6995.98 | 583.60 | -0.09 [-1.23, +0.74] | 3 | -0.20 | -0.25 |
| 4096 | revised | 6 | 7546.00 / 7896.00 | 6999.17 | 583.80 | +0.20 [-2.08, +0.51] | 4 | -0.17 | -0.40 |

All changes compare equal tokens per second against the unmodified base in the same block. The worker column pools the synchronized worker intervals.

Full blocks replaced by the external memory screen and retained under raw/ — `excluded-1-sft-*-256-1`, `excluded-1-sft-*-1024-1`, `excluded-2-sft-*-1024-1`, `excluded-1-sft-*-4096-1`, `excluded-2-sft-*-4096-1`, `excluded-3-sft-*-4096-1`, `excluded-4-sft-*-4096-1`

## Sensitivity to complete block replacement in the new dense timings

| Tokens | Path | Accepted blocks | Replaced blocks | Median % first / accepted | Pooled % first / accepted | Pooled % all attempts | Pooled % leaving out accepted round 1, 2, ... |
|---|---|---|---|---|---|---|---|
| 256 | prior | 3 | 1 | +10.59 / +7.72 | +8.75 / +7.37 | +8.47 | +7.13, +8.97, +5.97 |
| 256 | revised | 3 | 1 | +5.46 / +3.71 | +12.71 / +1.81 | +8.36 | +4.61, +1.08, +0.29 |
| 1024 | prior | 3 | 2 | -4.35 / -1.84 | -21.81 / +8.63 | -8.62 | -3.11, +13.41, +14.81 |
| 1024 | revised | 3 | 2 | -0.83 / +2.61 | -32.10 / +11.51 | -8.43 | +0.86, +15.46, +17.29 |
| 4096 | prior | 6 | 4 | -0.22 / -0.09 | -0.26 / -0.20 | +1.12 | -0.31, -0.07, -0.29, -0.15, -0.39, +0.01 |
| 4096 | revised | 6 | 4 | +0.07 / +0.20 | -0.29 / -0.17 | +1.22 | -0.24, -0.24, -0.30, -0.25, -0.19, +0.22 |

All entries compare each patch against the unmodified base in its own three-path block. First keeps the first complete attempt per round regardless of device pressure. All attempts includes every replacement as well as each first attempt. The last column starts from the accepted blocks and omits one complete block at a time in chronological order.

## All dense trials including flagged blocks

| Tokens | Path | Attempts | Unique 12-step scalar traces | Adapters reloaded | Distinct saved / updated digests | Max reload logp error |
|---|---|---|---|---|---|---|
| 256 | base | 4 | 1 | 0 | – | – |
| 256 | prior | 4 | 1 | 0 | – | – |
| 256 | revised | 4 | 1 | 0 | – | – |
| 1024 | base | 5 | 1 | 3 | 1 / 1 | 0 |
| 1024 | prior | 5 | 1 | 3 | 1 / 1 | 0 |
| 1024 | revised | 5 | 1 | 3 | 1 / 1 | 0 |
| 4096 | base | 10 | 1 | 0 | – | – |
| 4096 | prior | 10 | 1 | 0 | – | – |
| 4096 | revised | 10 | 1 | 0 | – | – |

All attempts use seed 588. A scalar trace is the ordered sequence of all 12 (loss, gradient norm) pairs before rounding for display. Each 1024-token first round includes save, reload and one more update. Repeated timing attempts do not count as extra validation seeds.

## Independent runs without gradient capture

| Seed | Matching losses / 12 | Matching gradient norms / 12 | Max loss gap | Max gradient norm gap | Same final adapter as captured revision | Same as oracle |
|---|---|---|---|---|---|---|
| 588 | 12 | 12 | 0 | 0 | yes | yes |
| 589 | 12 | 12 | 0 | 0 | yes | yes |
| 590 | 12 | 12 | 0 | 0 | yes | yes |

The normal benchmark still observes timing and the scorer call count. It does not intercept the value of a score, copy gradients or use a reference during training. The scalar gaps compare the normal revised run to the corresponding captured revised run. The digest covers saved adapter tensors before reload.

## Adapter reload and held-out loss

| Path | 588 | 589 | 590 | Mean | Max reload logp error |
|---|---|---|---|---|---|
| base | 0.8822566 | 0.8891765 | 0.8849067 | 0.8854466 | 0 |
| prior | 0.8884512 | 0.8828194 | 0.8838905 | 0.8850537 | 0 |
| revised | 0.8848132 | 0.8866459 | 0.8868501 | 0.8861031 | 0 |

Base and prior seeds 589–590 come from the original archive. All three revised seeds have new reloads. Each held-out loss precedes the first update with a fresh optimizer.

## Original addition GRPO diagnostic

| Path | Seed | Mean native diff | Steps with gradients | Final four rewards | Mean last four |
|---|---|---|---|---|---|
| base | 588 | 0.013370 | 2/12 | 1, 1, 1, 1 | 1.0000 |
| base | 589 | 0.014466 | 2/12 | 1, 1, 1, 1 | 1.0000 |
| base | 590 | 0.011301 | 2/12 | 1, 1, 1, 1 | 1.0000 |
| base | 591 | 0.012275 | 2/12 | 1, 1, 1, 1 | 1.0000 |
| **base** | **all** | **0.012853** | **8/48** | 1, 1, 1, 1 | **1.0000** |
| prior | 588 | 0.016245 | 2/12 | 1, 1, 1, 1 | 1.0000 |
| prior | 589 | 0.013252 | 2/12 | 1, 1, 1, 1 | 1.0000 |
| prior | 590 | 0.017268 | 2/12 | 1, 1, 1, 1 | 1.0000 |
| prior | 591 | 0.011016 | 2/12 | 1, 1, 1, 1 | 1.0000 |
| **prior** | **all** | **0.014445** | **8/48** | 1, 1, 1, 1 | **1.0000** |
| revised | 588 | 0.015229 | 2/12 | 1, 1, 1, 1 | 1.0000 |
| revised | 589 | 0.013252 | 2/12 | 1, 1, 1, 1 | 1.0000 |
| revised | 590 | 0.015848 | 2/12 | 1, 1, 1, 1 | 1.0000 |
| revised | 591 | 0.012474 | 2/12 | 1, 1, 1, 1 | 1.0000 |
| **revised** | **all** | **0.014201** | **8/48** | 1, 1, 1, 1 | **1.0000** |

The diff uses the native TensorBoard series on steps 3–12. All 12 updates enter the gradient counts.
The first two paths use the original runs.

## Original addition mean reward by update

| Path | 1 | 2 | 3 | 4 | 5 | 6 | 7 | 8 | 9 | 10 | 11 | 12 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| base | 0.9375 | 0.875 | 0.9375 | 0.875 | 1 | 1 | 0.75 | 1 | 1 | 1 | 1 | 1 |
| prior | 0.9375 | 0.875 | 0.9375 | 0.875 | 1 | 1 | 0.75 | 1 | 1 | 1 | 1 | 1 |
| revised | 0.9375 | 0.875 | 0.9375 | 0.875 | 1 | 1 | 0.6875 | 1 | 1 | 1 | 1 | 1 |

## Mixed arithmetic GRPO diagnostic

| Path | Seed | Mean native diff | Steps with gradients | Final four rewards | Mean last four |
|---|---|---|---|---|---|
| base | 588 | 0.013632 | 4/12 | 0.5, 1, 1, 1 | 0.8750 |
| base | 589 | 0.022784 | 7/12 | 1, 1, 0.5, 0.75 | 0.8125 |
| base | 590 | 0.024044 | 5/12 | 1, 1, 0.75, 0.25 | 0.7500 |
| base | 591 | 0.025690 | 3/12 | 1, 1, 0, 1 | 0.7500 |
| **base** | **all** | **0.021538** | **19/48** | 0.875, 1, 0.5625, 0.75 | **0.7969** |
| revised | 588 | 0.016632 | 5/12 | 0.5, 1, 1, 0.75 | 0.8125 |
| revised | 589 | 0.023029 | 7/12 | 1, 1, 0.5, 0.75 | 0.8125 |
| revised | 590 | 0.016706 | 5/12 | 1, 1, 0.75, 0.5 | 0.8125 |
| revised | 591 | 0.024609 | 3/12 | 1, 1, 0, 1 | 0.7500 |
| **revised** | **all** | **0.020244** | **20/48** | 0.875, 1, 0.5625, 0.75 | **0.7969** |
| 701 | 588 | 0.017148 | 5/12 | 0.5, 1, 1, 0.75 | 0.8125 |
| 701 | 589 | 0.027210 | 7/12 | 1, 1, 0.5, 0.75 | 0.8125 |
| 701 | 590 | 0.021618 | 4/12 | 1, 1, 1, 0.5 | 0.8750 |
| 701 | 591 | 0.022809 | 3/12 | 1, 1, 0, 1 | 0.7500 |
| **701** | **all** | **0.022196** | **19/48** | 0.875, 1, 0.625, 0.75 | **0.8125** |
| 707 | 588 | 0.014408 | 5/12 | 0.5, 1, 1, 0.75 | 0.8125 |
| 707 | 589 | 0.020561 | 7/12 | 1, 1, 0.75, 0.75 | 0.8750 |
| 707 | 590 | 0.021787 | 5/12 | 1, 1, 0.75, 0.5 | 0.8125 |
| 707 | 591 | 0.017961 | 3/12 | 1, 1, 0, 1 | 0.7500 |
| **707** | **all** | **0.018679** | **20/48** | 0.875, 1, 0.625, 0.75 | **0.8125** |

The diff uses the native TensorBoard series on steps 3–12. All 12 updates enter the gradient counts.

## Mixed arithmetic mean reward by update

| Path | 1 | 2 | 3 | 4 | 5 | 6 | 7 | 8 | 9 | 10 | 11 | 12 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| base | 0.625 | 0.9375 | 0 | 0.4375 | 0.5 | 1 | 0.8125 | 1 | 0.875 | 1 | 0.5625 | 0.75 |
| revised | 0.625 | 0.9375 | 0 | 0.4375 | 0.5 | 1 | 0.8125 | 1 | 0.875 | 1 | 0.5625 | 0.75 |
| 701 | 0.625 | 0.9375 | 0 | 0.4375 | 0.5 | 1 | 0.75 | 1 | 0.875 | 1 | 0.625 | 0.75 |
| 707 | 0.625 | 0.9375 | 0 | 0.4375 | 0.5 | 1 | 0.75 | 1 | 0.875 | 1 | 0.625 | 0.75 |

## GRPO token batch agreement by seed

| Task | Path vs base | Matched first batches | Max first native metric gap | Matched batches on updates 3–12 | First differing step per seed |
|---|---|---|---|---|---|
| addition | prior | 4/4 | 4.95464e-07 | 33/40 | 6, 7, 11, 4 |
| addition | revised | 4/4 | 3.85568e-07 | 31/40 | 6, 7, 9, 4 |
| addition | 701 | 4/4 | 2.82191e-07 | 29/40 | 8, 7, 2, 4 |
| addition | 707 | 4/4 | 1.19209e-07 | 33/40 | 8, none, 3, 7 |
| mixed | revised | 4/4 | 1.37836e-07 | 29/40 | 3, 9, 12, 3 |
| mixed | 701 | 4/4 | 1.04308e-07 | 26/40 | 2, 7, 4, 3 |
| mixed | 707 | 4/4 | 1.19209e-07 | 25/40 | 2, 7, 4, 3 |

Post-hoc diagnostic. Each digest covers four ordered prompt and response token sequences. The first update is a warmup. Its gap compares the native metrics only when both paths received the same tokens. The last column follows seeds 588–591. Even equal tokens do not establish equal scores, optimizer state or weights. The main means above still use all 40 measured updates.

## CUDA projection checks

| Suite | Dtype | Passed | Max logp abs | Max loss abs | Max dX rel | Max dW rel |
|---|---|---|---|---|---|---|
| Standard | float32 | 9/9 | 0 | 0 | 4.06584e-08 | 4.04033e-08 |
| Standard | bfloat16 | 9/9 | 0 | 0 | 0 | 0 |
| Stress | float32 | 42/42 | 0 | 0 | 0 | 0 |
| Stress | bfloat16 | 42/42 | 0 | 0 | 0 | 0 |

## 4096 × 1024 projection and backward

| Dtype | Vocab | Path | Allocated MiB | Reserved MiB | Extra MiB | Median ms |
|---|---|---|---|---|---|---|
| float32 | 32768 | FP32 log-softmax | 1696.31 | 1722.00 | 1536.02 | 144.301 |
| float32 | 32768 | revised dense | 1440.39 | 1482.00 | 1280.10 | 205.550 |
| float32 | 65536 | FP32 log-softmax | 3360.31 | 3642.00 | 3072.02 | 311.347 |
| float32 | 65536 | revised dense | 2592.39 | 2618.00 | 2304.10 | 343.175 |
| bfloat16 | 32768 | FP32 log-softmax | 1624.31 | 2090.00 | 1536.02 | 32.519 |
| bfloat16 | 32768 | revised dense | 856.39 | 938.00 | 768.10 | 41.713 |
| bfloat16 | 65536 | FP32 log-softmax | 3224.31 | 3882.00 | 3072.02 | 65.883 |
| bfloat16 | 65536 | revised dense | 1432.39 | 1450.00 | 1280.10 | 80.571 |

## Frozen Qwen3 replay

| Layout | Positions | Max logp abs | Loss abs | dX abs | dX rel | Lost target derivatives |
|---|---|---|---|---|---|---|
| sft | 1023 | 0 | 0 | 0 | 0 | 0/64 |
| packed | 1018 | 0 | 0 | 0 | 0 | n/a |

## When early rounding cancels the target gradient

| Reference probability | Sites | Observed range | Zeros in base | Zeros in prior | Zeros in revised | Zeros in reference |
|---|---|---|---|---|---|---|
| < 0.998046875 | 34 | 0.05874388 to 0.99647884 | 0 | 0 | 0 | 0 |
| ≥ 0.998046875 | 30 | 0.99839694 to 0.99999177 | 30 | 0 | 0 | 0 |

With upstream g = −1/64, rounding −p·g to BF16 first gives +1/64 from the midpoint p = 1 − 2⁻⁹ up to 1. Adding g then gives zero. This post-hoc grouping uses the reference logp for each position. The threshold addresses cancellation. Nonzero values still depend on the reduction and exponential kernels. Other upstream values can have a different midpoint.

## Target-entry intervention on 64 supervised sites

| Path | Changed denominators | Max difference | Changed dZ entries | Changed targets | Changed targets with reference denominator | dZ L2 before / after | dX L2 before / after |
|---|---|---|---|---|---|---|---|
| prior | 50 | 7.15256e-07 | 62 | 14 | 0 | 3.89155e-08 / 8.32001e-15 | 3.32254e-08 / 0 |
| revised | 0 | 0 | 0 | 0 | 0 | 0 / 0 | 0 / 0 |

Before and after refer to replacing only the target entries in the logit gradient and projecting back through the same frozen head. This off-line diagnostic never runs inside Trainer.

## Long tails of small logits

| Path | Dtype | Upstream | Rows | Zero VJPs | Outside gradient limit | Max abs L2 | Max relative L2 |
|---|---|---|---|---|---|---|---|
| base | float32 | binary | 60 | 0 | 51 | 4.88758e-06 | 0.999992 |
| base | float32 | signed | 60 | 15 | 40 | 3.95905e-06 | 0.999973 |
| base | bfloat16 | binary | 60 | 0 | 56 | 0.00170898 | 0.999997 |
| base | bfloat16 | signed | 60 | 15 | 45 | 0.00732422 | 3.5919 |
| prior | float32 | binary | 60 | 0 | 29 | 5.60284e-06 | 94.8369 |
| prior | float32 | signed | 60 | 15 | 19 | 6.23055e-06 | 0.0499996 |
| prior | bfloat16 | binary | 60 | 0 | 4 | 7.62939e-06 | 94.961 |
| prior | bfloat16 | signed | 60 | 15 | 2 | 1.52588e-05 | 0.0486722 |
| revised | float32 | binary | 60 | 0 | 0 | 0 | 0 |
| revised | float32 | signed | 60 | 15 | 0 | 0 | 0 |
| revised | bfloat16 | binary | 60 | 0 | 0 | 0 | 0 |
| revised | bfloat16 | signed | 60 | 15 | 0 | 0 | 0 |

## How closely do individual target derivatives match the analytic value?

| Path | Dtype | Active rows | Zero targets | Zero reference targets | Closer than reference | Farther | Max target abs error | Max reference abs error |
|---|---|---|---|---|---|---|---|---|
| base | float32 | 105 | 10 | 1 | 18 | 83 | 3.04808e-06 | 7.00714e-06 |
| base | bfloat16 | 105 | 77 | 1 | 0 | 104 | 0.00730615 | 0.000137398 |
| prior | float32 | 105 | 0 | 1 | 36 | 20 | 7.76588e-07 | 7.00714e-06 |
| prior | bfloat16 | 105 | 0 | 1 | 9 | 9 | 0.000137398 | 0.000137398 |
| revised | float32 | 105 | 1 | 1 | 0 | 0 | 7.00714e-06 | 7.00714e-06 |
| revised | bfloat16 | 105 | 1 | 1 | 0 | 0 | 0.000137398 | 0.000137398 |

Only nonzero upstream entries contribute. The analytic target derivative is g times m/(1+m), where m = (vocabulary − 1) × exp(−margin). At width 8193, margin 25 and g = 0.25, the expected target is about 2.84425e-8. Both the reference and revised scorer returned zero there. These absolute errors are a separate diagnostic. The issue's acceptance test compares the full gradient to the materialized FP32 normalization.

## Forward scratch above live Qwen3 logits

| Rows | Base MiB | Prior MiB | Revised MiB |
|---|---|---|---|
| 1 | 0.0649 | 0.0649 | 0.5825 |
| 8 | 0.5024 | 0.5024 | 0.5825 |
| 32 | 2.0024 | 2.0024 | 1.7417 |
| 256 | 16.0054 | 16.0054 | 15.6558 |

## Optional Linux CPU controls

| Suite | Rows | Max absolute gradient L2 | Max nonzero-reference relative L2 |
|---|---|---|---|
| shards | 16 | 4.66921e-08 | 4.11005e-08 |
| tails-cpu | 240 | 3.63795e-12 | 8.75725e-10 |
