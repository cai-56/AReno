# Same-update measurements for AReno #588

Original trials pin #701 to 5b1d129 and #707 to 503e0af. See the [separate 35b20f3 cross-check](crosscheck.md) for the update to #707.

## Four examples per optimizer update

Each row uses 6 processes, each with 2 warmups and 10 measured public Trainer calls. Every call updates once on the same ordered batch of four 1024-token rows, 256 active targets. Pack × calls means rows per pack × scorer calls within that single optimizer update. Peaks are maxima over the 60 measured updates, in MiB. The worker includes all backward calls, accumulation and the optimizer. Wall time is the outer Trainer call. Token rates pool all measured wall time.

| Pack × calls | Path | Allocated | Reserved | Wall ms | Worker ms | All tokens/s | Active targets/s | Flagged / 6 |
| ---- | ---- | ---- | ---- | ---- | ---- | ---- | ---- | ---- |
| 1 × 4 | original | 3822.35 | 4114.00 | 7446.81 | 6886.09 | 550.03 | 34.38 | 1 |
| 1 × 4 | #737 | 3822.35 | 4114.00 | 7156.11 | 6610.61 | 572.38 | 35.77 | 0 |
| 1 × 4 | #701 off | 3523.85 | 3810.00 | 5809.31 | 5296.95 | 705.08 | 44.07 | 0 |
| 1 × 4 | #701 on | 2626.60 | 2682.00 | 12822.07 | 12274.78 | 319.45 | 19.97 | 2 |
| 1 × 4 | #707 off | 3822.35 | 4114.00 | 8577.17 | 7950.65 | 477.55 | 29.85 | 0 |
| 1 × 4 | #707 on | 2924.38 | 2990.00 | 10517.72 | 9881.91 | 389.44 | 24.34 | 1 |
| 2 × 2 | original | 5070.68 | 5356.00 | 7726.19 | 7189.70 | 530.14 | 33.13 | 1 |
| 2 × 2 | #737 | 5070.69 | 5356.00 | 7724.61 | 7163.98 | 530.25 | 33.14 | 0 |
| 2 × 2 | #701 off | 4772.43 | 5072.00 | 6734.29 | 6236.76 | 608.23 | 38.01 | 1 |
| 2 × 2 | #701 on | 2806.08 | 2904.00 | 8394.05 | 7848.11 | 487.96 | 30.50 | 2 |
| 2 × 2 | #707 off | 5070.68 | 5356.00 | 8639.96 | 8099.11 | 474.08 | 29.63 | 0 |
| 2 × 2 | #707 on | 3102.83 | 3212.00 | 10258.91 | 9767.59 | 399.26 | 24.95 | 4 |
| 4 × 1 | original | 7545.97 | 7852.00 | 6293.83 | 5798.94 | 650.80 | 40.67 | 0 |
| 4 × 1 | #737 | 7546.00 | 7852.00 | 6269.98 | 5740.75 | 653.27 | 40.83 | 0 |
| 4 × 1 | #701 off | 7249.22 | 7498.00 | 6477.01 | 5980.26 | 632.39 | 39.52 | 1 |
| 4 × 1 | #701 on | 3208.57 | 3312.00 | 4339.00 | 3855.27 | 944.00 | 59.00 | 1 |
| 4 × 1 | #707 off | 7545.97 | 7852.00 | 5989.98 | 5477.63 | 683.81 | 42.74 | 0 |
| 4 × 1 | #707 on | 3505.32 | 3620.00 | 5048.47 | 4538.62 | 811.33 | 50.71 | 1 |

## Switch effects within each commit

Positive savings mean the second path allocated less. Positive rate changes mean the second path ran faster. Medians use six paired throughput changes. Pooled uses total time. Leave-one-out drops each round in turn. The sensitivity column uses pairs with both trials below the load threshold. All trials remain in the main results.

| Pack × calls | First → second | MiB saved | Wins / 6 | Median % | Pooled % | Leave-one-out % | Screened median % (pairs) |
| ---- | ---- | ---- | ---- | ---- | ---- | ---- | ---- |
| 1 × 4 | #701 off → #701 on | 897.25 | 4 | +19.69 | -54.69 | -67.23 to 19.00 | +19.69 (4) |
| 1 × 4 | #707 off → #707 on | 897.96 | 3 | -4.15 | -18.45 | -38.46 to 10.24 | +1.49 (5) |
| 1 × 4 | original → #737 | -0.004 | 4 | +3.20 | +4.06 | -19.23 to 29.79 | +6.21 (5) |
| 1 × 4 | original → #701 off | 298.50 | 2 | -1.34 | +28.19 | 2.33 to 40.92 | -2.30 (5) |
| 1 × 4 | original → #707 off | 0.00 | 4 | +3.35 | -13.18 | -30.43 to 14.67 | +1.78 (5) |
| 2 × 2 | #701 off → #701 on | 1966.35 | 2 | -10.70 | -19.77 | -24.32 to -10.20 | -46.19 (3) |
| 2 × 2 | #707 off → #707 on | 1967.85 | 3 | +5.73 | -15.78 | -31.49 to 21.35 | -13.82 (2) |
| 2 × 2 | original → #737 | -0.01 | 3 | -3.33 | +0.02 | -20.49 to 19.88 | +4.89 (5) |
| 2 × 2 | original → #701 off | 298.25 | 5 | +35.93 | +14.73 | 1.04 to 41.12 | +5.29 (5) |
| 2 × 2 | original → #707 off | 0.00 | 3 | +1.32 | -10.58 | -20.03 to 4.06 | +16.55 (5) |
| 4 × 1 | #701 off → #701 on | 4040.65 | 3 | +25.94 | +49.27 | 26.29 to 80.04 | +68.00 (4) |
| 4 × 1 | #707 off → #707 on | 4040.65 | 3 | -0.46 | +18.65 | -5.03 to 39.11 | +7.37 (5) |
| 4 × 1 | original → #737 | -0.03 | 3 | -5.30 | +0.38 | -20.26 to 20.24 | -5.30 (6) |
| 4 × 1 | original → #701 off | 296.75 | 3 | -7.65 | -2.83 | -23.11 to 8.07 | -20.63 (5) |
| 4 × 1 | original → #707 off | 0.00 | 2 | -1.65 | +5.07 | -16.30 to 35.64 | -1.65 (6) |

## Reversing the run order

Each even round repeats the immediately preceding round in reverse order. Within each two-round block, take the geometric mean of the two on/off throughput ratios and subtract one. Positive values favor enabling CCE. The last columns cover the measured windows across all twelve processes in that row. Large sampling gaps can hide device activity. No additional trial is dropped.

| Pack × calls | Peer | Rounds 1–2 | 3–4 | 5–6 | Longest trace gap (s) | Slowest measured step (s) |
| ---- | ---- | ---- | ---- | ---- | ---- | ---- |
| 1 × 4 | #701 | +111.50% | -82.88% | +19.33% | 195.12 | 133.23 |
| 1 × 4 | #707 | -59.74% | +61.62% | -38.79% | 45.81 | 40.17 |
| 2 × 2 | #701 | -32.19% | -23.52% | -2.95% | 12.29 | 16.55 |
| 2 × 2 | #707 | +106.93% | -38.04% | -51.82% | 66.70 | 58.14 |
| 4 × 1 | #701 | +36.64% | +23.06% | +71.64% | 10.36 | 13.28 |
| 4 × 1 | #707 | -17.64% | +28.42% | +35.30% | 13.98 | 12.92 |

## How much could the measured speed vary?

The original and #707 off run the same dense scorer with separate head storage. These are different checkouts. This descriptive check compares them on the same layout and batch sequence. Matching scalars count exact SFT loss and gradient norm pairs, including warmups. Rate changes use #707 off relative to the original, per round. The last two columns show the range of trial medians from device samples during the timed calls on just these two routes. Neither a causal correction nor a reason to exclude a run follows from these readings.

| Pack × calls | Equal scalar pairs | Equal alloc peaks | Min to max rate change % | Power W | SM clock MHz |
| ---- | ---- | ---- | ---- | ---- | ---- |
| 1 × 4 | 72/72 | 6/6 | -79.72 to 221.37 | 23.84 to 62.70 | 502.00 to 1785.00 |
| 2 × 2 | 72/72 | 6/6 | -57.45 to 104.48 | 23.31 to 59.07 | 300.00 to 1560.00 |
| 4 × 1 | 72/72 | 6/6 | -68.97 to 231.71 | 16.93 to 64.27 | 270.00 to 1755.00 |

## Grouping as an alternative

Each row compares an accumulated choice with a full pack. These comparisons change grouping. Comparisons across commits can also include weight sharing, so they describe choices available to a user and cannot isolate a kernel.

| First | Second | MiB saved | Wins / 6 | Median % | Pooled % | Leave-one-out % |
| ---- | ---- | ---- | ---- | ---- | ---- | ---- |
| 1 × 4 #737 | 4 × 1 #737 | -3723.64 | 3 | +1.04 | +14.13 | -7.03 to 34.92 |
| 1 × 4 #737 | 4 × 1 #701 on | 613.78 | 3 | +1.66 | +64.93 | 34.60 to 89.93 |
| 1 × 4 #737 | 4 × 1 #707 on | 317.03 | 3 | +9.96 | +41.75 | 10.02 to 65.63 |
| 1 × 4 #701 off | 4 × 1 #701 on | 315.28 | 4 | +21.90 | +33.89 | 20.25 to 42.19 |
| 1 × 4 #707 off | 4 × 1 #707 on | 317.03 | 5 | +5.04 | +69.90 | 29.82 to 99.01 |
| 2 × 2 #737 | 4 × 1 #737 | -2475.30 | 5 | +23.34 | +23.20 | 9.55 to 49.04 |
| 2 × 2 #737 | 4 × 1 #701 on | 1862.12 | 5 | +78.39 | +78.03 | 52.29 to 104.51 |
| 2 × 2 #737 | 4 × 1 #707 on | 1565.37 | 4 | +42.01 | +53.01 | 24.48 to 78.35 |
| 2 × 2 #701 off | 4 × 1 #701 on | 1563.86 | 4 | +75.88 | +55.20 | 28.93 to 97.07 |
| 2 × 2 #707 off | 4 × 1 #707 on | 1565.36 | 5 | +73.36 | +71.14 | 43.40 to 103.56 |

## Repeated scalar traces

All six fresh processes for a given path and layout have the same seed and input order. Count distinct ordered sequences of (SFT loss, pre-clip gradient norm) from steps 1–12, including the warmups. First split is the earliest step with different recorded pairs. Spreads are largest within-step ranges across repeats. This diagnoses repeatability of the reported training scalars. It does not test equality of every parameter or generalization. The last column counts complete traces matching the same route and layout under the 6 GiB worker cap. A dash means the capped run did not finish.

| Pack × calls | Path | Distinct / 6 | First split | Max loss spread | Max norm spread | First pair matches audit / 6 | Matches capped trace / 6 |
| ---- | ---- | ---- | ---- | ---- | ---- | ---- | ---- |
| 1 × 4 | original | 1 | – | 0 | 0 | 6 | 6 |
| 1 × 4 | #737 | 1 | – | 0 | 0 | 6 | 6 |
| 1 × 4 | #701 off | 1 | – | 0 | 0 | 6 | 6 |
| 1 × 4 | #701 on | 1 | – | 0 | 0 | 6 | 6 |
| 1 × 4 | #707 off | 1 | – | 0 | 0 | 6 | 6 |
| 1 × 4 | #707 on | 6 | 1 | 0.0090277 | 1.4375 | 4 | 0 |
| 2 × 2 | original | 1 | – | 0 | 0 | 6 | 6 |
| 2 × 2 | #737 | 1 | – | 0 | 0 | 6 | 6 |
| 2 × 2 | #701 off | 1 | – | 0 | 0 | 6 | 6 |
| 2 × 2 | #701 on | 1 | – | 0 | 0 | 6 | 6 |
| 2 × 2 | #707 off | 1 | – | 0 | 0 | 6 | 6 |
| 2 × 2 | #707 on | 1 | – | 0 | 0 | 6 | 6 |
| 4 × 1 | original | 1 | – | 0 | 0 | 6 | – |
| 4 × 1 | #737 | 1 | – | 0 | 0 | 6 | – |
| 4 × 1 | #701 off | 1 | – | 0 | 0 | 6 | – |
| 4 × 1 | #701 on | 1 | – | 0 | 0 | 6 | 6 |
| 4 × 1 | #707 off | 1 | – | 0 | 0 | 6 | – |
| 4 × 1 | #707 on | 1 | – | 0 | 0 | 6 | 6 |

## Every paired CCE result

Each percentage links to the enabled trial. Each off time links to its own control. Times sum ten updates in seconds. A star marks a pair that did not pass the device load screen.

| Pack × calls | Peer | Round | Off s | On s | Rate change | Allocated saved MiB | Reserved saved MiB |
| ---- | ---- | ---- | ---- | ---- | ---- | ---- | ---- |
| 1 × 4 | #701 | 1 | [107.4820](raw/benchmark-m1-701off-1.jsonl) | 33.6435 | [+219.47%](raw/benchmark-m1-701-1.jsonl) | 897.25 | 1128.00 |
| 1 × 4 | #701 | 2 | [84.2363](raw/benchmark-m1-701off-2.jsonl) | 60.1630 | [+40.01%](raw/benchmark-m1-701-2.jsonl) ★ | 897.25 | 1128.00 |
| 1 × 4 | #701 | 3 | [42.9319](raw/benchmark-m1-701off-3.jsonl) | 512.4854 | [-91.62%](raw/benchmark-m1-701-3.jsonl) ★ | 897.25 | 1128.00 |
| 1 × 4 | #701 | 4 | [33.8351](raw/benchmark-m1-701off-4.jsonl) | 96.7566 | [-65.03%](raw/benchmark-m1-701-4.jsonl) | 897.25 | 1128.00 |
| 1 × 4 | #701 | 5 | [47.9695](raw/benchmark-m1-701off-5.jsonl) | 37.2285 | [+28.85%](raw/benchmark-m1-701-5.jsonl) | 897.25 | 1128.00 |
| 1 × 4 | #701 | 6 | [32.1034](raw/benchmark-m1-701off-6.jsonl) | 29.0473 | [+10.52%](raw/benchmark-m1-701-6.jsonl) | 897.25 | 1128.00 |
| 1 × 4 | #707 | 1 | [101.1242](raw/benchmark-m1-707off-1.jsonl) | 112.0987 | [-9.79%](raw/benchmark-m1-707-1.jsonl) | 897.96 | 1124.00 |
| 1 × 4 | #707 | 2 | [35.2610](raw/benchmark-m1-707off-2.jsonl) | 196.2214 | [-82.03%](raw/benchmark-m1-707-2.jsonl) ★ | 897.96 | 1124.00 |
| 1 × 4 | #707 | 3 | [166.8677](raw/benchmark-m1-707off-3.jsonl) | 66.0070 | [+152.80%](raw/benchmark-m1-707-3.jsonl) | 897.96 | 1124.00 |
| 1 × 4 | #707 | 4 | [151.8250](raw/benchmark-m1-707off-4.jsonl) | 146.9457 | [+3.32%](raw/benchmark-m1-707-4.jsonl) | 897.96 | 1124.00 |
| 1 × 4 | #707 | 5 | [29.6582](raw/benchmark-m1-707off-5.jsonl) | 80.3357 | [-63.08%](raw/benchmark-m1-707-5.jsonl) | 897.96 | 1124.00 |
| 1 × 4 | #707 | 6 | [29.8943](raw/benchmark-m1-707off-6.jsonl) | 29.4545 | [+1.49%](raw/benchmark-m1-707-6.jsonl) | 897.96 | 1124.00 |
| 2 × 2 | #701 | 1 | [46.9606](raw/benchmark-m2-701off-1.jsonl) | 54.9604 | [-14.56%](raw/benchmark-m2-701-1.jsonl) ★ | 1966.35 | 2168.00 |
| 2 × 2 | #701 | 2 | [37.3800](raw/benchmark-m2-701off-2.jsonl) | 69.4620 | [-46.19%](raw/benchmark-m2-701-2.jsonl) | 1966.35 | 2168.00 |
| 2 × 2 | #701 | 3 | [67.4978](raw/benchmark-m2-701off-3.jsonl) | 58.9573 | [+14.49%](raw/benchmark-m2-701-3.jsonl) ★ | 1966.35 | 2168.00 |
| 2 × 2 | #701 | 4 | [63.6444](raw/benchmark-m2-701off-4.jsonl) | 124.5573 | [-48.90%](raw/benchmark-m2-701-4.jsonl) | 1966.35 | 2168.00 |
| 2 × 2 | #701 | 5 | [109.0014](raw/benchmark-m2-701off-5.jsonl) | 117.0168 | [-6.85%](raw/benchmark-m2-701-5.jsonl) | 1966.35 | 2168.00 |
| 2 × 2 | #701 | 6 | [79.5732](raw/benchmark-m2-701off-6.jsonl) | 78.6893 | [+1.12%](raw/benchmark-m2-701-6.jsonl) ★ | 1966.35 | 2168.00 |
| 2 × 2 | #707 | 1 | [95.4245](raw/benchmark-m2-707off-1.jsonl) | 56.2331 | [+69.69%](raw/benchmark-m2-707-1.jsonl) ★ | 1967.85 | 2144.00 |
| 2 × 2 | #707 | 2 | [132.7561](raw/benchmark-m2-707off-2.jsonl) | 52.6106 | [+152.34%](raw/benchmark-m2-707-2.jsonl) ★ | 1967.85 | 2144.00 |
| 2 × 2 | #707 | 3 | [105.9608](raw/benchmark-m2-707off-3.jsonl) | 125.3734 | [-15.48%](raw/benchmark-m2-707-3.jsonl) ★ | 1967.85 | 2144.00 |
| 2 × 2 | #707 | 4 | [32.7724](raw/benchmark-m2-707off-4.jsonl) | 72.1561 | [-54.58%](raw/benchmark-m2-707-4.jsonl) | 1967.85 | 2144.00 |
| 2 × 2 | #707 | 5 | [110.9257](raw/benchmark-m2-707off-5.jsonl) | 87.3812 | [+26.94%](raw/benchmark-m2-707-5.jsonl) | 1967.85 | 2144.00 |
| 2 × 2 | #707 | 6 | [40.5581](raw/benchmark-m2-707off-6.jsonl) | 221.7802 | [-81.71%](raw/benchmark-m2-707-6.jsonl) ★ | 1967.85 | 2144.00 |
| 4 × 1 | #701 | 1 | [62.3944](raw/benchmark-m4-701off-1.jsonl) | 79.1388 | [-21.16%](raw/benchmark-m4-701-1.jsonl) ★ | 4040.65 | 4186.00 |
| 4 × 1 | #701 | 2 | [95.9834](raw/benchmark-m4-701off-2.jsonl) | 40.5293 | [+136.82%](raw/benchmark-m4-701-2.jsonl) | 4040.65 | 4186.00 |
| 4 × 1 | #701 | 3 | [69.3362](raw/benchmark-m4-701off-3.jsonl) | 45.4054 | [+52.70%](raw/benchmark-m4-701-3.jsonl) ★ | 4040.65 | 4186.00 |
| 4 × 1 | #701 | 4 | [31.0774](raw/benchmark-m4-701off-4.jsonl) | 31.3350 | [-0.82%](raw/benchmark-m4-701-4.jsonl) | 4040.65 | 4186.00 |
| 4 × 1 | #701 | 5 | [99.6185](raw/benchmark-m4-701off-5.jsonl) | 31.4983 | [+216.27%](raw/benchmark-m4-701-5.jsonl) | 4040.65 | 4186.00 |
| 4 × 1 | #701 | 6 | [30.2105](raw/benchmark-m4-701off-6.jsonl) | 32.4333 | [-6.85%](raw/benchmark-m4-701-6.jsonl) | 4040.65 | 4186.00 |
| 4 × 1 | #707 | 1 | [70.3538](raw/benchmark-m4-707off-1.jsonl) | 95.1228 | [-26.04%](raw/benchmark-m4-707-1.jsonl) ★ | 4040.65 | 4232.00 |
| 4 × 1 | #707 | 2 | [31.1658](raw/benchmark-m4-707off-2.jsonl) | 33.9797 | [-8.28%](raw/benchmark-m4-707-2.jsonl) | 4040.65 | 4232.00 |
| 4 × 1 | #707 | 3 | [105.0092](raw/benchmark-m4-707off-3.jsonl) | 35.0310 | [+199.76%](raw/benchmark-m4-707-3.jsonl) | 4040.65 | 4232.00 |
| 4 × 1 | #707 | 4 | [30.9677](raw/benchmark-m4-707off-4.jsonl) | 56.2906 | [-44.99%](raw/benchmark-m4-707-4.jsonl) | 4040.65 | 4232.00 |
| 4 × 1 | #707 | 5 | [90.0457](raw/benchmark-m4-707off-5.jsonl) | 52.8131 | [+70.50%](raw/benchmark-m4-707-5.jsonl) | 4040.65 | 4232.00 |
| 4 × 1 | #707 | 6 | [31.8567](raw/benchmark-m4-707off-6.jsonl) | 29.6711 | [+7.37%](raw/benchmark-m4-707-6.jsonl) | 4040.65 | 4232.00 |

## A separate 6 GiB worker budget

The native PyTorch allocator is capped in a fresh worker on a 12 GB card. These are not speed runs. A successful trial completed twelve updates. On failure the last row gives the peak through the failed allocation attempt. A worker must catch a CUDA allocator OOM for the trial to count as a failure.

| Pack × calls | Path | Updates | First OOM | Peak allocated MiB | Peak reserved MiB |
| ---- | ---- | ---- | ---- | ---- | ---- |
| 1 × 4 | [original](raw/budget-m1-base-588.jsonl) | 12 | – | 3822.35 | 4148.00 |
| 1 × 4 | [#737](raw/budget-m1-revised-588.jsonl) | 12 | – | 3822.35 | 4148.00 |
| 1 × 4 | [#701 off](raw/budget-m1-701off-588.jsonl) | 12 | – | 3523.85 | 3810.00 |
| 1 × 4 | [#701 on](raw/budget-m1-701-588.jsonl) | 12 | – | 2626.60 | 2682.00 |
| 1 × 4 | [#707 off](raw/budget-m1-707off-588.jsonl) | 12 | – | 3822.35 | 4148.00 |
| 1 × 4 | [#707 on](raw/budget-m1-707-588.jsonl) | 12 | – | 2924.38 | 2990.00 |
| 2 × 2 | [original](raw/budget-m2-base-588.jsonl) | 12 | – | 5070.68 | 5416.00 |
| 2 × 2 | [#737](raw/budget-m2-revised-588.jsonl) | 12 | – | 5070.69 | 5416.00 |
| 2 × 2 | [#701 off](raw/budget-m2-701off-588.jsonl) | 12 | – | 4772.43 | 5072.00 |
| 2 × 2 | [#701 on](raw/budget-m2-701-588.jsonl) | 12 | – | 2806.08 | 2904.00 |
| 2 × 2 | [#707 off](raw/budget-m2-707off-588.jsonl) | 12 | – | 5070.68 | 5416.00 |
| 2 × 2 | [#707 on](raw/budget-m2-707-588.jsonl) | 12 | – | 3102.83 | 3212.00 |
| 4 × 1 | [original](raw/budget-m4-base-588.jsonl) | 0 | 1 | 5284.49 | 5486.00 |
| 4 × 1 | [#737](raw/budget-m4-revised-588.jsonl) | 0 | 1 | 5276.65 | 5486.00 |
| 4 × 1 | [#701 off](raw/budget-m4-701off-588.jsonl) | 0 | 1 | 4987.87 | 5118.00 |
| 4 × 1 | [#701 on](raw/budget-m4-701-588.jsonl) | 12 | – | 3208.57 | 3312.00 |
| 4 × 1 | [#707 off](raw/budget-m4-707off-588.jsonl) | 0 | 1 | 5284.49 | 5486.00 |
| 4 × 1 | [#707 on](raw/budget-m4-707-588.jsonl) | 12 | – | 3505.32 | 3620.00 |

## Adapter interchange

Three completed pressure runs also save adapters. Each reader is a separate, uncapped Trainer. Greedy comparisons use the same-checkout reader as the anchor for each writer. Logp here is the rollout token log probability. It does not replace a native GRPO metric. Each reader made one update using a fresh optimizer. The last two columns check whether it changed the loaded tensors and whether the updated digest matched the same-checkout control.

| Writer | Reader | Load matched | Same greedy tokens | Max greedy Δlogp | Probe loss | Grad norm | Changed | Same after step |
| ---- | ---- | ---- | ---- | ---- | ---- | ---- | ---- | ---- |
| #737 | [#737](raw/port-revised-revised.jsonl) | True | True | 0 | 0.8766005 | 0.3380794 | True | True |
| #737 | [#701 on](raw/port-revised-701.jsonl) | True | True | 1.371e-06 | 0.8766006 | 0.3374622 | True | False |
| #737 | [#707 on](raw/port-revised-707.jsonl) | True | True | 1.371e-06 | 0.8766005 | 0.3385017 | True | False |
| #701 on | [#737](raw/port-701-revised.jsonl) | True | True | 1.073e-06 | 0.8751539 | 0.5536145 | True | False |
| #701 on | [#701 on](raw/port-701-701.jsonl) | True | True | 0 | 0.8751539 | 0.5538686 | True | True |
| #701 on | [#707 on](raw/port-701-707.jsonl) | True | True | 0 | 0.8751539 | 0.5510384 | True | False |
| #707 on | [#737](raw/port-707-revised.jsonl) | True | True | 1.144e-06 | 0.8779806 | 0.3773647 | True | False |
| #707 on | [#701 on](raw/port-707-701.jsonl) | True | True | 0 | 0.8779807 | 0.3788451 | True | False |
| #707 on | [#707 on](raw/port-707-707.jsonl) | True | True | 0 | 0.8779806 | 0.3771612 | True | True |

## First update from identical weights

Each row summarizes three fresh initializations of the same batch, seeds 588–590. The reference is a separate materialized projection with FP32 log-softmax in the same layout. Loss uses the two native Trainer scalars. Values are maxima over seeds. The count covers 392 pre-clip parameter gradients per seed, including zero reference tensors. Single 4096 has one 64-token response. Uneven has four sequences and 121 nonuniformly spaced supervised targets. The other rows have 4 × 64 targets. The FP64 reduction is a sensitivity control only. It changes log-softmax precision on the same BF16 logits.

| Pack × calls | Path | Max Δloss | Max Δlogp | Max global L2 | Worst tensor | Absolute / reference L2 for worst | Over 2% | Worst seed |
| ---- | ---- | ---- | ---- | ---- | ---- | ---- | ---- | ---- |
| single 4096 | [original](raw/audit-long-base-588.jsonl) | 5.96e-08 | 1.91e-06 | 1.688% | 3.821% | 0.002124 / 0.0556 | 81/1176 | 588 |
| single 4096 | [#737](raw/audit-long-revised-588.jsonl) | 0 | 0 | 0.000% | 0.000% | – | 0/1176 | – |
| single 4096 | [#701 on](raw/audit-long-701-589.jsonl) | 5.96e-08 | 9.69e-07 | 1.222% | 2.323% | 0.0003692 / 0.0159 | 12/1176 | 589 |
| single 4096 | [#707 on](raw/audit-long-707-590.jsonl) | 1.19e-07 | 2.38e-06 | 1.181% | 2.746% | 0.0005987 / 0.0218 | 13/1176 | 590 |
| single 4096 | [FP64 reduction](raw/audit-long-double-589.jsonl) | 1.19e-07 | 1.19e-06 | 1.169% | 2.659% | 0.0004227 / 0.0159 | 13/1176 | 589 |
| 1 × 4 | [original](raw/audit-m1-base-590.jsonl) | 2.98e-08 | 1.91e-06 | 1.325% | 3.059% | 0.001238 / 0.04046 | 37/1176 | 590 |
| 1 × 4 | [#737](raw/audit-m1-revised-588.jsonl) | 0 | 0 | 0.000% | 0.000% | – | 0/1176 | – |
| 1 × 4 | [#701 on](raw/audit-m1-701-590.jsonl) | 1.49e-08 | 1.31e-06 | 1.379% | 2.667% | 0.001079 / 0.04046 | 41/1176 | 590 |
| 1 × 4 | [#707 on](raw/audit-m1-707-589.jsonl) | 2.09e-07 | 2.42e-06 | 1.234% | 2.102% | 0.0005716 / 0.02719 | 3/1176 | 589 |
| 1 × 4 | [FP64 reduction](raw/audit-m1-double-589.jsonl) | 1.19e-07 | 1.42e-06 | 1.051% | 2.318% | 0.0007126 / 0.03075 | 4/1176 | 589 |
| 2 × 2 | [original](raw/audit-m2-base-590.jsonl) | 5.96e-08 | 1.91e-06 | 1.325% | 3.067% | 0.001241 / 0.04046 | 39/1176 | 590 |
| 2 × 2 | [#737](raw/audit-m2-revised-588.jsonl) | 0 | 0 | 0.000% | 0.000% | – | 0/1176 | – |
| 2 × 2 | [#701 on](raw/audit-m2-701-590.jsonl) | 2.98e-08 | 1.31e-06 | 1.244% | 2.801% | 0.001133 / 0.04046 | 25/1176 | 590 |
| 2 × 2 | [#707 on](raw/audit-m2-707-590.jsonl) | 2.68e-07 | 2.62e-06 | 1.240% | 2.170% | 0.001054 / 0.04858 | 5/1176 | 590 |
| 2 × 2 | [FP64 reduction](raw/audit-m2-double-588.jsonl) | 1.19e-07 | 1.42e-06 | 1.053% | 2.317% | 0.0005689 / 0.02456 | 4/1176 | 588 |
| 4 × 1 | [original](raw/audit-m4-base-590.jsonl) | 0 | 1.91e-06 | 1.339% | 3.072% | 0.001243 / 0.04046 | 40/1176 | 590 |
| 4 × 1 | [#737](raw/audit-m4-revised-588.jsonl) | 0 | 0 | 0.000% | 0.000% | – | 0/1176 | – |
| 4 × 1 | [#701 on](raw/audit-m4-701-589.jsonl) | 0 | 1.31e-06 | 1.277% | 2.487% | 0.0007648 / 0.03075 | 14/1176 | 589 |
| 4 × 1 | [#707 on](raw/audit-m4-707-589.jsonl) | 1.19e-07 | 2.5e-06 | 1.253% | 2.196% | 0.0006751 / 0.03075 | 4/1176 | 589 |
| 4 × 1 | [FP64 reduction](raw/audit-m4-double-588.jsonl) | 1.19e-07 | 1.42e-06 | 1.068% | 2.320% | 0.0005697 / 0.02456 | 4/1176 | 588 |
| uneven | [original](raw/audit-uneven-base-589.jsonl) | 0 | 1.91e-06 | 2.540% | 10.726% | 0.00395 / 0.03683 | 506/1176 | 589 |
| uneven | [#737](raw/audit-uneven-revised-588.jsonl) | 0 | 0 | 0.000% | 0.000% | – | 0/1176 | – |
| uneven | [#701 on](raw/audit-uneven-701-590.jsonl) | 0 | 1.91e-06 | 1.251% | 3.749% | 0.001937 / 0.05166 | 34/1176 | 590 |
| uneven | [#707 on](raw/audit-uneven-707-589.jsonl) | 5.96e-08 | 2.5e-06 | 1.263% | 3.617% | 0.000467 / 0.01291 | 76/1176 | 589 |
| uneven | [FP64 reduction](raw/audit-uneven-double-590.jsonl) | 1.19e-07 | 1.43e-06 | 1.172% | 3.526% | 0.001821 / 0.05166 | 55/1176 | 590 |

The next table identifies the largest within-tensor relative error over all layouts and initializations for each path. A zero error has no worst parameter.

| Path | Pack × calls | Seed | Parameter | Absolute error | Reference norm | Relative error |
| ---- | ---- | ---- | ---- | ---- | ---- | ---- |
| original | uneven | 589 | `layers.27.self_attn.q_proj.lora_B.weight` | 0.0039499321 | 0.036825202 | 10.7262% |
| #737 | – | – | – | 0 | – | 0 |
| #701 on | uneven | 590 | `layers.3.self_attn.q_proj.lora_B.weight` | 0.0019368095 | 0.051657784 | 3.7493% |
| #707 on | uneven | 589 | `layers.0.self_attn.q_proj.lora_B.weight` | 0.0004670023 | 0.012911589 | 3.6169% |
| FP64 reduction | uneven | 590 | `layers.3.self_attn.q_proj.lora_B.weight` | 0.0018213866 | 0.051657784 | 3.5259% |

## Sensitivity to packing and normalization

The first comparison changes only how the same four rows are grouped in the dense FP32 reference. The other columns hold the layout fixed and replace only log-softmax with FP64. The projection is still BF16, the SFT loss takes FP32 scores, and the model backward is unchanged. Entries are maximum global relative L2 gradient differences over three initializations.

| Pack × calls | PyTorch vs 1 × 4 | FP64 vs FP32 | Original vs FP64 | #737 vs FP64 | #701 vs FP64 | #707 vs FP64 |
| ---- | ---- | ---- | ---- | ---- | ---- | ---- |
| single 4096 | – | 1.169% | 1.440% | 1.173% | 1.129% | 1.099% |
| 1 × 4 | 0.000% | 1.051% | 1.238% | 1.051% | 1.272% | 1.155% |
| 2 × 2 | 0.221% | 1.053% | 1.237% | 1.054% | 1.088% | 1.169% |
| 4 × 1 | 0.260% | 1.068% | 1.254% | 1.068% | 1.205% | 1.179% |
| uneven | – | 1.172% | 2.477% | 1.172% | 1.312% | 1.269% |

## A lower bound from BF16 storage

A single pass produced a pre-clip gradient exactly representable in BF16. The sums of multiple microbatches can have additional bits. For each accumulated gradient, compare rounding it to nearest BF16 with using the actual one-pass gradient. Both relative distances divide by the norm of the accumulated gradient. The last column is a lower bound on squared discrepancy, not an estimate of its cause.

| Seed | Source vs 4 × 1 | Max Δlogp | Non-BF16 / nonzero | Minimum L2 | Observed L2 | Min² / obs² |
| ---- | ---- | ---- | ---- | ---- | ---- | ---- |
| [588](raw/rounding-588.jsonl) | 1 × 4 | 0 | 81.59% | 0.1642% | 0.2592% | 40.14% |
| [588](raw/rounding-588.jsonl) | 2 × 2 | 0 | 55.68% | 0.1805% | 0.2039% | 78.37% |
| [589](raw/rounding-589.jsonl) | 1 × 4 | 0 | 81.65% | 0.1689% | 0.2598% | 42.25% |
| [589](raw/rounding-589.jsonl) | 2 × 2 | 0 | 55.83% | 0.1791% | 0.2024% | 78.31% |
| [590](raw/rounding-590.jsonl) | 1 × 4 | 0 | 81.77% | 0.1649% | 0.2559% | 41.52% |
| [590](raw/rounding-590.jsonl) | 2 × 2 | 0 | 55.90% | 0.1783% | 0.2025% | 77.57% |

## The switches at initialization

Same seed 588. The off paths are measured separately and compared with the original gradient digest. No off run is substituted for another implementation.

| Pack × calls | Off path | Same logps as original | Same gradients | Global vs oracle | Worst vs oracle |
| ---- | ---- | ---- | ---- | ---- | ---- |
| single 4096 | [#701 off](raw/audit-long-701off-588.jsonl) | True | True | 1.638% | 3.821% |
| single 4096 | [#707 off](raw/audit-long-707off-588.jsonl) | True | True | 1.638% | 3.821% |
| 1 × 4 | [#701 off](raw/audit-m1-701off-588.jsonl) | True | True | 1.325% | 2.846% |
| 1 × 4 | [#707 off](raw/audit-m1-707off-588.jsonl) | True | True | 1.325% | 2.846% |
| 2 × 2 | [#701 off](raw/audit-m2-701off-588.jsonl) | True | True | 1.325% | 2.916% |
| 2 × 2 | [#707 off](raw/audit-m2-707off-588.jsonl) | True | True | 1.325% | 2.916% |
| 4 × 1 | [#701 off](raw/audit-m4-701off-588.jsonl) | True | True | 1.339% | 2.959% |
| 4 × 1 | [#707 off](raw/audit-m4-707off-588.jsonl) | True | True | 1.339% | 2.959% |
| uneven | [#701 off](raw/audit-uneven-701off-588.jsonl) | True | True | 2.540% | 10.077% |
| uneven | [#707 off](raw/audit-uneven-707off-588.jsonl) | True | True | 2.540% | 10.077% |

## Two logits on CPU

Fixed BF16 logits [0, −5.53125], target index 0. Change just the incoming gradient. The relative error is over both logit-gradient entries. These CPU rows do not test CCE.

| Path | dL / dlogp | Absolute Δlogp | Target reference | Target observed | Relative L2 |
| ---- | ---- | ---- | ---- | ---- | ---- |
| [original](raw/two-base.jsonl) | −1/128 | 0 | -3.0756e-05 | -3.051758e-05 | 0.548% |
| [original](raw/two-base.jsonl) | −1/121 | 0 | -3.266335e-05 | 0 | 70.711% |
| [#737](raw/two-revised.jsonl) | −1/128 | 0 | -3.0756e-05 | -3.0756e-05 | 0.000% |
| [#737](raw/two-revised.jsonl) | −1/121 | 0 | -3.266335e-05 | -3.266335e-05 | 0.000% |

## Changing the gradient scale on the same 121 tokens

Post-hoc GPU diagnostic using the original scorer. Each column applies −1/k to the same active rows. Counts are zero target gradients where the materialized counterpart was nonzero. Only k = 121 is the native update. The other values are controlled rescalings.

| Seed | k = 64 | k = 120 | k = 121 | k = 122 | k = 127 | k = 128 | k = 129 | k = 256 |
| ---- | ---- | ---- | ---- | ---- | ---- | ---- | ---- | ---- |
| Midpoint / abs(g) | 99.80469% | 99.97558% | 99.33167% | 99.40796% | 99.60632% | 99.80469% | 99.79706% | 99.80469% |
| [588](raw/cause-588.jsonl) | 58/121 | 46/121 | 63/121 | 63/121 | 63/121 | 58/121 | 58/121 | 58/121 |
| [589](raw/cause-589.jsonl) | 58/121 | 46/121 | 63/121 | 63/121 | 63/121 | 58/121 | 58/121 | 58/121 |
| [590](raw/cause-590.jsonl) | 58/121 | 46/121 | 63/121 | 63/121 | 63/121 | 58/121 | 58/121 | 58/121 |

At the native scale, break down squared target error before propagating through the model. A lost entry has zero output and a nonzero reference. Surviving errors include every other mismatch. These percentages apply only at the logits.

| Seed | Lost | Other errors | Exact | Lost ΔL2 | Other ΔL2 | Lost share of squared target error |
| ---- | ---- | ---- | ---- | ---- | ---- | ---- |
| 588 | 63 | 46 | 12 | 5.8618e-05 | 0.000208123 | 7.350% |
| 589 | 63 | 46 | 12 | 5.8618e-05 | 0.000208123 | 7.350% |
| 590 | 63 | 46 | 12 | 5.8618e-05 | 0.000208123 | 7.350% |

On the retained model graph at k = 121, replace entries of the original logit gradient with the FP32 reference or compute just the target residual in FP32 using the original logp. The two middle norms cover all 121 active rows. The final columns compare all 392 LoRA gradients to the same reference. The optimizer always used an independent native backward.

| Seed | Changed entries | Target ΔL2 | Other ΔL2 | LoRA ΔL2 | Global L2 | Worst tensor | Over 2% |
| ---- | ---- | ---- | ---- | ---- | ---- | ---- | ---- |
| 588 | None | 0.0002162 | 4.729e-11 | 0.04423 | 2.540% | 10.077% | 168 |
| 588 | Erased targets only | 0.0002081 | 4.729e-11 | 0.04131 | 2.372% | 8.730% | 164 |
| 588 | All targets | 0 | 4.729e-11 | 0 | 0.000% | 0.000% | 0 |
| 588 | All non-targets | 0.0002162 | 0 | 0.04423 | 2.540% | 10.071% | 168 |
| 588 | FP32 residual only | 4.791e-08 | 4.729e-11 | 0.02202 | 1.265% | 3.768% | 22 |
| 589 | None | 0.0002162 | 4.729e-11 | 0.04139 | 2.475% | 10.726% | 168 |
| 589 | Erased targets only | 0.0002081 | 4.729e-11 | 0.03837 | 2.294% | 8.887% | 160 |
| 589 | All targets | 0 | 4.729e-11 | 0 | 0.000% | 0.000% | 0 |
| 589 | All non-targets | 0.0002162 | 0 | 0.04141 | 2.475% | 10.750% | 168 |
| 589 | FP32 residual only | 4.791e-08 | 4.729e-11 | 0.02036 | 1.217% | 3.881% | 22 |
| 590 | None | 0.0002162 | 4.729e-11 | 0.04344 | 2.470% | 9.911% | 170 |
| 590 | Erased targets only | 0.0002081 | 4.729e-11 | 0.04029 | 2.291% | 8.619% | 160 |
| 590 | All targets | 0 | 4.729e-11 | 0 | 0.000% | 0.000% | 0 |
| 590 | All non-targets | 0.0002162 | 0 | 0.04344 | 2.470% | 9.911% | 170 |
| 590 | FP32 residual only | 4.791e-08 | 4.729e-11 | 0.02163 | 1.230% | 3.606% | 21 |

## When the reference also rounds

Each path receives 126 projections per dtype. Each projection has one row, one nonzero product and upstream −1/64. All vocabulary columns contribute to the denominator. The issue thresholds apply to the materialized FP32 normalization. The independent closed form can distinguish agreement with that reference from accuracy.

| Path | Dtype | Logp misses | Gradient misses | Worst dX | Worst dW | Largest absolute dW error | Closer dW to closed form among misses |
| ---- | ---- | ---- | ---- | ---- | ---- | ---- | ---- |
| [original](raw/margin-base.jsonl) | FP32 | 0 | 88/126 | 100.0000% | 99.9992% | 1.29e-07 | 24/88 |
| [original](raw/margin-base.jsonl) | BF16 | 0 | 105/126 | 100.0000% | 99.9997% | 3.05e-05 | 0/105 |
| [#737](raw/margin-revised.jsonl) | FP32 | 0 | 0/126 | 0.0000% | 0.0000% | 0 | – |
| [#737](raw/margin-revised.jsonl) | BF16 | 0 | 0/126 | 0.0000% | 0.0000% | 0 | – |
| [#701 on](raw/margin-701.jsonl) | FP32 | 0 | 38/126 | 5.8824% | 5.8823% | 1.1e-07 | 29/38 |
| [#701 on](raw/margin-701.jsonl) | BF16 | 0 | 1/126 | 6.1321% | 5.8823% | 1.19e-07 | 1/1 |
| [#707 on](raw/margin-707.jsonl) | FP32 | 0 | 94/126 | 100.0000% | 99.9992% | 1.12e-07 | 30/94 |
| [#707 on](raw/margin-707.jsonl) | BF16 | 0 | 30/126 | 100.0000% | 99.9992% | 1.19e-07 | 3/30 |

A miss means dX or dW exceeded the relative L2 limit. The last column compares both dW tensors with the mathematical derivative, counting an improvement only when the relative error drops by more than 1e-10. Maxima need not occur on the same input.

## Two examples with opposite interpretations

These two examples were selected after the sweep. Both reproduced with the original PR audit on a different hidden channel. Target entries are scalar dW values. Errors use the full dW tensor.

| Dtype | V / target / gap | Path | Target | vs PyTorch | Absolute vs PyTorch | vs closed form |
| ---- | ---- | ---- | ---- | ---- | ---- | ---- |
| FP32 | 32768 / 32767 / 20 | Exact formula | -1.0552072e-06 | – | – | 0 |
| FP32 | 32768 / 32767 / 20 | PyTorch | -1.0551885e-06 | 0 | 0 | 0.00177% |
| FP32 | 32768 / 32767 / 20 | [original](raw/spot-base.jsonl) | -1.04215e-06 | 1.23564% | 1.304e-08 | 1.23739% |
| FP32 | 32768 / 32767 / 20 | [#737](raw/spot-revised.jsonl) | -1.0551885e-06 | 0.00000% | 0 | 0.00177% |
| FP32 | 32768 / 32767 / 20 | [#701 on](raw/spot-701.jsonl) | -1.0542572e-06 | 0.08826% | 9.313e-10 | 0.09003% |
| FP32 | 32768 / 32767 / 20 | [#707 on](raw/spot-707.jsonl) | -1.04215e-06 | 1.23564% | 1.304e-08 | 1.23739% |
| BF16 | 151936 / 8192 / 25 | Exact formula | -3.2969692e-08 | – | – | 0 |
| BF16 | 151936 / 8192 / 25 | PyTorch | -3.1664968e-08 | 0 | 0 | 3.95733% |
| BF16 | 151936 / 8192 / 25 | [original](raw/spot-base.jsonl) | 0 | 99.99964% | 3.166e-08 | 99.99967% |
| BF16 | 151936 / 8192 / 25 | [#737](raw/spot-revised.jsonl) | -3.1664968e-08 | 0.00000% | 0 | 3.95733% |
| BF16 | 151936 / 8192 / 25 | [#701 on](raw/spot-701.jsonl) | -3.3527613e-08 | 5.88233% | 1.863e-09 | 1.69222% |
| BF16 | 151936 / 8192 / 25 | [#707 on](raw/spot-707.jsonl) | -3.0733645e-08 | 2.94117% | 9.313e-10 | 6.78211% |

The exact derivative is invariant to the location of the target. At V = 32768 and gap 20, the PyTorch target changes between columns 0 and 32767. At V = 151936 and gap 25, #701 changes between columns 0 and 8192. Agreement depends on the reduction order.
