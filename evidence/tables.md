## Projection and backward, 4096 tokens and 1024 hidden units

| path | dtype | V | logp max | loss abs | dX abs / rel L2 | dW abs / rel L2 | alloc / reserved MiB | extra MiB | median ms |
|---|---|---|---|---|---|---|---|---|---|
| log_softmax | float32 | 32768 | — | — | — | — | 1696.31 / 1722.00 | 1536.02 | 92.576 |
| base | float32 | 32768 | 1.91e-06 | 0 | 1.74e-06 / 4.67e-08 | 4.32e-05 / 2.32e-08 | 1568.38 / 1594.00 | 1408.08 | 108.620 |
| log_softmax | float32 | 65536 | — | — | — | — | 3360.31 / 3642.00 | 3072.02 | 204.169 |
| base | float32 | 65536 | 1.91e-06 | 0 | 1.58e-06 / 4.23e-08 | 3.15e-05 / 1.68e-08 | 2720.38 / 2746.00 | 2432.08 | 226.904 |
| log_softmax | bfloat16 | 32768 | — | — | — | — | 1624.31 / 1962.00 | 1536.02 | 29.530 |
| base | bfloat16 | 32768 | 9.54e-07 | 0 | 0.0162 / 0.000435 | 0.808 / 0.000434 | 984.38 / 1066.00 | 896.08 | 48.120 |
| log_softmax | bfloat16 | 65536 | — | — | — | — | 3224.31 / 3754.00 | 3072.02 | 64.811 |
| base | bfloat16 | 65536 | 9.54e-07 | 0 | 0.00939 / 0.000251 | 0.479 / 0.000256 | 1560.38 / 1578.00 | 1408.08 | 83.458 |
| fixed | float32 | 32768 | 1.91e-06 | 0 | 1.52e-06 / 4.07e-08 | 7.2e-05 / 3.87e-08 | 1440.39 / 1466.00 | 1280.10 | 113.485 |
| fixed | float32 | 65536 | 1.91e-06 | 0 | 1.6e-06 / 4.28e-08 | 7.65e-05 / 4.09e-08 | 2592.39 / 2618.00 | 2304.10 | 227.661 |
| fixed | bfloat16 | 32768 | 9.54e-07 | 0 | 0.000169 / 4.54e-06 | 0.0085 / 4.56e-06 | 856.39 / 938.00 | 768.10 | 45.365 |
| fixed | bfloat16 | 65536 | 9.54e-07 | 0 | 0.000358 / 9.58e-06 | 0.00369 / 1.97e-06 | 1432.39 / 1450.00 | 1280.10 | 85.556 |
| 701 | float32 | 32768 | 2.86e-06 | 0 | 5.06e-05 / 1.36e-06 | 0.00159 / 8.52e-07 | 432.34 / 474.00 | 272.05 | 130.234 |
| 701 | float32 | 65536 | 2.86e-06 | 2.86e-06 | 6.23e-05 / 1.67e-06 | 0.00158 / 8.47e-07 | 688.34 / 730.00 | 400.05 | 257.157 |
| 701 | bfloat16 | 32768 | 9.54e-07 | 0 | 0.135 / 0.00362 | 0.00485 / 2.6e-06 | 296.34 / 354.00 | 208.05 | 29.967 |
| 701 | bfloat16 | 65536 | 9.54e-07 | 0 | 0.13 / 0.00348 | 0.00336 / 1.8e-06 | 424.34 / 478.00 | 272.05 | 54.196 |
| 707 | float32 | 32768 | 2.86e-06 | 1.91e-06 | 5.66e-05 / 1.52e-06 | 0.00197 / 1.06e-06 | 304.33 / 332.00 | 144.03 | 348.829 |
| 707 | float32 | 65536 | 3.81e-06 | 2.86e-06 | 6.78e-05 / 1.82e-06 | 0.00198 / 1.06e-06 | 560.33 / 586.00 | 272.03 | 699.107 |
| 707 | bfloat16 | 32768 | 9.54e-07 | 0 | 0.0964 / 0.00259 | 0.301 / 0.000161 | 304.33 / 364.00 | 216.03 | 57.846 |
| 707 | bfloat16 | 65536 | 9.54e-07 | 0 | 0.0954 / 0.00255 | 0.281 / 0.00015 | 560.33 / 682.00 | 408.03 | 102.171 |

### Untimed dispatcher trace

Largest observed CUDA output, including views. Each materialized control must expose a full-size output.

| path | dtype | V | largest shape | MiB | operations returning ≥ N × V elements |
|---|---|---|---|---|---|
| base | float32 | 32768 | [4096, 32768] | 512.0 | aten.empty_like.default, aten.mm.default, aten.scatter_add_.default, aten.t.default |
| base | float32 | 65536 | [4096, 65536] | 1024.0 | aten.empty_like.default, aten.mm.default, aten.scatter_add_.default, aten.t.default |
| base | bfloat16 | 32768 | [4096, 32768] | 256.0 | aten.empty_like.default, aten.mm.default, aten.scatter_add_.default, aten.t.default |
| base | bfloat16 | 65536 | [4096, 65536] | 512.0 | aten.empty_like.default, aten.mm.default, aten.scatter_add_.default, aten.t.default |
| fixed | float32 | 32768 | [4096, 32768] | 512.0 | aten.empty_like.default, aten.mm.default, aten.scatter_.src, aten.t.default |
| fixed | float32 | 65536 | [4096, 65536] | 1024.0 | aten.empty_like.default, aten.mm.default, aten.scatter_.src, aten.t.default |
| fixed | bfloat16 | 32768 | [4096, 32768] | 256.0 | aten.empty_like.default, aten.mm.default, aten.scatter_.src, aten.t.default |
| fixed | bfloat16 | 65536 | [4096, 65536] | 512.0 | aten.empty_like.default, aten.mm.default, aten.scatter_.src, aten.t.default |
| 701 | float32 | 32768 | [32768, 1024] | 128.0 | none |
| 701 | float32 | 65536 | [65536, 1024] | 256.0 | none |
| 701 | bfloat16 | 32768 | [32768, 1024] | 64.0 | none |
| 701 | bfloat16 | 65536 | [65536, 1024] | 128.0 | none |
| 707 | float32 | 32768 | [32768, 1024] | 128.0 | none |
| 707 | float32 | 65536 | [65536, 1024] | 256.0 | none |
| 707 | bfloat16 | 32768 | [32768, 1024] | 128.0 | none |
| 707 | bfloat16 | 65536 | [65536, 1024] | 256.0 | none |

### Checks outside tolerance

- base has 3 numerical failures out of 18 including shifted (float32), centered (bfloat16), shifted (bfloat16).
- fixed has 0 numerical failures out of 18.
- 701 has 0 numerical failures out of 18.
  Its tiled memory check has 0 failures out of four.
- 707 has 3 numerical failures out of 18 including centered (float32), shifted (float32), shifted (bfloat16).
  Its tiled memory check has 0 failures out of four.

### High-confidence stress test

The failure count covers six offsets and seven gaps per dtype. The remaining columns use offset 32 and gap 12. The last two columns use the scalar FP64 reference.

| path | dtype | failed / 42 | logp abs | dX abs / rel L2 | dW abs / rel L2 | target grad | dW rel vs analytic | reference dW rel vs analytic |
|---|---|---|---|---|---|---|---|---|
| base | float32 | 28 | 1.43e-06 | 4.77e-05 / 0.648 | 1.49e-06 / 0.172 | 7.6294e-06 | 0.171 | 0.000564 |
| base | bfloat16 | 42 | 1.43e-06 | 0.000196 / 2.68 | 6.14e-06 / 0.707 | 0 | 0.707 | 0.000797 |
| fixed | float32 | 0 | 0 | 0 / 0 | 0 / 0 | 6.1393e-06 | 0.000564 | 0.000564 |
| fixed | bfloat16 | 0 | 0 | 0 / 0 | 0 / 0 | 6.1393e-06 | 0.000797 | 0.000797 |
| 701 | float32 | 0 | 0 | 0 / 0 | 0 / 0 | 6.1393e-06 | 0.000564 | 0.000564 |
| 701 | bfloat16 | 0 | 0 | 0 / 0 | 0 / 0 | 6.1393e-06 | 0.000797 | 0.000797 |
| 707 | float32 | 31 | 1.43e-06 | 4.77e-05 / 0.648 | 1.49e-06 / 0.172 | 7.6294e-06 | 0.171 | 0.000564 |
| 707 | bfloat16 | 16 | 1.43e-06 | 4.77e-05 / 0.649 | 1.49e-06 / 0.172 | 7.6294e-06 | 0.171 | 0.000797 |

### Same FP32 margin, different offsets

Gap 12, upstream 1. The norm columns show how small the reference gradients are.

| path | offset | logp abs | dX ref L2 | dX abs / rel L2 | dW ref L2 | dW abs / rel L2 |
|---|---|---|---|---|---|---|
| base | 0 | 0 | 7.373e-05 | 0 / 0 | 8.6857e-06 | 0 / 0 |
| fixed | 0 | 0 | 7.373e-05 | 0 / 0 | 8.6857e-06 | 0 / 0 |
| 701 | 0 | 0 | 7.373e-05 | 7.276e-12 / 9.8684e-08 | 8.6857e-06 | 0 / 0 |
| 707 | 0 | 0 | 7.373e-05 | 5.0932e-11 / 6.9078e-07 | 8.6857e-06 | 1.1921e-07 / 0.013725 |
| base | 32 | 1.43e-06 | 7.3573e-05 | 4.7684e-05 / 0.64811 | 8.6857e-06 | 1.4901e-06 / 0.17156 |
| fixed | 32 | 0 | 7.3573e-05 | 0 / 0 | 8.6857e-06 | 0 / 0 |
| 701 | 32 | 0 | 7.3573e-05 | 0 / 0 | 8.6857e-06 | 0 / 0 |
| 707 | 32 | 1.43e-06 | 7.3573e-05 | 4.7684e-05 / 0.64811 | 8.6857e-06 | 1.4901e-06 / 0.17156 |

Independent #707 rerun, 10 calls per input. 12 of 12 configurations gave identical error metrics on all calls.

Two local CPU ranks with Gloo, fixed dense scorer only. Across 16 rank results, max logp error was 9.54e-07 and max shard gradient relative L2 was 4.11e-08.

### Initial and final output-head runs

The primary run used fresh archives of the pinned commits. The initial development run is also retained. Each cell below gives the initial and final values in that order. The synthetic timing column uses BF16, 4096 by 1024 inputs and a trainable head of 65536 rows. The replay uses the frozen Qwen3 output head. Times are medians of ten synchronized calls. We did not select the faster run.

| path | standard failures / 18 | stress failures / 84 | synthetic extra MiB | synthetic ms | replay dX rel L2 | replay ms |
|---|---|---|---|---|---|---|
| base | 3 / 3 | 70 / 70 | 1408.08 / 1408.08 | 93.00 / 83.46 | 0.002998 / 0.002998 | 44.47 / 45.31 |
| fixed | 0 / 0 | 0 / 0 | 1280.10 / 1280.10 | 95.36 / 85.56 | 8.911e-07 / 8.911e-07 | 49.07 / 50.49 |
| 701 | 0 / 0 | 0 / 0 | 272.05 / 272.05 | 68.62 / 54.20 | 0.001066 / 0.001066 | 27.35 / 24.17 |
| 707 | 3 / 3 | 47 / 47 | 408.03 / 408.03 | 106.35 / 102.17 | 0.0008666 / 0.0008666 | 30.01 / 27.57 |

## Qwen3 first SFT update and frozen-head replay

| path | gradients | nonzero | logp max | loss abs | all LoRA grad abs / rel L2 | worst tensor rel L2 | tensors >2% | global pass |
|---|---|---|---|---|---|---|---|---|
| base | 392 | 196 | 1.91e-06 | 2.38e-07 | 0.00991 / 0.0126 | 0.02758 | 3 | True |
| fixed | 392 | 196 | 1.61e-06 | 0 | 0.00716 / 0.00908 | 0.02139 | 1 | True |
| 701off | 392 | 196 | 1.91e-06 | 2.38e-07 | 0.00991 / 0.0126 | 0.02758 | 3 | True |
| 701 | 392 | 196 | 1.31e-06 | 0 | 0.00784 / 0.00994 | 0.01866 | 0 | True |
| 707off | 392 | 196 | 1.91e-06 | 2.38e-07 | 0.00991 / 0.0126 | 0.02758 | 3 | True |
| 707 | 392 | 196 | 2.38e-06 | 2.98e-07 | 0.00829 / 0.0105 | 0.02276 | 3 | True |

Global pass applies the 2% limit to the concatenated gradient. The separate tensor count applies it to each nonzero parameter individually.

Oracle SFT loss 0.92017579. Reference LoRA gradient norm 0.78828996.

The SFT replay uses actual hidden states, weights and upstream. The second replay repacks those states with synthetic boundaries and signed gradients.

| path | layout | actions | logp max | active logp max | loss abs | dX abs / rel L2 | extra MiB | median ms | passed |
|---|---|---|---|---|---|---|---|---|---|
| base | sft | 1023 | 1.91e-06 | 1.28e-06 | 1.19e-07 | 0.000112 / 0.003 | 816.09 | 45.31 | True |
| base | packed | 1018 | 1.91e-06 | 1.91e-06 | 1.19e-07 | 0.0492 / 0.00519 | — | — | True |
| fixed | sft | 1023 | 1.61e-06 | 7.15e-07 | 0 | 3.32e-08 / 8.91e-07 | 816.10 | 50.49 | True |
| fixed | packed | 1018 | 1.61e-06 | 1.61e-06 | 1.19e-07 | 3.32e-05 / 3.5e-06 | — | — | True |
| 701 | sft | 1023 | 1.31e-06 | 7.15e-07 | 5.96e-08 | 3.97e-05 / 0.00107 | 69.96 | 24.17 | True |
| 701 | packed | 1018 | 1.31e-06 | 1.31e-06 | 1.19e-07 | 0.0128 / 0.00136 | — | — | True |
| 707 | sft | 1023 | 2.38e-06 | 2.15e-06 | 2.38e-07 | 3.23e-05 / 0.000867 | 11.29 | 27.57 | True |
| 707 | packed | 1018 | 2.38e-06 | 2.38e-06 | 2.38e-07 | 0.0107 / 0.00113 | — | — | True |

### Which supervised positions lost a target derivative?

One frozen Qwen3 head, 64 nonzero upstream entries. The high-confidence group has reference logp > −0.001. A lost derivative is a nonzero BF16 reference target-logit gradient returned as zero by a dense path. Tiled heads expose only dX here. The group error is a ratio of concatenated norms.

| path | group | count | lost target derivatives | dX ref L2 | dX abs L2 | dX rel L2 | max row rel L2 |
|---|---|---|---|---|---|---|---|
| base | all | 64 | 30 | 0.03729 | 0.0001118 | 0.002998 | 1.672 |
| base | high | 27 | 27 | 1.01e-05 | 1.283e-05 | 1.271 | 1.672 |
| base | other | 37 | 3 | 0.03729 | 0.000111 | 0.002978 | 1.596 |
| fixed | all | 64 | 0 | 0.03729 | 3.323e-08 | 8.911e-07 | 0.03505 |
| fixed | high | 27 | 0 | 1.01e-05 | 3.323e-08 | 0.003291 | 0.03505 |
| fixed | other | 37 | 0 | 0.03729 | 0 | 0 | 0 |
| 701 | all | 64 | — | 0.03729 | 3.973e-05 | 0.001066 | 0.04731 |
| 701 | high | 27 | — | 1.01e-05 | 2.636e-08 | 0.002611 | 0.04731 |
| 701 | other | 37 | — | 0.03729 | 3.973e-05 | 0.001066 | 0.002671 |
| 707 | all | 64 | — | 0.03729 | 3.231e-05 | 0.0008666 | 0.1272 |
| 707 | high | 27 | — | 1.01e-05 | 5.038e-08 | 0.00499 | 0.1272 |
| 707 | other | 37 | — | 0.03729 | 3.231e-05 | 0.0008666 | 0.002086 |

## Public Trainer SFT

6 rounds per cell. Each uses two warmup updates and ten measured updates. The peaks are maxima across all measured steps. Throughput divides all input tokens by total measured time. Paired gains use the median and range of within-round throughput ratios.

| ctx | path | tied | alloc / reserved MiB | median ms | input tok/s | target tok/s | paired gain % vs base [min, max] |
|---|---|---|---|---|---|---|---|
| 256 | base | 0 | 2889.60 / 3004.00 | 886.06 | 206.0 | 51.5 | +0.0 [+0.0, +0.0] |
| 256 | fixed | 0 | 2881.63 / 3004.00 | 928.36 | 220.3 | 55.1 | +1.6 [-12.3, +22.4] |
| 256 | 701off | 1 | 2592.64 / 2686.00 | 928.94 | 224.5 | 56.1 | +5.4 [-6.0, +22.5] |
| 256 | 701 | 1 | 2372.26 / 2610.00 | 924.10 | 225.6 | 56.4 | +1.8 [-11.9, +32.8] |
| 256 | 707off | 0 | 2889.60 / 3004.00 | 989.66 | 202.5 | 50.6 | -5.2 [-18.9, +20.9] |
| 256 | 707 | 0 | 2670.76 / 2690.00 | 969.34 | 198.3 | 49.6 | -4.4 [-23.9, +33.4] |
| 1024 | base | 0 | 3803.10 / 4104.00 | 1115.53 | 798.8 | 49.9 | +0.0 [+0.0, +0.0] |
| 1024 | fixed | 0 | 3803.10 / 4104.00 | 1100.70 | 828.2 | 51.8 | +4.2 [-4.1, +12.3] |
| 1024 | 701off | 1 | 3504.60 / 3800.00 | 1135.41 | 718.3 | 44.9 | +1.7 [-46.5, +9.7] |
| 1024 | 701 | 1 | 2607.35 / 2672.00 | 1200.11 | 780.2 | 48.8 | -2.9 [-13.6, +5.6] |
| 1024 | 707off | 0 | 3803.10 / 4104.00 | 1142.67 | 801.0 | 50.1 | -1.1 [-5.6, +5.5] |
| 1024 | 707 | 0 | 2905.13 / 2980.00 | 1172.25 | 766.0 | 47.9 | -1.2 [-28.1, +7.8] |
| 4096 | base | 0 | 7545.97 / 7896.00 | 6721.62 | 477.5 | 7.5 | +0.0 [+0.0, +0.0] |
| 4096 | fixed | 0 | 7546.00 / 7896.00 | 6798.78 | 503.7 | 7.9 | +0.5 [-2.2, +24.6] |
| 4096 | 701off | 1 | 7249.22 / 7588.00 | 6845.36 | 500.9 | 7.8 | -0.9 [-3.5, +25.2] |
| 4096 | 701 | 1 | 4584.48 / 4816.00 | 6522.87 | 516.5 | 8.1 | +3.1 [-4.2, +32.9] |
| 4096 | 707off | 0 | 7545.97 / 7896.00 | 6765.19 | 506.3 | 7.9 | +0.3 [-2.4, +26.7] |
| 4096 | 707 | 0 | 4881.22 / 5108.00 | 6552.04 | 499.3 | 7.8 | +3.6 [-13.7, +27.1] |

### Matched controls

Positive differences in peak allocated memory mean a reduction. Only the off-to-on comparison holds the candidate checkout fixed. Wins count rounds with higher total throughput. Pooled gain compares the two input token rates above, counting all elapsed time across rounds. Longer trials have more influence on the pooled result. The last column repeats the comparison with median step times within each trial to show sensitivity to slow steps. No individual step is discarded.

| ctx | PR | base minus off MiB | off minus on MiB | base minus on MiB | paired gain % vs off [min, max] | wins | pooled gain % | gain % via median step |
|---|---|---|---|---|---|---|---|---|
| 256 | 701 | 296.95 | 220.38 | 517.33 | +1.0 [-19.1, +8.4] | 4/6 | +0.5 | +0.2 [-18.8, +11.6] |
| 256 | 707 | 0.00 | 218.83 | 218.83 | +0.7 [-15.9, +10.8] | 3/6 | -2.1 | +1.2 [-16.9, +10.9] |
| 1024 | 701 | 298.50 | 897.25 | 1195.75 | +0.8 [-13.1, +70.4] | 4/6 | +8.6 | +1.1 [-13.3, +2.3] |
| 1024 | 707 | 0.00 | 897.96 | 897.96 | -0.1 [-23.8, +3.2] | 2/6 | -4.4 | +0.9 [-22.4, +3.4] |
| 4096 | 701 | 296.75 | 2664.74 | 2961.49 | +4.0 [-2.9, +6.5] | 5/6 | +3.1 | +4.8 [+2.6, +8.8] |
| 4096 | 707 | 0.00 | 2664.74 | 2664.74 | +4.0 [-14.6, +4.7] | 5/6 | -1.4 | +3.9 [-15.4, +5.5] |

### Synchronized worker timings

The worker timer includes the optimizer update. The gap is the per-step public wall time minus worker time. It also includes parent-side setup and logging. The control column specifies the paired denominator.

| ctx | path | median ms | input tok/s | median gap ms | control | paired gain % [min, max] |
|---|---|---|---|---|---|---|
| 256 | base | 372.75 | 433.4 | 568.01 | base | +0.0 [+0.0, +0.0] |
| 256 | fixed | 435.11 | 433.2 | 547.60 | base | -9.6 [-24.5, +25.6] |
| 256 | 701off | 434.91 | 437.0 | 524.84 | base | +2.2 [-30.1, +53.6] |
| 256 | 701 | 468.67 | 450.0 | 497.82 | 701off | +10.5 [-52.5, +21.4] |
| 256 | 707off | 488.19 | 365.4 | 522.54 | base | -22.0 [-30.6, +0.4] |
| 256 | 707 | 481.29 | 370.1 | 591.71 | 707off | +17.5 [-19.9, +45.1] |
| 1024 | base | 605.41 | 1379.1 | 501.51 | base | +0.0 [+0.0, +0.0] |
| 1024 | fixed | 602.20 | 1410.2 | 485.60 | base | +4.2 [-14.3, +10.1] |
| 1024 | 701off | 634.85 | 1158.4 | 486.83 | base | +0.1 [-55.9, +4.3] |
| 1024 | 701 | 630.44 | 1382.3 | 560.66 | 701off | +5.9 [-12.7, +122.1] |
| 1024 | 707off | 616.85 | 1373.5 | 506.33 | base | -1.4 [-17.1, +8.0] |
| 1024 | 707 | 647.77 | 1252.7 | 489.35 | 707off | -4.0 [-35.7, +2.8] |
| 4096 | base | 6244.33 | 543.4 | 523.64 | base | +0.0 [+0.0, +0.0] |
| 4096 | fixed | 6262.20 | 543.7 | 539.05 | base | +0.1 [-2.1, +2.0] |
| 4096 | 701off | 6321.67 | 539.5 | 524.67 | base | -0.6 [-3.9, +1.8] |
| 4096 | 701 | 6046.19 | 568.7 | 508.09 | 701off | +5.4 [+3.8, +6.7] |
| 4096 | 707off | 6300.96 | 545.7 | 516.33 | base | +0.5 [-2.9, +2.2] |
| 4096 | 707 | 6103.17 | 541.1 | 517.88 | 707off | +3.8 [-15.5, +5.5] |

### Paired training losses

All 12 training examples, including warmups. First-step losses precede any update. Subsequent differences also include changes to the adapters. Repeat spread is the largest within-step range for the same seed, path and length. Held-out losses are reported separately.

| ctx | path | max step 1 abs vs base | max any step abs vs base | step 12 mean | max repeat spread |
|---|---|---|---|---|---|
| 256 | base | 0 | 0 | 0.870113 | 0 |
| 256 | fixed | 5.96e-08 | 0.006053 | 0.864964 | 0 |
| 256 | 701off | 0 | 0 | 0.870113 | 0 |
| 256 | 701 | 5.96e-08 | 0.009798 | 0.867468 | 0 |
| 256 | 707off | 0 | 0 | 0.870113 | 0 |
| 256 | 707 | 2.38e-07 | 0.008824 | 0.867923 | 0.01445 |
| 1024 | base | 0 | 0 | 0.873018 | 0 |
| 1024 | fixed | 1.19e-07 | 0.009366 | 0.863851 | 0 |
| 1024 | 701off | 0 | 0 | 0.873018 | 0 |
| 1024 | 701 | 1.79e-07 | 0.008516 | 0.873722 | 0 |
| 1024 | 707off | 0 | 0 | 0.873018 | 0 |
| 1024 | 707 | 1.19e-07 | 0.01718 | 0.865486 | 0.003358 |
| 4096 | base | 0 | 0 | 0.868644 | 0 |
| 4096 | fixed | 1.19e-07 | 0.01272 | 0.864759 | 0 |
| 4096 | 701off | 0 | 0 | 0.868644 | 0 |
| 4096 | 701 | 1.19e-07 | 0.014 | 0.866629 | 0 |
| 4096 | 707off | 0 | 0 | 0.868644 | 0 |
| 4096 | 707 | 5.96e-08 | 0.006793 | 0.863091 | 0 |

## Adapter round trip and held-out SFT loss

Each restarted trainer scores the same eight 256-token examples, 64 targets per row, before its first update. Initial, saved, loaded and updated adapter digests are recorded in each restart row.

| path | seed 588 | seed 589 | seed 590 | mean | median paired change % [min, max] | max reload logp abs |
|---|---|---|---|---|---|---|
| base | 0.882257 | 0.889176 | 0.884907 | 0.885447 | +0.000 [+0.000, +0.000] | 0 |
| fixed | 0.888451 | 0.882819 | 0.883891 | 0.885054 | -0.115 [-0.715, +0.702] | 0 |
| 701 | 0.883625 | 0.887763 | 0.883974 | 0.885121 | -0.105 [-0.159, +0.155] | 0 |
| 707 | 0.884938 | 0.887042 | 0.884574 | 0.885518 | -0.038 [-0.240, +0.304] | 0 |

## Native GRPO diagnostics

The logp columns use the actual TensorBoard tag `train/logp_abs_diff_mean` from updates 3–12. The reward curve uses `rollout/rewards_mean` from all 12 updates, averaged over seeds. The final window covers updates 9–12.

| path | native mean | native max | steps with nonzero grad / total | last four | change vs base |
|---|---|---|---|---|---|
| base | 0.012853 | 0.035151 | 8 / 48 | 1.0000 | +0.0000 |
| fixed | 0.014445 | 0.029503 | 8 / 48 | 1.0000 | +0.0000 |
| 701 | 0.013573 | 0.035084 | 8 / 48 | 1.0000 | +0.0000 |
| 707 | 0.014349 | 0.047836 | 8 / 48 | 1.0000 | +0.0000 |

### Reward curves by update

| update | base | fixed | 701 | 707 |
|---|---:|---:|---:|---:|
| 1 | 0.9375 | 0.9375 | 0.9375 | 0.9375 |
| 2 | 0.8750 | 0.8750 | 0.8750 | 0.8750 |
| 3 | 0.9375 | 0.9375 | 0.9375 | 0.9375 |
| 4 | 0.8750 | 0.8750 | 0.8750 | 0.8750 |
| 5 | 1.0000 | 1.0000 | 1.0000 | 1.0000 |
| 6 | 1.0000 | 1.0000 | 1.0000 | 1.0000 |
| 7 | 0.7500 | 0.7500 | 0.7500 | 0.7500 |
| 8 | 1.0000 | 1.0000 | 1.0000 | 1.0000 |
| 9 | 1.0000 | 1.0000 | 1.0000 | 1.0000 |
| 10 | 1.0000 | 1.0000 | 1.0000 | 1.0000 |
| 11 | 1.0000 | 1.0000 | 1.0000 | 1.0000 |
| 12 | 1.0000 | 1.0000 | 1.0000 | 1.0000 |

### Per-seed checks

| path | seed | native mean | steps with nonzero grad / 12 | last four reward |
|---|---|---|---|---|
| base | 588 | 0.01337 | 2 | 1.0000 |
| base | 589 | 0.014466 | 2 | 1.0000 |
| base | 590 | 0.011301 | 2 | 1.0000 |
| base | 591 | 0.012275 | 2 | 1.0000 |
| fixed | 588 | 0.016245 | 2 | 1.0000 |
| fixed | 589 | 0.013252 | 2 | 1.0000 |
| fixed | 590 | 0.017268 | 2 | 1.0000 |
| fixed | 591 | 0.011016 | 2 | 1.0000 |
| 701 | 588 | 0.013266 | 2 | 1.0000 |
| 701 | 589 | 0.012844 | 2 | 1.0000 |
| 701 | 590 | 0.01673 | 2 | 1.0000 |
| 701 | 591 | 0.011451 | 2 | 1.0000 |
| 707 | 588 | 0.014135 | 2 | 1.0000 |
| 707 | 589 | 0.014981 | 2 | 1.0000 |
| 707 | 590 | 0.01558 | 2 | 1.0000 |
| 707 | 591 | 0.012699 | 2 | 1.0000 |

## Hardware samples during measured SFT updates

Samples are approximate. GPU readings include other device activity. Process-tree RSS can count shared pages more than once. Neither substitutes for the worker allocator peaks.

The archive contains 16 six-path attempts excluded by the memory screen.

| ctx | samples | max tree RSS MiB | GPU temp range °C | median SM MHz | median GPU watts |
|---|---|---|---|---|---|
| 256 | 464 | 2775 | 51.6–59.3 | 806 | 19.8 |
| 1024 | 514 | 2780 | 53.0–65.1 | 922 | 44.8 |
| 4096 | 3054 | 2765 | 55.7–70.0 | 1155 | 55.3 |
