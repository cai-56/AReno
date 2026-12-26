# Selected log probabilities on one 12 GB GPU

[AReno #588](https://github.com/inclusionAI/AReno/issues/588) · [Methods and commands](PROTOCOL.md) · [Full tables](tables.md) · [Thresholds and interference](sensitivity.md) · [Per-step data](raw/) · [Patch](https://github.com/cai-56/AReno/commit/9c531ff0b36e839816558b63a79876732e9ddcf7)

**At 4096 tokens, enabling CCE saved 2.60 GiB on either checkout. Each implementation improved full-update throughput in five of six paired rounds, with a median gain of 4.0%.** This is an independent comparison of [HGinkgo's #701](https://github.com/inclusionAI/AReno/pull/701) and [diplomatK's #707](https://github.com/inclusionAI/AReno/pull/707), with a separate correction to the original dense scorer. All numbers come from one RTX 5070 Ti Laptop running Qwen3-0.6B or explicitly labeled synthetic inputs. Both candidate revisions have the same parent, the unmodified competition baseline.

Run `python3 -B evidence/verify.py` from the artifact checkout to verify checksums and rebuild the tables, figures and input fixtures with the standard library. No model download or GPU is required for this step. [The archive protocol](PROTOCOL.md#published-records) describes the fields kept for verification.

## What changes during a full optimizer update?

One BF16 sequence, LoRA rank 8, 64 supervised tokens, no optimizer offload. Each of six balanced rounds per context starts a fresh process per path, warms up twice and measures ten updates. Timing covers a public `Trainer.train` call on a prepared batch. Throughput counts all input tokens. The worker measures CUDA allocator peaks. Each percentage is the median change in throughput within paired rounds. Wins count the rounds with higher throughput. See the [full tables](tables.md) for worker-only timings and supervised tokens per second.

| Tokens | Comparison | Peak allocated MiB, control → test | Saved MiB | Throughput change % [min, max] | Wins |
|---:|---|---:|---:|---:|---:|
| 256 | Fix vs original | 2,889.60 → 2,881.63 | 7.97 | +1.6 [-12.3, +22.4] | 4/6 |
| 256 | #701 on vs off | 2,592.64 → 2,372.26 | 220.38 | +1.0 [-19.1, +8.4] | 4/6 |
| 256 | #707 on vs off | 2,889.60 → 2,670.76 | 218.83 | +0.7 [-15.9, +10.8] | 3/6 |
| 1024 | Fix vs original | 3,803.10 → 3,803.10 | -0.004 | +4.2 [-4.1, +12.3] | 4/6 |
| 1024 | #701 on vs off | 3,504.60 → 2,607.35 | 897.25 | +0.8 [-13.1, +70.4] | 4/6 |
| 1024 | #707 on vs off | 3,803.10 → 2,905.13 | 897.96 | -0.1 [-23.8, +3.2] | 2/6 |
| 4096 | Fix vs original | 7,545.97 → 7,546.00 | -0.03 | +0.5 [-2.2, +24.6] | 4/6 |
| 4096 | #701 on vs off | 7,249.22 → 4,584.48 | 2,664.74 | +4.0 [-2.9, +6.5] | 5/6 |
| 4096 | #707 on vs off | 7,545.97 → 4,881.22 | 2,664.74 | +4.0 [-14.6, +4.7] | 5/6 |

![Peak allocated memory saved and paired throughput changes by context](training.svg)

**A fair control matters.** Both #701 modes share the embedding and head storage. The original and both #707 modes use separate storage. The checkpoint contains two [byte-identical BF16 matrices](raw/weights.jsonl) of 296.75 MiB each. At 4096 tokens, switching from the original checkout to #701 with CCE **disabled** already saves 296.75 MiB of peak allocation. Use on versus off within the same checkout to estimate the incremental effect of CCE.

### When would I turn it on?

- **4096 tokens with a memory constraint.** I would try #701 first at the tested revisions. Its peak fell by 36.8% against its own disabled path. It passed every isolated projection check and had no LoRA tensor over 2% in the instrumented update. #707 saved essentially the same number of bytes, but I would resolve the high-confidence gradient differences below before using it for precision-sensitive training.
- **1024 tokens.** Enable CCE if roughly 0.88 GiB would make the batch fit. The paired throughput medians are +0.8% for #701 and −0.1% for #707. The largest apparent speedup, +70.4% for #701 in round 1, includes [two slow disabled steps](raw/sft-701off-1024-1.jsonl) of 5.345 and 5.443 seconds. Comparing the median step within that pair gives +2.3%. Both steps count in the main result.
- **256 tokens.** The switch saves only about 220 MiB. With memory to spare, keep the simpler dense route and test the actual workload before changing it for speed. Both observed ranges include slower rounds.

**Why does #707 win five rounds but take longer overall?** The median gives each round equal weight. Pooling all 60 updates per path counts every second. In round 2 the enabled #707 path lost 14.6% at 4096 tokens. Across the whole run, [pooled throughput](tables.md#matched-controls) went from 506.3 to 499.3 tokens/s (−1.4%). #701 went from 500.9 to 516.5 (+3.1%). For a fixed training budget, consider this second measure as well.

Power varied across rounds. The [4096-token samples](sensitivity.md#sustained-device-load-at-4096-tokens) show about 45 W in rounds 1–2 and 65 W in rounds 3–6. In the latter four rounds, both implementations improved throughput in every pair. Each was slower in round 2. Power was observed, never assigned as a treatment. Even the disabled #707 control beat the original by 26.7% in round 1 while matching its loss and gradient norm at every step. These timings leave room for host interference.

The long-context paired medians remain positive using only the original attempts (+3.5% for #701, +4.5% for #707). They also remain positive with all 13 attempts included (+3.3%, +4.4%). For the dense fix, the equivalent 4096-token median changes sign between the original and screened schedules. Treat the fix as a numerical correction.

The [sensitivity analysis](sensitivity.md) compares the first attempts, accepted rounds, all attempts and estimates with each round omitted in turn. It also shows the two **disabled** paths against the original. Their loss, gradient norm and checkpoint comparisons help separate storage effects from changes to the scorer.

The [memory screen](screen.py) triggered on 16 six-path blocks. The complete affected blocks were repeated in the same order. Every attempt is archived, including complete repeats that failed the same screen. The screen uses no time or throughput cutoff. Ranges show observed variation across rounds on this laptop. They are not confidence intervals.

## Can a small forward error hide a wrong gradient?

Yes. Consider one scalar input of 1, upstream 1, 127 zero rows and last two weights 20 and 32. Choose the final class. The correct target derivative is about 6.144 × 10⁻⁶. In FP32, the original scorer's log probability differs from the materialized reference by 1.43 × 10⁻⁶, yet dW has absolute L2 error 1.49 × 10⁻⁶ and relative error 17.16%. In BF16 the original target gradient vanishes.

The [patch](https://github.com/cai-56/AReno/blob/9c531ff0b36e839816558b63a79876732e9ddcf7/areno/engine/runtime/logprobs.py#L211-L272) subtracts the row maximum before subtracting the small log normalizer. It computes the target residual in FP32 before converting the complete derivative to the shard dtype. Off-shard columns retain their original softmax contribution.

![Gradient failures by logit shift, margin and dtype](shifts.svg)

All 336 forward comparisons in this grid pass. Gradient failures total 70/84 for the original, 0/84 for the fix, 0/84 for #701 and 47/84 for #707. These deliberately saturated cases measure sensitivity. The frequencies do not estimate error rates in training. A scalar FP64 expression gives an independent check on the reference. In the example above, FP32 log_softmax itself has 0.0564% dW error against that expression. A pass here means agreement with the reference specified in the issue.

Subtracting 32 from every logit isolates a [different #707 case](https://github.com/inclusionAI/AReno/issues/588#issuecomment-8016027336). FP32 logp matches exactly, while dW differs by 1.19 × 10⁻⁷ against a reference norm of 8.69 × 10⁻⁶, or 1.37%. The [minimal probe](repro707.py) repeats each configuration ten times.

## Does this show up in a real Qwen3 update?

On the first 1024-token arithmetic example, 64 positions have nonzero upstream derivatives. The original dense path rounds **30 of 64** nonzero target-logit derivatives to zero. The fix loses **0 of 64**. This concerns one column per position. Other columns can still contribute gradients. For the 27 positions with reference logp above −0.001, relative dX error drops from 1.27 to 0.00329. Their combined dX reference norm is only 1.01 × 10⁻⁵.

| Path | LoRA gradient relative L2 | Worst tensor | Nonzero tensors above 2% |
|---|---:|---:|---:|
| Original | 1.257% | 2.758% | 3/196 |
| Residual fix | 0.908% | 2.139% | 1/196 |
| #701 on | 0.994% | 1.866% | 0/196 |
| #707 on | 1.052% | 2.276% | 3/196 |

This untimed comparison uses all 392 LoRA gradients before clipping against a separate materialized update. The [raw results](raw/calibration.jsonl) identify every tensor above 2%. The fix's remaining violation is `layers.0.self_attn.q_proj.lora_B.weight`, which was within tolerance on the original path. Its reference norm is 0.00612837 and absolute error is 0.00013109, exceeding its local budget by 0.00000852. It accounts for 0.034% of the total squared error. [The per-tensor gate remains open](sensitivity.md) under that stricter interpretation. The frozen-head replay with singleton rows and signed gradients also passes for all four paths. This tests the scorer in isolation. The LoRA measurement also includes backpropagation through the rest of the BF16 model.

### Is the same seed sufficient to reproduce a training trace?

At 256 tokens, the six accepted #707 runs produced six distinct sequences of loss and gradient norm. All six started with loss 0.968150. Their first pre-clip gradient norms ranged from 1.72777 to 1.73969. At 1024 tokens the first difference appeared at step 9. At 4096 tokens the scalar traces agreed. For the other five paths the scalar traces agreed across repeats at every length. The [fixed-seed comparison](sensitivity.md#variation-at-a-fixed-seed) records the largest differences. The test cannot isolate their cause.

## How much of the saving comes from the output head?

Both tiled implementations passed the allocation check at each of the two vocabulary sizes in FP32 and BF16. The shape trace found no ATen output with as many elements as the dense projection. Every materialized positive control exposed such an output. The correction keeps the original dense projection.

The first three numeric columns below measure a synthetic **trainable** BF16 head with 4096 tokens, hidden size 1024 and 65536 classes. The last two use the **frozen** Qwen3 head with 1024 real hidden states and 151936 classes. Extra allocation excludes resident inputs. Times cover the forward and backward calls only.

| Path | Synthetic peak MiB | Synthetic extra MiB | Median ms | Qwen3 extra MiB | Median ms |
|---|---:|---:|---:|---:|---:|
| Materialized FP32 log_softmax | 3,224.31 | 3,072.02 | 64.81 | — | — |
| Original | 1,560.38 | 1,408.08 | 83.46 | 816.09 | 45.31 |
| Residual fix | 1,432.39 | 1,280.10 | 85.56 | 816.10 | 50.49 |
| #701 on | 424.34 | 272.05 | 54.20 | 69.96 | 24.17 |
| #707 on | 560.33 | 408.03 | 102.17 | 11.29 | 27.57 |

## Does a saved adapter survive reload?

All 14 checks recovered the saved tensor digest and identical greedy tokens. The largest absolute reload logp difference was 0. Each reloaded adapter then changed after an update with a fresh optimizer. The loss below was evaluated before that further update on 512 held-out targets per seed. Three seeds use the same twelve training examples and eight held-out examples.

The last three columns use separate four-seed GRPO runs. The native mean comes from the TensorBoard tag `train/logp_abs_diff_mean` over updates 3–12. The reward is the fraction of correct first integers on updates 9–12. [Per-seed values and reward curves](tables.md#native-grpo-diagnostics) include zero-gradient groups.

| Path | Held-out loss | Change vs original | Native mean | Nonzero updates / 48 | Last four reward |
|---|---:|---:|---:|---:|---:|
| Original | 0.885447 | +0.000% | 0.012853 | 8/48 | 1.00000 |
| Residual fix | 0.885054 | -0.044% | 0.014445 | 8/48 | 1.00000 |
| #701 on | 0.885121 | -0.037% | 0.013573 | 8/48 | 1.00000 |
| #707 on | 0.885518 | +0.008% | 0.014349 | 8/48 | 1.00000 |

Loss change is the ratio of the two means minus one. The full tables also give paired differences by seed. No approximate gradient filtering was used.

The [native metric](https://github.com/cai-56/AReno/blob/9c531ff0b36e839816558b63a79876732e9ddcf7/areno/api/backend/cuda/losses.py#L160-L187) compares rollout and training scores on response tokens. Its mean was **higher** after the fix (0.014445 vs 0.012853). The materialized projection test asks a different question by holding inputs and upstream gradients fixed. Neither result implies an improvement in policy quality. Each path had only eight nonzero-gradient updates out of 48 and a perfect final-window reward. The task is too easy to distinguish these policies.

## Validation and scope

- [CPU suite](checks.json) with Python 3.10.12 and PyTorch 2.9.1+cpu, 1,484 passed and 94 skipped. A separate [two-rank Gloo check](raw/shards.jsonl) verifies the dense fallback on CPU.
- [CUDA environment](checks.json) ready with native attention. The optional FlashAttention package is absent. Focused tests passed on [the patch](checks.json), [#701](checks.json) and [#707](checks.json). The separate stress suite covers cases beyond those tests.
- Adapter save and reload verifies tensor digests, greedy tokens and log probabilities, followed by an additional update. Optimizer state and step counters restart. This tests the public adapter checkpoint contract.
- These short arithmetic workloads do not establish general model quality. Results apply to the pinned versions, hardware and configuration in [PROTOCOL.md](PROTOCOL.md). No multi-GPU CUDA or full-parameter training claim is made.
