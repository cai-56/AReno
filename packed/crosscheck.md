# Rechecking the #707 FP32 fix on the RTX 5070 Ti Laptop

[Author’s 4090 results](https://github.com/inclusionAI/AReno/issues/588#issuecomment-8089237941) · [Original report](https://github.com/inclusionAI/AReno/issues/588#issuecomment-8016027336) · [Protocol and commit pins](peer-plan.md) · [Driver](peer.py)

**Updated CCE passed 60/60 FP32 calls on the 129-class regression.** The following tables keep the earlier measurements and use a separate record for every new call. PyTorch 2.9.1+cu128, Triton 3.5.1, TF32 off, one GPU.

## 129 logits across two tiles

One FP32 hidden value x = 1, upstream +1. The target, runner-up and 127 other weights are s, s − 12 and s − 32. The runner-up is 127 for target 128 and 128 for target 0. The same device materializes linear(x, W), FP32 log-softmax and selection. Maxima cover all ten calls per cell. With a single target the absolute loss and logp errors coincide.

| Target | s | Path | Target dW | Δlogp | dW abs / rel L2 | dX abs / rel L2 | Passed |
| ---- | ---- | ---- | ---- | ---- | ---- | ---- | ---- |
| 128 | 0 | [503e0af](raw/peer-shift-old.jsonl) | 6.2584877e-06 | 0 | 1.19e-07 / 0.0137248 | 5.09e-11 / 6.90785e-07 | 0/10 |
| 128 | 0 | [35b20f3](raw/peer-shift-new.jsonl) | 6.1392784e-06 | 0 | 4.55e-13 / 5.23558e-08 | 2.18e-11 / 2.96051e-07 | 10/10 |
| 128 | 0 | [original](raw/peer-shift-base.jsonl) | 6.1392784e-06 | 0 | 0 / 0 | 0 / 0 | 10/10 |
| 128 | 0 | [#737](raw/peer-shift-revised.jsonl) | 6.1392784e-06 | 0 | 0 / 0 | 0 / 0 | 10/10 |
| 128 | +32 | [503e0af](raw/peer-shift-old.jsonl) | 7.6293945e-06 | 1.43e-06 | 1.49e-06 / 0.171559 | 4.77e-05 / 0.648114 | 0/10 |
| 128 | +32 | [35b20f3](raw/peer-shift-new.jsonl) | 6.1392784e-06 | 0 | 4.55e-13 / 5.23558e-08 | 1.46e-11 / 1.97788e-07 | 10/10 |
| 128 | +32 | [original](raw/peer-shift-base.jsonl) | 7.6293945e-06 | 1.43e-06 | 1.49e-06 / 0.171559 | 4.77e-05 / 0.648114 | 0/10 |
| 128 | +32 | [#737](raw/peer-shift-revised.jsonl) | 6.1392784e-06 | 0 | 0 / 0 | 0 / 0 | 10/10 |
| 128 | -32 | [503e0af](raw/peer-shift-old.jsonl) | 5.7816505e-06 | 4.77e-07 | 3.58e-07 / 0.0411743 | 1.14e-05 / 0.154884 | 0/10 |
| 128 | -32 | [35b20f3](raw/peer-shift-new.jsonl) | 6.1392784e-06 | 0 | 4.55e-13 / 5.23558e-08 | 1.46e-11 / 1.96948e-07 | 10/10 |
| 128 | -32 | [original](raw/peer-shift-base.jsonl) | 5.6624413e-06 | 4.77e-07 | 4.77e-07 / 0.054899 | 1.53e-05 / 0.206515 | 0/10 |
| 128 | -32 | [#737](raw/peer-shift-revised.jsonl) | 6.1392784e-06 | 0 | 0 / 0 | 0 / 0 | 10/10 |
| 0 | 0 | [503e0af](raw/peer-shift-old.jsonl) | 6.2584877e-06 | 0 | 1.19e-07 / 0.0137248 | 5.09e-11 / 6.90785e-07 | 0/10 |
| 0 | 0 | [35b20f3](raw/peer-shift-new.jsonl) | 6.1392784e-06 | 0 | 4.55e-13 / 5.23558e-08 | 1.46e-11 / 1.97367e-07 | 10/10 |
| 0 | +32 | [503e0af](raw/peer-shift-old.jsonl) | 7.6293945e-06 | 1.43e-06 | 1.49e-06 / 0.171559 | 4.77e-05 / 0.648114 | 0/10 |
| 0 | +32 | [35b20f3](raw/peer-shift-new.jsonl) | 6.1392784e-06 | 0 | 4.55e-13 / 5.23558e-08 | 1.46e-11 / 1.97788e-07 | 10/10 |
| 0 | -32 | [503e0af](raw/peer-shift-old.jsonl) | 5.7816505e-06 | 4.77e-07 | 3.58e-07 / 0.0411743 | 1.14e-05 / 0.154883 | 0/10 |
| 0 | -32 | [35b20f3](raw/peer-shift-new.jsonl) | 6.1392784e-06 | 0 | 4.55e-13 / 5.23558e-08 | 1.38e-10 / 1.87101e-06 | 10/10 |

The FP32 target dW was 6.1392784e-06. Its real-arithmetic value is t / (1 + t) ≈ 6.1441762e-06, where t = exp(−12) + 127 exp(−32). The pass criterion uses the full dW and dX relative L2 ≤ 1e−4 against materialized PyTorch, with logp atol = rtol = 1e−5.

* [503e0af off](raw/peer-shift-oldoff.jsonl) matched the original scorer’s four recorded metrics in 60/60 calls.
* [35b20f3 off](raw/peer-shift-newoff.jsonl) matched the original scorer’s four recorded metrics in 60/60 calls.
* [original](raw/peer-shift-base.jsonl) passed 20/60 calls across both targets.
* [#737](raw/peer-shift-revised.jsonl) passed 60/60 calls across both targets.
* [503e0af](raw/peer-shift-old.jsonl) passed 0/60 calls across both targets.
* [35b20f3](raw/peer-shift-new.jsonl) passed 60/60 calls across both targets.

## Coverage beyond the reproducer

The updated checkout’s [CUDA and CPU CCE tests](raw/peer-tests.jsonl) passed 33/33, including 6/6 new small-residual tests. The independent projection audit also includes masked, one-sided, tied and non-contiguous inputs. The [84-case sweep](../evidence/sweep.py) varies the gap and common shift at target 128. The [wide sweep](margin.py) varies vocabulary, gap and label with upstream −1/64. The [last-channel check](spot.py) repeats two of those cases at all three label positions.

| Audit | Dtype | 503e0af passed | 35b20f3 passed | Fail → pass | Pass → fail | New max abs dW | New max rel dW | New max rel dX |
| ---- | ---- | ---- | ---- | ---- | ---- | ---- | ---- | ---- |
| Projection | FP32 | [7/9](../evidence/raw/head-707.jsonl) | [9/9](raw/peer-head.jsonl) | 2 | 0 | 0.001976 | 1.057e-06 | 1.815e-06 |
| Projection | BF16 | [8/9](../evidence/raw/head-707.jsonl) | [8/9](raw/peer-head.jsonl) | 0 | 0 | 0.3005 | 0.1716 | 0.6494 |
| 129 classes | FP32 | [11/42](../evidence/raw/sweep-707.jsonl) | [42/42](raw/peer-sweep.jsonl) | 31 | 0 | 2.328e-10 | 6.658e-08 | 1.657e-06 |
| 129 classes | BF16 | [26/42](../evidence/raw/sweep-707.jsonl) | [26/42](raw/peer-sweep.jsonl) | 0 | 0 | 1.49e-06 | 0.7326 | 3.636 |
| Wide | FP32 | [32/126](raw/margin-707.jsonl) | [89/126](raw/peer-margin.jsonl) | 57 | 0 | 1.052e-07 | 0.01974 | 0.01974 |
| Wide | BF16 | [96/126](raw/margin-707.jsonl) | [96/126](raw/peer-margin.jsonl) | 0 | 0 | 1.192e-07 | 1 | 1 |
| Last channel | FP32 | [0/6](raw/spot-707.jsonl) | [6/6](raw/peer-spot.jsonl) | 6 | 0 | 5.283e-18 | 1.668e-10 | 0 |
| Last channel | BF16 | [3/6](raw/spot-707.jsonl) | [3/6](raw/peer-spot.jsonl) | 0 | 0 | 1.49e-08 | 0.02941 | 0.0283 |

Each input counts once within its suite. Suites overlap. Absolute and relative maxima may occur on different rows. Relative L2 limits are 1e−4 for FP32 and 2% for BF16. The logp and loss absolute and relative tolerances are 1e−5 and 1e−2 respectively for the two precisions.

The wide sweep also has a closed form. Counts below include both dX and dW in the gradient check.

| Commit | Dtype | Logp misses | Gradient misses | dW closer to closed form among misses |
| ---- | ---- | ---- | ---- | ---- |
| 503e0af | FP32 | 0 | 94/126 | 30/94 |
| 503e0af | BF16 | 0 | 30/126 | 3/30 |
| 35b20f3 | FP32 | 0 | 37/126 | 28/37 |
| 35b20f3 | BF16 | 0 | 30/126 | 3/30 |

The last column requires an improvement in relative dW error above 1e−10. The [derivation and reference](PROTOCOL.md#output-head-only) are the same for both versions.

## The same shifted input in two dtypes

The independent projection audit also uses target 128 with a +32 shift. Casting this input to BF16 preserves all its values exactly (x = 1, weights 0, 20 and 32). The references materialize in the respective projection dtype, then use FP32 log-softmax. These four cases already count toward the projection rows above. The small absolute errors matter here because the gradient norms are small.

| Commit | Dtype | Δlogp | dW abs / ref L2 | dW rel L2 | dX abs / ref L2 | dX rel L2 | Passed |
| ---- | ---- | ---- | ---- | ---- | ---- | ---- | ---- |
| [503e0af](../evidence/raw/head-707.jsonl) | FP32 | 1.4305e-06 | 1.4901e-06 / 8.6857e-06 | 0.171559 | 4.7684e-05 / 7.3573e-05 | 0.648114 | False |
| [503e0af](../evidence/raw/head-707.jsonl) | BF16 | 1.4305e-06 | 1.4901e-06 / 8.6823e-06 | 0.171628 | 4.7684e-05 / 7.3433e-05 | 0.649351 | False |
| [35b20f3](raw/peer-head.jsonl) | FP32 | 0 | 4.5475e-13 / 8.6857e-06 | 5.23558e-08 | 1.4552e-11 / 7.3573e-05 | 1.97788e-07 | True |
| [35b20f3](raw/peer-head.jsonl) | BF16 | 1.4305e-06 | 1.4901e-06 / 8.6823e-06 | 0.171628 | 4.7684e-05 / 7.3433e-05 | 0.649351 | False |

For a quick reproduction after preparing the [checkouts and environment](PROTOCOL.md#environment), run the following from their parent directory. Change `pr707fix` to `pr707` for the previous version. This uses the [same comparator](../scripts/audit_projection.py) and needs no model weights.

```bash
NVIDIA_TF32_OVERRIDE=0 TORCH_ALLOW_TF32_CUBLAS_OVERRIDE=0 \
PYTHONPATH="$PWD/pr707fix:$PWD/revised/scripts" python - <<'PY'
import torch
from audit_projection import compare, confidence_case
from areno.accel.cce import cut_logprobs

torch.set_float32_matmul_precision("highest")
for dtype in (torch.float32, torch.bfloat16):
    print(dtype, compare(confidence_case(32, dtype, "cuda"), cut_logprobs))
PY
```

## Can both fixes run together?

The [temporary worktree](peer-plan.md#compatibility-check) applies only the six #737 files to 35b20f3. [Focused tests](raw/peer-joint-tests.jsonl) passed 51/51. The 55 reports include four dtype subtests from two [unittest methods](../tests/test_logprobs_cpu.py). Each parent counts once. The [combined fallback](raw/peer-shift-joint.jsonl) passed 60/60 calls on the FP32 regression. On the BF16 uneven pack, 4096 tokens carry 121 supervised targets. One fresh update per route, seed 588. Input, initial weights and upstream gradients match across all four runs.

| Tree | CCE | Δloss | Max Δlogp | Global rel L2 | Worst tensor | Abs / ref L2 at worst | Over 2% |
| ---- | ---- | ---- | ---- | ---- | ---- | ---- | ---- |
| [35b20f3](raw/peer-audit-patched-707off.jsonl) | Off | 0 | 1.907e-06 | 2.5399% | 10.0765% | 0.0027439 / 0.027231 | 168/392 |
| [35b20f3](raw/peer-audit-patched-707.jsonl) | On | 5.96e-08 | 2.503e-06 | 1.2633% | 2.9118% | 0.0020173 / 0.069279 | 24/392 |
| [35b20f3 + #737](raw/peer-audit-joint-707off.jsonl) | Off | 0 | 0 | 0.0000% | 0.0000% | – | 0/392 |
| [35b20f3 + #737](raw/peer-audit-joint-707.jsonl) | On | 5.96e-08 | 2.503e-06 | 1.2633% | 2.9118% | 0.0020173 / 0.069279 | 24/392 |

The [fresh materialized control](raw/peer-audit-oracle.jsonl) and [FP64 normalization check](raw/peer-audit-double.jsonl) reproduce their respective earlier reference digests. The table uses FP32 normalization. Each row compares the full pre-clip LoRA gradient and the individual tensors. Enabling CCE bypasses the dense fallback. After applying #737 the CCE score and gradient digests stayed unchanged. The combined fallback matched the materialized digests.

## Output head only

Updated checkout, 4096 × 1024, trainable W. Two warmups, ten synchronized forward/backward calls per scorer. The dense baseline here materializes FP32 log-softmax. Extra allocation subtracts the resident inputs. Times are medians in milliseconds. Each pair is reference / CCE.

| Dtype | V | Allocated MiB | Reserved MiB | Extra MiB | ms | Dense-sized CCE returns |
| ---- | ---- | ---- | ---- | ---- | ---- | ---- |
| FP32 | 32768 | 1696.31 / 304.34 | 1722.00 / 332.00 | 1536.02 / 144.05 | 98.32 / 358.43 | 0 |
| FP32 | 65536 | 3360.31 / 560.34 | 3386.00 / 586.00 | 3072.02 / 272.05 | 205.01 / 717.53 | 0 |
| BF16 | 32768 | 1624.31 / 304.33 | 2090.00 / 364.00 | 1536.02 / 216.03 | 29.62 / 61.09 | 0 |
| BF16 | 65536 | 3224.31 / 560.33 | 3882.00 / 682.00 | 3072.02 / 408.03 | 59.16 / 99.74 | 0 |

The [shape trace](raw/peer-shapes.jsonl) checks ATen returns, including views. It cannot see kernel-local storage. The [allocator test](raw/peer-head.jsonl) also checks whether extra peak allocation is below one dense input-dtype logits buffer and below the reference.

## Four rows per BF16 update at 35b20f3

Qwen3-0.6B on the same 12 GB device. Four independent on/off pairs alternate which switch runs first. Each trial runs twelve public Trainer calls including two warmups. All 80 timed updates enter the rates. These runs are separate from the original [six-round comparison](tables.md).

| CCE | 6 GiB cap | Capped peak MiB | Uncapped alloc / reserved MiB | ms / update | Tokens/s | Flagged |
| ---- | ---- | ---- | ---- | ---- | ---- | ---- |
| Off | [OOM step 1](raw/peer-budget-707off-0.jsonl) | – | 7545.97 / 7852.00 | 3146.3 | 1301.83 | 0/4 |
| On | [12/12](raw/peer-budget-707-0.jsonl) | 3505.32 | 3505.32 / 3620.00 | 2955.5 | 1385.89 | 0/4 |

The capped CCE runs on [503e0af](raw/budget-m4-707-588.jsonl) and [35b20f3](raw/peer-budget-707-0.jsonl) produced identical adapter tensor digests after 12 BF16 updates. This checks this particular trajectory only.

CCE saved 4040.65 MiB of peak allocated memory. Median paired throughput change +7.01%, pooled +6.46%, 4/4 pairs faster. The cap applies to the worker allocator. The capped trials are untimed. A flag marks possible concurrent use, as defined in the [protocol](PROTOCOL.md#memory-and-timing).

| Pair | First | Off tokens/s | On tokens/s | Δ throughput | Saved MiB | Flagged |
| ---- | ---- | ---- | ---- | ---- | ---- | ---- |
| 1 | Off | [1313.10](raw/peer-benchmark-707off-1.jsonl) | [1353.63](raw/peer-benchmark-707-1.jsonl) | +3.09% | 4040.65 | – |
| 2 | On | [1313.98](raw/peer-benchmark-707off-2.jsonl) | [1394.36](raw/peer-benchmark-707-2.jsonl) | +6.12% | 4040.65 | – |
| 3 | Off | [1294.44](raw/peer-benchmark-707off-3.jsonl) | [1396.73](raw/peer-benchmark-707-3.jsonl) | +7.90% | 4040.65 | – |
| 4 | On | [1286.23](raw/peer-benchmark-707off-4.jsonl) | [1399.89](raw/peer-benchmark-707-4.jsonl) | +8.84% | 4040.65 | – |

Dropping each pair in turn gives pooled changes from +5.67% to +7.62%. These comparisons are within the new checkout. Differences from earlier sessions cannot isolate the FP32 code change.

**Clock discrepancy.** For [pair 3](raw/peer-benchmark-707off-3.jsonl) (707off), elapsed epoch time between calls 2 and 3 was 0.429 s shorter than the monotonic duration of call 2, the last warmup. Calls ran sequentially. Rates sum only the monotonic durations of calls 3–12. No trial was removed. Excluding this whole pair would give +5.98% pooled.
