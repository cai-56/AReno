# Reproducing the same-update comparison

## Verify the archive without a GPU

The [PR](https://github.com/inclusionAI/AReno/pull/737) links to a fixed artifact commit. Start in an empty directory. The offline checks use Python 3.10+ and the standard library. Keep LF line endings. If the branch moves, check out the linked artifact commit before running the checks.

```bash
git -c core.autocrlf=false clone --depth=5 --branch evidence/packed-projection https://github.com/cai-56/AReno.git artifact
P="$PWD/artifact/packed"
python3 -B "$P/verify.py"
python3 -B "$P/tables.py" > tables.md
diff -u "$P/tables.md" tables.md
python3 -B "$P/plot.py" > choices.svg
diff -u "$P/choices.svg" choices.svg
python3 -B "$P/peer_report.py" > crosscheck.md
diff -u "$P/crosscheck.md" crosscheck.md
python3 -B artifact/recheck/verify.py
```

The packed verifier rebuilds the decision tables, figure and [separate review of the December 26 fix](crosscheck.md). It checks the manifest, pairings, switches, masks, analytical controls, starting parameters and worker records. The last one checks the previous two studies. Hashes identify retained files. Reproducing the executions requires the environment below.

## Five separate checkouts

| Directory | Commit | What runs |
| ---- | ---- | ---- |
| base | [25f5fed](https://github.com/inclusionAI/AReno/commit/25f5fedd01cddbe34651a5da005ee3da4511b691) | Competition baseline and the two materialized controls |
| revised | [4647170](https://github.com/inclusionAI/AReno/pull/737/commits/46471709393224988d59b121473656d7bcadc0e5) | Bounded FP32 reduction in the dense fallback |
| pr701 | [5b1d129](https://github.com/inclusionAI/AReno/pull/701/commits/5b1d129b984c0b15de91a52948b55071571ac716) | HGinkgo’s implementation, both states of `ARENO_CCE` |
| pr707 | [503e0af](https://github.com/inclusionAI/AReno/pull/707/commits/503e0afb18a58924ba5dbc5990056af4ae367c66) | diplomatK’s implementation, both states of `runtime.cce` in all original comparisons |
| pr707fix | [35b20f3](https://github.com/inclusionAI/AReno/pull/707/commits/35b20f31207a627170a88f9b364219823134ac23) | Follow-up to #707, records prefixed with `peer-` |

```bash
git -C artifact worktree add --detach ../base 25f5fedd01cddbe34651a5da005ee3da4511b691
git -C artifact worktree add --detach ../revised 46471709393224988d59b121473656d7bcadc0e5
candidate() {
    git -C artifact fetch --depth=1 https://github.com/inclusionAI/AReno.git "$2"
    git -C artifact worktree add --detach "../$1" "$2"
}
candidate pr701 5b1d129b984c0b15de91a52948b55071571ac716
candidate pr707 503e0afb18a58924ba5dbc5990056af4ae367c66
candidate pr707fix 35b20f31207a627170a88f9b364219823134ac23
test "$(git -C pr707fix rev-parse 'HEAD^{tree}')" = dccf0d2ab90fce671e61404c2fe1bc36c7bfe084
```

The three peer checkouts omit the #737 fallback change. Their off runs use the original scorer. The linked PRs may have changed since these commits.

For a complete replay, also create the temporary combined tree using the [compatibility commands](peer-plan.md#compatibility-check) before the build below. This sixth tree is used only for integration checks.

## Environment

Use a discrete CUDA GPU with native BF16 support. The test device was an RTX 5070 Ti Laptop with 12,227 MiB under WSL2 Ubuntu 22.04, driver 621.40, CUDA 12.8, Python 3.10.12, PyTorch 2.9.1+cu128 and Triton 3.5.1. CUDA development tools and matching Python headers are needed for Trainer. The test build targeted SM 120 and reused a single extension after checking that the five `areno/accel/csrc` Git trees were identical. On WSL set `TRITON_LIBCUDA_PATH=/usr/lib/wsl/lib` if needed. Use a POSIX temporary directory for local sockets. The recorded runs staged Python imports, AReno source and temporary IPC files on a private memory-backed filesystem. Weights, large shared libraries and records remained on disk.

```bash
export EVIDENCE="$PWD/artifact/evidence" MODEL="$PWD/model"
export OUT="$PWD/results" JOBS="$PWD/scratch"
export CUDA_VISIBLE_DEVICES=0 OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 PYTHONHASHSEED=588
export TOKENIZERS_PARALLELISM=false
mkdir -p "$OUT" "$JOBS"
python3.10 -m venv env
source env/bin/activate
python -m pip install -r "$EVIDENCE/requirements.txt"
python -c 'import torch, triton; print(torch.__version__, torch.version.cuda, triton.__version__); assert torch.cuda.is_bf16_supported()'
```

### Output head only

These commands require neither model weights nor a compiled AReno attention extension. For a shorter check, run just `spot`. It exercises both examples on all four paths with the PR’s [comparator](../scripts/audit_projection.py).

For the 129-class FP32 test alone, use the last two commands with the given checkouts. Each prints 60 records to stdout.

```bash
python "$P/run.py" spot
python "$P/run.py" margin
python -B "$P/tables.py" --raw "$OUT" --only margin
NVIDIA_TF32_OVERRIDE=0 PYTHONPATH="$PWD/pr707" python "$P/peer.py" shift old
NVIDIA_TF32_OVERRIDE=0 PYTHONPATH="$PWD/pr707fix" python "$P/peer.py" shift new
```

The [sweep](margin.py) fixes one hidden vector of width 64 at the first unit vector. Weight row `y` has a single nonzero entry `a` in that coordinate. The only nonzero projected logit is exactly `a`. Both head tensors require gradients. There are 3 vocabulary sizes × 3 target positions × 14 gaps × 2 dtypes. Compare the entire dX and dW, including zeros, with native trainable projection, FP32 log-softmax and gather.

For vocabulary size V and upstream g = −1/64, let `t = (V−1) exp(−a)`. Exact selected logp is `−log1p(t)` and the derivative at the target is `d = g t/(1+t)`. The nonzero dW column has d at the target and `−d/(V−1)` elsewhere. The nonzero dX coordinate is `a d`. The [follow-up](spot.py) moves the product to the last channel. It uses 60-digit decimal arithmetic with an unshifted denominator and runs all three label positions for both previously identified shapes and dtypes. This is a post-hoc check. The absolute and relative tolerances are both 1e-5 in FP32 or 1e-2 in BF16 for scores and the one-site loss. The gradient limit is relative L2 of 1e-4 or 2%, respectively. The comparison uses materialized PyTorch throughout. The analytical control has no pass threshold.

### Public Trainer

Build each checkout or copy the extension only after checking the native source and build settings. Set the architecture for the local device. Reuse an existing model directory if its hashes agree. Otherwise the download block obtains just the pinned revision.

```bash
export MAX_JOBS=2 TORCH_CUDA_ARCH_LIST=12.0 CFLAGS=-g0 CXXFLAGS=-g0
for src in base revised pr701 pr707 pr707fix pr707joint; do
    (cd "$src" && python setup.py build_ext --inplace)
done

mkdir -p "$MODEL"
url=https://www.modelscope.cn/models/Qwen/Qwen3-0.6B/resolve/09b42cad3d112e832108974449ccb5e8e0f5b5d1
while read -r digest file; do
    curl --retry 4 -fL -C - "$url/$file" -o "$MODEL/$file"
done < "$EVIDENCE/model.sha256"
(cd "$MODEL" && sha256sum -c "$EVIDENCE/model.sha256")
export HF_HUB_OFFLINE=1
CUDA_VISIBLE_DEVICES="" PYTHONPATH="$PWD/base:$EVIDENCE" python "$P/masks.py" "$MODEL" > "$OUT/inputs.jsonl"
python "$P/run.py" audit
python "$P/run.py" extra
python "$P/run.py" budget
python "$P/run.py" port
python "$P/run.py" benchmark
python "$P/peer.py"
python -B "$P/verify.py" --raw "$OUT"
python -B "$P/tables.py" --raw "$OUT" > my-tables.md
python -B "$P/peer_report.py" --raw "$OUT" > my-crosscheck.md
```

Use a fresh `OUT` and `JOBS` per run. The driver skips completed trials to allow restart. The [follow-up](peer-plan.md) runs after the original series. It has its own filenames and four on/off pairs at the updated commit. Its 129-class probe can also run alone without model weights. Keep the same scratch directory for all phases. Initial-gradient snapshots are removed after comparison. The three small LoRA adapter directories under `JOBS` are needed until the readers finish. [The CPU preflight](masks.py) checks the actual packer and loss VJP against the requested mask. The [public harness](../evidence/bench_trainer.py) creates all trainers with native attention, BF16, rank-8 LoRA, alpha 16, activation checkpointing, AdamW at 1e-4, clipping norm 1, TP = DP = 1, no optimizer offload, no model compilation and no quantization.

[update.py](update.py) extends the original arithmetic generator to 48 rows without cycling. It checks the first 12 against the previous input file. Each of 12 calls takes four new examples, truncating to 960 prompt and 64 response tokens. In the grouped comparisons `mini_bs` is 1, 2 or 4 and `gradient_accumulation_steps` is 4, 2 or 1. These are public Trainer arguments. Every call must advance the adapter version once. The spawned worker verifies all pack counts, scorer routes, target counts, per-pack stepping decisions and whether input and head weights share storage. The last microbatch alone steps.

### Untimed numerics

Initializations 588–590 reuse the same first four rows. The single-sequence control instead uses the first original 4096-token row. The uneven control uses lengths 511, 1001, 1047 and 1537, with 1, 7, 49 and 64 supervised positions distributed over the final 64 sites. Only seed 588 includes both off controls. No timing uses an oracle, gradient snapshot or per-score autograd hook.

[numeric.py](numeric.py) reads the materialized BF16 projection in the unmodified model. Its separate scoring path constructs next-token positions within each row, omitting each final token. It applies native FP32 log-softmax across the entire vocabulary and gathers each label. It evaluates all selected scores and retains the graph only for active sites. A separate 138-row test checks both precisions against an unchunked full-graph VJP, including a singleton sequence. Each actual training probe verifies every incoming score gradient equals −1 / supervised count or zero, and that the packed tokens, boundaries and starting adapter bytes agree.

The [secondary control](precision.md) changes only log-softmax to FP64. Selected scores return to FP32 before the original loss. It tests susceptibility to rounding in the reduction and its backward. It cannot measure the error of the whole model relative to exact arithmetic.

Worker snapshots follow the last FP32 accumulation and precede clipping. Each `norms` entry gives [reference L2, absolute error L2] computed in double precision. Use the corresponding `oracle` file for names. A zero reference passes only at zero error. Global relative L2 is the ratio of the two root sums of squares. Each path compares against its own layout’s reference. Within the oracle files, `m2` and `m4` compare with `m1` separately to isolate grouping sensitivity. `double` files compare the secondary control with the primary one. `max_scaled` divides each absolute logp difference by 0.01 + 0.01 × absolute reference logp and reports the maximum. The per-parameter results are a stricter diagnostic alongside the global result.

### Post-hoc packing check

[LoRA parameters](../areno/adapters/lora.py) use the base weight dtype and the [training worker](../areno/engine/training.py) accumulates into FP32. On each initialization the [rounding check](rounding.py) reads the transient FP32-reference snapshots on CPU, verifies that all coordinates of the one-pass gradient h are exactly representable in BF16, and compares h with the accumulated gradient g. For every coordinate, rounding g to the nearest BF16 value q minimizes the distance over BF16 numbers. Hence the Euclidean distance from g to q cannot exceed the distance from g to h. This is a bound on exact agreement, not a measure of accuracy against a true model gradient. No claim about the remaining discrepancy follows.

This check was added after observing the first seed. It ran on the host CPU on the same snapshots, before deletion. The replay script invokes it automatically after each seed. A second local calculation rounded raw FP32 bit patterns to nearest with ties to even and independently checked all six sums of squares. Only the scalar counts, norms and tensor digests are retained.

### Post-hoc cancellation check

[Two BF16 logits](two_logits.py) isolate the effect of the incoming loss gradient g on CPU. The original backward rounds −p g and g to BF16 separately. If they have equal rounded magnitudes, the target gradient vanishes. On a fixed input one can cross that threshold by varying just g. For a quick test, run `PYTHONPATH="$PWD/base" python "$P/two_logits.py"` and then repeat with `revised` in place of `base`.

Set u equal to the magnitude of g in FP32. Let q be u rounded to BF16, q′ its BF16 predecessor and m their midpoint. Because p ≤ 1, the product rounded to FP32 cannot exceed u. If that product exceeds m, both terms round to q in magnitude and cancel. Ties go to the even neighbor. The [offline calculation](metrics.py) uses integer bits and the retained probabilities to predict the entire zero set, including cases where the reference gradient was also zero. It separately counts lost nonzero gradients. The reported m/u is a guide to the scale, with the product rounded before the comparison.

The [diagnostic plan](cause-plan.md) fixes the intervention list. In [cause.py](cause.py), extract the actual 121 supervised logit rows before scoring. Evaluate native and reference logit gradients on detached copies. Check the formula against all original target gradients at eight incoming scales. Use the native scale for every intervention on the live graph. For each variant, set all inactive logits' gradients to zero and apply a vector-Jacobian product to the same 392 weights, preserving the first FP32 accumulation convention. The extra passes never update the model. Check against the actual training backward and compare digests with both full audit runs. On the original path, fixing the target residual alone leaves the scorer's own normalizer in use. Replacing all target entries with the oracle also removes differences in their normalization.

### Memory and timing

The [plan](design.md) predates the original measurements. The separate [#707 follow-up](peer-plan.md) was planned after the independent 4090 reproduction. The [driver](run.py) uses a balanced six-period order within each group size and all six permutations of group size order. Within each layout, every path occupies each of the six order positions exactly once. All 30 ordered adjacent pairs occur once within that layout’s six blocks. Each even round reverses all 18 trials in the previous round, including the layout order. The [offline check](verify.py) verifies the recorded order and all three properties. We report the geometric mean of paired throughput ratios for each forward and reverse block as an order sensitivity check. The reversal balances position, but elapsed times can differ and the load need not drift linearly.

Timing starts after ten seconds with GPU use ≤15% and memory use ≤1024 MiB. Numerics and pressure trials instead require four seconds and ≤2560 MiB. During timing, `nvidia-smi` records timestamp, memory used in MiB, utilization, power, temperature and SM clock. Published timestamps share a common shift to remove calendar time. No absolute file paths, process identifiers, checkpoint tensors or event files are published.

The measurement window starts with call 3 and ends after call 12. Peak `allocated` and `reserved` are byte counts measured by the worker over all microbatches and the optimizer. The parent measures `Trainer.train` wall time after tokenization, excluding program startup. Pooled throughput is 40,960 input tokens per trial divided by elapsed seconds, or 2560 supervised targets per trial divided by elapsed seconds. Paired changes use the ratio of total control time to total treatment time within a round, minus one. The load screen flags a missing device trace or a gap above 1536 MiB between peak device used and peak worker reserved. Those peaks may be asynchronous. This is a sensitivity analysis, not a measurement of any other application’s exact footprint. All completed trials enter the main estimates.

The elapsed timers use `time.perf_counter()`. Epoch timestamps from `time.time()` locate device samples. In [pair 3 with CCE off](raw/peer-benchmark-707off-3.jsonl) on 35b20f3 the interval between warmup 2 and the first measured start was 0.429 s shorter than the warmup's monotonic duration. The verifier initially combined these clocks for all calls. It now checks strict call order, sample order and disjoint measured intervals, and reports any discrepancy following a warmup separately. All 1,160 timed calls remain in the results. [Sensitivity to each pair](crosscheck.md#four-rows-per-bf16-update-at-35b20f3) uses the original recorded durations.

The table comparing the original and #707 off as two dense controls was added after observing device clock variation in the first two rounds. For each trial use samples whose timestamps fall between the start of call 3 and the end of call 12. Report the range of trial medians separately for power and SM clock. A missing trial median leaves that range blank. This check does not apply another exclusion or correct the timing data.

The repeated scalar analysis was specified after the first long-context numerical probes and before timing. It uses all twelve native SFT loss and pre-clip gradient norm pairs in every timing process, including warmups. A split means the recorded scalars differ. For a complete capped run, also compare all twelve pairs with each of the six uncapped traces on the same checkout, switch and layout. No attribution to a particular kernel follows from these traces alone.

The original plan covers the two extreme pack sizes on five paths. Before any pressure trials, the comparison was extended to the original baseline at both extremes and all six paths at the intermediate pack size. These eight additional trials distinguish whether grouping two rows per pack can fit the same limit without a kernel change.

The 6 GiB test sets the native PyTorch allocator fraction on the worker before Trainer initialization. The resulting cap excludes the CUDA context and non-PyTorch allocations. OOM is reported only if the worker catches `torch.cuda.OutOfMemoryError` and records an allocator OOM. These separate calls have no speed claim.

The [adapter interchange check](portability.md) adds a single public save after the last recorded update on three of the pressure runs. Each [reader](port.py) starts a new optimizer, verifies adapter tensor bytes and runs the same fixed greedy and SFT probes. Readback and recovery are distinct from allocator measurement. Only tensor digests, numeric values and input/output hashes are public.

The SFT probes do not emit native rollout metrics. See the [separate GRPO, adapter save/reload and held-out runs](../recheck/README.md) for the original public Trainer diagnostics. The earlier tests reload adapters with a fresh optimizer. No new training trajectory here establishes downstream convergence.
