# Reproducing the dense fallback recheck

This archive keeps [the original comparison](../evidence/README.md) intact. Its `fixed` label refers to the first revision. The new logs use file names to distinguish the two dense fixes. No result from one source revision is attributed to the other.

| Directory | Commit | Role |
|---|---|---|
| base | `25f5fedd01cddbe34651a5da005ee3da4511b691` | Original competition branch and the separate materialized oracle |
| prior | `9c531ff0b36e839816558b63a79876732e9ddcf7` | First patch with a separate maximum and normalizer |
| revised | `46471709393224988d59b121473656d7bcadc0e5` | Bounded complete-row FP32 reduction on the unsharded path |
| pr701 | `5b1d129b984c0b15de91a52948b55071571ac716` | [HGinkgo's #701](https://github.com/inclusionAI/AReno/pull/701), both switch states |
| pr707 | `503e0afb18a58924ba5dbc5990056af4ae367c66` | [diplomatK's #707](https://github.com/inclusionAI/AReno/pull/707), both switch states |

Both measured CCE revisions have the competition commit as their direct parent. [DoubleCore's #657](https://github.com/inclusionAI/AReno/pull/657) targeted `main` when checked on December 25, 2026. Testing that different base or porting a third implementation would change the comparison, so the tables cover only the two same-parent candidates.

## Verify without a GPU

Run from an empty directory. The linked artifact commit in [#737](https://github.com/inclusionAI/AReno/pull/737) identifies the snapshot if the branch moves. Use Python 3.10 or later and preserve LF line endings. The verifier checks both manifests and rebuilds both reports' tables without downloads or PyTorch. Checksums detect changes to archived files. Testing actual execution requires the following rerun.

```bash
git -c core.autocrlf=false clone --depth=4 --branch evidence/logprob-recheck https://github.com/cai-56/AReno.git artifact
python3 -B artifact/recheck/verify.py
python3 -B artifact/recheck/report.py > regenerated.md
diff -u artifact/recheck/tables.md regenerated.md
python3 -B artifact/recheck/report.py --figure > regenerated.svg
diff -u artifact/recheck/sensitivity.svg regenerated.svg
```

## Prepare the sources

All checkouts use the same local weights and Python environment. The candidate revisions are used only by the repeatability, propagation, allocator, mixed arithmetic and compatibility checks. Both patches and the unmodified base are direct ancestors of the new report.

```bash
git -C artifact worktree add --detach ../base 25f5fedd01cddbe34651a5da005ee3da4511b691
git -C artifact worktree add --detach ../prior 9c531ff0b36e839816558b63a79876732e9ddcf7
git -C artifact worktree add --detach ../revised 46471709393224988d59b121473656d7bcadc0e5
candidate() {
    git -C artifact fetch --depth=1 https://github.com/inclusionAI/AReno.git "$2"
    git -C artifact worktree add --detach "../$1" "$2"
}
candidate pr701 5b1d129b984c0b15de91a52948b55071571ac716
candidate pr707 503e0afb18a58924ba5dbc5990056af4ae367c66
export EVIDENCE="$PWD/artifact/evidence"
R="$PWD/artifact/recheck"
export SOURCE="$PWD/artifact"
PYTHONPATH="$EVIDENCE" python3 -B "$R/joint.py" "$SOURCE" --trees-only
```

### CPU checks

The full CPU suite used a separate Linux x86-64 CPU-only environment. The tests include a 16,385-column signed upstream case, a bounded partial block with noncontiguous inputs and a simulated off-shard target. The separate Gloo run uses two local CPU ranks. It makes no multi-GPU claim.

```bash
python3.10 -m venv cpu
(
    source cpu/bin/activate
    python -m pip install -r "$EVIDENCE/requirements-cpu.txt"
    export CUDA_VISIBLE_DEVICES="" ARENO_BUILD_EXT=0 ARENO_CHECK_TOKEN_IDS=1
    export PYTEST_DISABLE_PLUGIN_AUTOLOAD=1 OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 PYTHONHASHSEED=588
    (cd revised && python -m pytest -q tests/ -k cpu -p no:cacheprovider --tb=short)
    PYTHONPATH="$PWD/revised" python "$EVIDENCE/check_shards.py" > gloo.log
    PYTHONPATH="$PWD/revised" python "$R/tails.py" --cpu > cpu-tails.jsonl
)
```

### CUDA checks

The test system is an RTX 5070 Ti Laptop GPU with 12,227 MiB dedicated memory, Ubuntu 22.04 under WSL2, CPython 3.10.12, PyTorch 2.9.1+cu128, Triton 3.5.1 and CUDA toolkit 12.8. The build requires Python headers and a compatible C++ compiler. Choose the CUDA architecture for the local GPU. On WSL expose the CUDA driver to Triton as described in the [original protocol](../evidence/PROTOCOL.md). Native attention is used throughout. FlashAttention is optional here.

```bash
python3.10 -m venv env
source env/bin/activate
python -m pip install -r "$EVIDENCE/requirements.txt"
python -c 'import torch; assert torch.cuda.is_available() and torch.cuda.is_bf16_supported()'
export TORCH_CUDA_ARCH_LIST=12.0 MAX_JOBS=2 CFLAGS=-g0 CXXFLAGS=-g0
for src in base prior revised pr701 pr707; do
    (cd "$src" && python setup.py build_ext --inplace)
done
export CUDA_VISIBLE_DEVICES=0 PYTHONHASHSEED=588 PYTEST_DISABLE_PLUGIN_AUTOLOAD=1
export OMP_NUM_THREADS=4 MKL_NUM_THREADS=4
(cd revised && ARENO_CHECK_TOKEN_IDS=1 python -m pytest -q tests/test_logprobs_cpu.py tests/test_projection_audit_cpu.py -p no:cacheprovider)
(cd revised && python -m areno.cli.main check)
export OUT="$PWD/results" IDLE_SECONDS=10
bash "$R/run.sh" head
```

CUDA source trees were identical, so the archived runs shared one compiled extension. The Python import tree, temporary gradient snapshots, process sockets and source trees used a private memory-backed filesystem. Large shared libraries, the model and logs stayed on disk. A normal POSIX filesystem also works. Use an empty output directory for each full run.

### Model and public Trainer

The model is Qwen3-0.6B at revision `09b42cad3d112e832108974449ccb5e8e0f5b5d1`. Reuse a matching copy if available. The checksum file covers all eight files.

```bash
export MODEL="$PWD/model"
mkdir -p "$MODEL"
url=https://www.modelscope.cn/models/Qwen/Qwen3-0.6B/resolve/09b42cad3d112e832108974449ccb5e8e0f5b5d1
while read -r digest file; do
    curl --retry 4 -fL -C - "$url/$file" -o "$MODEL/$file"
done < "$EVIDENCE/model.sha256"
(cd "$MODEL" && sha256sum -c "$EVIDENCE/model.sha256")
bash "$R/run.sh" replay
bash "$R/run.sh" trajectory
bash "$R/run.sh" repeat
# The first timing batch stops on four consecutive failed screens.
bash "$R/run.sh" sft
bash "$R/run.sh" heldout
bash "$R/run.sh" grpo
bash "$R/run.sh" mixed
bash "$R/run.sh" joint
bash "$R/run.sh" propagate
# Only needed if sft stopped because four consecutive blocks failed the screen.
RESUME_AFTER_LOAD=1 bash "$R/run.sh" sft
bash "$R/run.sh" budget
bash "$R/run.sh" single
python -B "$R/report.py" --results "$OUT" > rerun.md
```

The last command reads the new JSONL and monitor files directly, including the unsanitized local GRPO outputs. It prints only numerical summaries. It checks the pinned GPU, input hashes, baseline calibration and tolerances, so a different environment may fail those checks. It leaves the archived results untouched. A rerun still uses the first archive for the six-round CCE comparison and original controls. The CPU controls are separate. [The verifier](verify.py) always uses the published records.

All phases use the same [Trainer configuration and input preparation](../evidence/bench_trainer.py). SFT uses BF16, LoRA rank 8 with alpha 16, one sequence per update and 64 supervised positions. Activation checkpointing is on, optimizer state offload is off, and both TF32 overrides are disabled. The two candidate switches are `ARENO_CCE` for #701 and the runtime `cce` flag for #707. The observer checks which scorer actually ran.

## Reading the evidence

* **Projection.** The original GPU audit compares a linear projection in the input dtype followed by FP32 log-softmax and gather. Standard, high-confidence and dispatcher checks are separate. In [tails.py](tails.py) the winning logit ranges from 14 to 25 and all others are zero. The score and logit gradient use a per-row FP32 or BF16 comparison, including zero and signed upstream weights. The scalar analytic values use double precision. A match to the specified FP32 reference can still differ from that analytic value. Scratch is the additional forward-only PyTorch peak over live BF16 logits at vocabulary 151,936.
* **Frozen head.** [replay.py](../evidence/replay.py) uses the first 1024-token training example. This run reused the original captured hidden states, labels and upstream vector. Without `EXAMPLE`, the driver regenerates them with the original oracle. [ablation.py](ablation.py) changes only the supervised target entries of the logit gradient to the reference values, then projects back to the hidden states. This diagnostic never changes a training update.
* **Repeatability.** [repeat.py](repeat.py) freezes the hidden states and the actual upstream gradients of the first SFT update at 256 and 1024 tokens. Two warmups precede ten calls in one fresh process per path, with no optimizer or sampling in the loop. Input token hashes must match the original runs. The study compares the materialized oracle with each path and separately compares calls within each path. It cannot attribute downstream training differences to a particular kernel operation.
* **Propagation of small changes.** After the frozen-head repeats showed a small run-to-run variation on the pinned #707, [propagate.py](propagate.py) separately evaluates the first SFT update at 256 and 1024 tokens. It checks the same inputs, adapter initialization, head weights, hidden states and upstream values by digest. Two warmups precede ten fresh head calls. For each dX, compute the LoRA vector-Jacobian product through the same retained backbone, then repeat it with the unchanged first dX as a control. There is no intervening optimizer step. The observer verifies that the parameters and accumulated gradients have not changed before letting the original training path make its own update. At 1024 the full materialized gradient digest must match the independent oracle run. This is a post-hoc sensitivity test. It does not establish what caused the original scalar trajectories.
* **Single-value intervention.** After observing different gradients in the propagation check, run the same observer again with `--single`. Start with the first dX of ten fresh calls. For each different (flat index, BF16 value) in the other nine, record the calls supplying that value. Process up to 16 distinct substitutions in order of first occurrence, then increasing index. Keep both the total count and the zero-change case. Hold all other coordinates fixed at the first dX, then at the materialized dX. For each background propagate the first value, alternate, alternate, first, comparing both repeat digests. Compare the first-background substitution to the full dX from its earliest donor by gradient digest. The row index refers to the hidden state predicting the next token. This follow-up tests sensitivity on a specific retained graph. Neither background changes the model weights.
* **Numerical trajectories.** [trajectory.py](trajectory.py) launches independent public Trainer runs on the same 12 examples in the same order. Only the oracle replaces the packed score with a direct FP32 log-softmax and gather. For seeds 588, 589 and 590, the base and prior controls each stop after the first update. The oracle and revised runs train for 12. No parameters or gradients are copied between runs. The instrument saves FP32 main gradients immediately after accumulation, before clipping. This capture is excluded from timing.
* **Per-tensor checks.** Each `paired-oracle` file lists the 392 names once in sorted order. In each corresponding trial, `norms` contains pairs of reference L2 and absolute error L2 in that order. Compare only steps starting at matching adapter digests. Global relative L2 is the square root of the sum of squared error norms divided by the sum of squared reference norms, with the division inside the square root. The additional tensor check requires an error at most 2% of each reference norm, including exact zero for a zero reference. Digest inputs are sorted tensor names followed by their contiguous bytes. The saved adapter uses the original checkpoint digest function.
* **Full updates.** [timings.py](timings.py) uses three cyclic orders at 256 and 1024 and all six orders at 4096. Each fresh process makes two warmups and ten measured updates with seed 588. Timing starts after input preparation. Paired throughput change is control wall time divided by tested wall time minus one, at equal token counts. Pooling sums wall times before dividing. The worker column measures the synchronized training interval. Both patches use the original harness label `fixed`, distinguished by the `prior` and `revised` file names.
* **Sensitivity of the first comparison.** For each context and each CCE candidate, [report.py](report.py) pairs on with off for all six original accepted rounds, keeping both paths on the same commit. It reports the change after pooling equal token counts, the range after omitting one round at a time, and the change for all original first attempts, even those later replaced by the screen. The latter two summaries were added after inspecting the original data. A further post-hoc check reports both allocator peaks and pooled throughput over every complete pair, including every replaced block. Retried rounds have more weight in this last summary. No trial is dropped from the archives.
* **External load.** The idle guard and [memory screen](../evidence/screen.py) are unchanged. The guard waits for ten seconds at or below 1,024 MiB in use and 15% GPU utilization. The screen flags missing samples or a sampled device peak more than 1,536 MiB above the worker's peak reservation in the measured window. A failed screen in the new timing study replaces the complete three-path block, retaining every trial. The original used six-path blocks. Timing never triggers replacement. At 4096 tokens the first four complete blocks in round one failed this screen. We paused timing to run the other diagnostics. The optional second batch allows up to four more attempts per block. Before starting each attempt after the fourth, the GPU must meet the same idle thresholds for 120 consecutive seconds, in addition to the ordinary per-process guard. The driver reads the saved blocks, checks their reasons for exclusion and skips complete trials. Keep the same output directory when resuming. One GPU status query timed out during the idle check before the first additional held-out seed. That attempt launched no training steps. The diagnostic phases then restarted from the same sources.
* **Reload and diagnostics.** At 1024 tokens round one includes adapter save, reload, greedy comparison, held-out scoring and another update with a fresh optimizer. Two more seeds repeat this for the revised path. The three ordinary 1024-token runs are also a cross-check on the capture harness. Match their step inputs, compare all training loss and gradient norm scalars, and compare the final saved adapter to both the captured run and the independent oracle. This check was added after the first captured trajectory and before running the timing trials. Separate GRPO diagnostics retain the native TensorBoard tags `train/logp_abs_diff_mean` and `rollout/rewards_mean` on four seeds. The SFT loss is the primary training comparison.
* **Secondary GRPO diagnostic.** The original addition task reached a ceiling on the last four updates. [mixed.py](mixed.py) fixes three repetitions of four question types before the supplemental CUDA runs. Each group contains addition with carries, subtraction with borrowing, and two multiplication tasks. Every prefix is still 48 tokens. The generated JSONL has SHA-256 `2f8698eacdafca54872326b4705fc1fc925b036a1ee054999faa0f6f4551c2a5`. Only this input file changes. The two files that run the original benchmark are copied byte for byte into a temporary directory. All four paths use seeds 588–591, the same balanced order, four completions per prompt, temperature 1.1, at most eight new tokens and the same first-integer binary reward. Keep both diagnostics. A handful of arithmetic groups cannot establish general training quality.
* **Allocator budget.** [budget.py](budget.py) configures the worker's [PyTorch caching allocator](https://docs.pytorch.org/docs/2.9/generated/torch.cuda.memory.set_per_process_memory_fraction.html) before model construction. The 6 GiB budget was chosen between the previously measured off and on peaks. Each fresh process attempts 12 updates at 4096 tokens. A failure counts only when the worker catches `torch.cuda.OutOfMemoryError`. This controlled capacity test does not measure speed, non-PyTorch allocations or actual operation on a 6 GB device.

### Can a candidate and this fallback ship together?

[joint.py](joint.py) checks each pinned candidate **separately** with the six-file change. Using a temporary Git index and object directory, it applies the diff from the competition base to the revised patch. It checks both tree IDs against independent Git merges in both orders. Neither candidate's CCE implementation, Trainer, model or switch changes. The two candidates are never combined with each other.

| Temporary combination | Git tree | Extra tests run with both regression files |
|---|---|---|
| #701 plus this patch | `70187c180f23f86f6ac2d7a7a59e988a8b3e2596` | `test_cce_gpu.py`, `test_cce_dispatch_cpu.py`, `test_qwen3_checkpoint_cpu.py` |
| #707 plus this patch | `66f53d51750c9bd0be7edcce3150e5e9f97377cc` | `test_cce.py`, `test_cce_cpu.py` |

After running each focused suite, the original capture and comparison scripts measure a single 1024-token SFT step at seed 588 against an independent materialized run on the original base. Both switch states use a fresh process. The on paths are controls for unintended changes. Their values may differ between runs. The temporary combinations are for compatibility checks only. All speed and capacity numbers for the CCE implementations use their original revisions.

### Are the same tokens being scored across policies?

[The original harness](../evidence/bench_trainer.py) hashes the ordered lists of all prompt and sampled response tokens in each batch. As a post-hoc check, compare the hashes on the same seed and update, including the first update before any optimizer step. For matching first batches, the table gives the largest absolute gap between the native metrics from each run. Later matches do not guarantee identical weights. No token match is required for the reported native means, which keep every measured update.

## Published records

The [numeric logs](raw/) and [check counts](checks.json) omit weights, free-form model output, private locations, calendar timestamps, console logs and unrelated event tags. Raw training step measurements, the input hashes and the two diagnostic series are preserved. As in the [first release](../evidence/PROTOCOL.md#published-records), timestamps use seconds from one common origin, monitor samples cover the measured window, and GRPO retains the first decimal integer used to score each completion. Per-step gradients are reduced to comparison norms and hashes. Recompute those from the public model and training data with the trajectory command.
