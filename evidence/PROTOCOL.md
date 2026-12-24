# Reproducing the #588 comparison

All four source trees run in separate Python processes with the same interpreter and the same local model. The public patch contains no candidate code. The two existing implementations remain the work of [HGinkgo (#701)](https://github.com/inclusionAI/AReno/pull/701) and [diplomatK (#707)](https://github.com/inclusionAI/AReno/pull/707).

## Inputs

| Name | Revision | Selection |
|---|---|---|
| base | `25f5fedd01cddbe34651a5da005ee3da4511b691` | Original packed scorer on oss-camp2026 |
| fixed | `9c531ff0b36e839816558b63a79876732e9ddcf7` | Same packed scorer with the residual fix |
| 701off, 701 | `5b1d129b984c0b15de91a52948b55071571ac716` | `ARENO_CCE=0`, then `1` |
| 707off, 707 | `503e0afb18a58924ba5dbc5990056af4ae367c66` | Runtime `cce=False`, then `True` |
| oracle | Same as base | Only the untimed calibration replaces the scorer with FP32 log-softmax and gather |

Both candidate commits have the original base as their only parent. The off/on names describe the switch states. Actual order varies by round. The original and fixed dense paths are kept separate throughout.

The offline verifier needs only Python 3.10 or later. Keep the checked-in LF line endings for the byte-level checksums. It checks SHA-256 hashes, rebuilds the inputs and figures, recomputes the reported gradient gates, checks reward labels and verifies the tables. To rerun the measurements, use Linux, Python 3.10, a CUDA 12.8 development toolkit, matching Python development headers and one BF16-capable NVIDIA GPU. The tested machine ran Ubuntu 22.04.5 under WSL2, driver 621.40, an RTX 5070 Ti Laptop GPU (SM 120, 12,227 MiB), Python 3.10.12, PyTorch 2.9.1+cu128 and Triton 3.5.1. See the pinned CUDA environment in [requirements.txt](requirements.txt). The Linux x86-64 wheel for torch 2.9.1 supplies the exact NVIDIA library pins through its dependency metadata. Start in an empty directory. Use the artifact commit linked from the PR if the branch has moved.

```bash
git -c core.autocrlf=false clone --depth=2 --branch evidence/cce-comparison https://github.com/cai-56/AReno.git artifact
cp -R artifact/evidence .
python3 -B evidence/verify.py
python3 evidence/summarize.py evidence/raw > regenerated.md
diff -u evidence/tables.md regenerated.md
python3 evidence/screen.py evidence/raw > screened.jsonl
python3 evidence/sensitivity.py evidence/raw > sensitivity.md
diff -u evidence/sensitivity.md sensitivity.md

# Retrieve the exact sources, independently of later changes to PR heads.
git -C artifact worktree add --detach ../fixed 9c531ff0b36e839816558b63a79876732e9ddcf7
checkout() {
    git -C artifact fetch --depth=1 https://github.com/inclusionAI/AReno.git "$2"
    git -C artifact worktree add --detach "../$1" "$2"
}
checkout base 25f5fedd01cddbe34651a5da005ee3da4511b691
checkout pr701 5b1d129b984c0b15de91a52948b55071571ac716
checkout pr707 503e0afb18a58924ba5dbc5990056af4ae367c66

python3.10 -m venv venv
source venv/bin/activate
python -m pip install -r evidence/requirements.txt
python -c 'import torch, triton; print(torch.__version__, torch.version.cuda, triton.__version__); assert torch.cuda.is_bf16_supported()'
export MAX_JOBS=2 TORCH_CUDA_ARCH_LIST=12.0  # set to the local GPU architecture
export CFLAGS=-g0 CXXFLAGS=-g0
for src in base fixed pr701 pr707; do
    (cd "$src" && python setup.py build_ext --inplace)
done

mkdir -p model
url=https://www.modelscope.cn/models/Qwen/Qwen3-0.6B/resolve/09b42cad3d112e832108974449ccb5e8e0f5b5d1
while read -r digest file; do
    curl --retry 4 -fL -C - "$url/$file" -o "model/$file"
done < evidence/model.sha256
(cd model && sha256sum -c ../evidence/model.sha256)
python evidence/weights.py model/model.safetensors
```

The two BF16 weight ranges in the checkpoint each contain 311,164,928 bytes (296.75 MiB). [weights.py](weights.py) verifies byte equality independently of any loader. The worker records whether the runtime storage is actually shared.

The source directories are selected with `PYTHONPATH`, so no editable installs compete. The benchmark used one in-place extension build for all four checkouts after verifying byte-identical `areno/accel/csrc` sources. Building each copy separately as above works with a normal CUDA development installation. On WSL, make the CUDA driver visible to Triton, e.g. `export TRITON_LIBCUDA_PATH=/usr/lib/wsl/lib`. Use a POSIX temporary directory for Unix sockets. For this run the Python import tree, AReno sources and process scratch files were staged on a private memory-backed filesystem. Large shared libraries, the model, logs and training data stayed on disk. Ordinary Linux filesystems can be used directly. This setup does not offload training tensors or optimizer state.

## Commands

The quick checks below do not need a model. The shell driver expects the layout above and writes new results to an empty directory. Use a different output directory to repeat a run.

```bash
export OUT="$PWD/results"
export CUDA_VISIBLE_DEVICES=0 PYTHONHASHSEED=588 PYTEST_DISABLE_PLUGIN_AUTOLOAD=1
export OMP_NUM_THREADS=4 MKL_NUM_THREADS=4
export NVIDIA_TF32_OVERRIDE=0 TORCH_ALLOW_TF32_CUBLAS_OVERRIDE=0
mkdir -p "$OUT"
(cd fixed && python -m areno.cli.main check)
(cd fixed && ARENO_CHECK_TOKEN_IDS=1 python -m pytest -q tests/test_logprobs_cpu.py tests/test_projection_audit_cpu.py -p no:cacheprovider)
(cd pr701 && python -m pytest -q tests/test_cce_gpu.py tests/test_cce_dispatch_cpu.py tests/test_qwen3_checkpoint_cpu.py -p no:cacheprovider)
(cd pr707 && python -m pytest -q tests/test_cce.py tests/test_cce_cpu.py -p no:cacheprovider)
PYTHONPATH="$PWD/pr707" python evidence/repro707.py > "$OUT/repro707.jsonl"
bash evidence/record.sh head
python evidence/summarize.py "$OUT" head
```

For separate CPU CI checks use a CPU-only PyTorch installation in a second virtual environment. The frozen CPU dependencies in [requirements-cpu.txt](requirements-cpu.txt) target x86-64 Linux and CPython 3.10. The working tree supplies AReno itself. The two-rank check runs Gloo over loopback and uses a temporary file store. It only exercises the native fallback.

```bash
python3.10 -m venv cpu
(
  source cpu/bin/activate
  python -m pip install -r evidence/requirements-cpu.txt
  export CUDA_VISIBLE_DEVICES="" ARENO_BUILD_EXT=0 ARENO_CHECK_TOKEN_IDS=1
  (cd fixed && python -m pytest -q tests/ -k cpu -rs -p no:cacheprovider --tb=short)
  PYTHONPATH="$PWD/fixed" python evidence/check_shards.py > shard-check.log
  sed -n 's/^AUDIT //p' shard-check.log > "$OUT/shards.jsonl"
)
```

A nonzero exit from an individual scorer audit indicates a failed check. The driver keeps all rows for comparison, requires complete output from every path and checks the fixed scorer. The report lists the failures explicitly. The driver writes local stderr files for diagnosis. Published pass counts use the structured records.

```bash
# With the model present, a short update / save / reload / update check
bash evidence/record.sh smoke base
python evidence/weights.py model/model.safetensors > "$OUT/weights.jsonl"
# Untimed first-update comparison and frozen-head replay
bash evidence/record.sh calibrate
python evidence/summarize.py "$OUT" calibrate
# First complete SFT round, then the remaining counterbalanced rounds
export IDLE_SECONDS=10
python evidence/matrix.py sft --rounds 1
python evidence/summarize.py "$OUT" sft --rounds 1
python evidence/matrix.py sft --rounds 2 3 4 5 6
python evidence/screen.py "$OUT" > screening.jsonl
python evidence/matrix.py heldout
python evidence/matrix.py grpo
python evidence/summarize.py "$OUT" > measured.md
python evidence/sensitivity.py "$OUT" > sensitivity.md
python evidence/figures.py "$OUT" plots
```

After validation, the temporary calibration directory contains seven 20 MB gradient captures and a 2 MB replay input. Keep the input if rerunning the replay separately. The JSONL summaries are sufficient for rebuilding the report.

### Published records

The archive includes every trial, warmup, measured step, numerical result and measured-window monitor sample. Trainer records come from the lines prefixed with `AUDIT ` on stdout. The `inputs` hash covers all token IDs in that batch. The original numeric measurements, per-step elapsed times and the two native TensorBoard series are preserved. There is no interpolation or timing filter.

For privacy, `start_time` and the monitor field `time` use seconds from a common origin with no calendar dates. This preserves order and window boundaries. The published `completions` field retains only the initial decimal integer used by the reward function, or an empty string when there is no match. The offline check compares these integers with the generated answers. The archive omits the list of unrelated scalar names, process CPU counters, free-form output and machine logs. [Test counts](checks.json) are extracted from the local test summaries. No model weights, private paths or checkpoints are needed to regenerate the tables.

`IDLE_SECONDS=10` waits for at most 1024 MiB in use and at most 15% GPU utilization for ten seconds before starting each process. This is a local guard for this laptop. Leave it unset when running on a dedicated device with a different idle footprint. [screen.py](screen.py) checks the ten-step interval, including gaps between updates, for sampled device memory more than 1536 MiB above that trial’s highest PyTorch reservation. The margin accommodates driver allocations, the CUDA context and other device users. The machine has dedicated GPU memory. A large unexplained gap or missing samples flags the trial. The screen does not use timing, throughput, error or reward to select trials. It cannot rule out all interference.

If a trial is flagged, repeat **all six paths** for its context and round in their original order in a fresh output directory. For example, `OUT="$PWD/repeat-1" python evidence/matrix.py sft --rounds 1 --contexts 256`. Use the first complete unflagged block. Archive each replaced block with an `excluded-N-` prefix in front of every original file name, where N is its attempt number. Keep the accepted block under the standard names. Running `screen.py` on the archive verifies that each excluded block contains all six paths and at least one flag. Only standard names enter the primary summary. The [offline verifier](verify.py) checks attempt numbers, original process order within each block, non-overlapping update windows, input digests, storage sharing and step counters for all SFT attempts.

### Which records are primary?

The initial isolated output-head run used development checkouts before the final commit. Its measurements are retained under `raw/pilot-*`, together with the first Qwen3 head replay from calibration. The final isolated measurement used fresh source archives of all four pinned revisions and the same captured Qwen3 input. The device had to meet the idle condition for 45 seconds before that final suite. The final suite supplies the primary head results by design. [Both sets of timings and pass counts](tables.md#initial-and-final-output-head-runs) are provided. Each SFT and GRPO measurement used source archives of the pinned revisions. The full CPU regression ran on a clean clone of the patch.

The run scheduler resumed twice after interruptions. In both cases the incomplete process had emitted no training steps. It restarted at the same position in the planned order and retained every completed trial. The [first interruption](raw/interrupted1-707off-4096-2.monitor) preceded model loading for 707off at 4096 tokens in round 2. The [second interruption](raw/interrupted2-fixed-1024-3.monitor) split the third 1024-token attempt in round 3, which was already flagged by the memory screen. Its [header](raw/interrupted2-fixed-1024-3.jsonl) was the only training output. These two short monitoring files end before the first update and are separate from the measured windows. Persistently occupied blocks could be deferred until later rounds had run, with the same trial order and screen. GPU clocks and power were not locked. An earlier package-cache cleanup also overlapped part of round 1 at 4096 tokens. That round remains in the tables. The screen looks only at sampled memory and cannot detect all CPU, power or frequency changes. The [additional analysis](sensitivity.md) keeps all individual timings, compares reductions and shows how the conclusion varies when any one complete round is omitted.

## What each comparison measures

1. **Linear head.** Project at the input dtype, normalize the materialized logits in FP32 and gather the target columns. Compare a masked mean loss, all selected log probabilities and an arbitrary signed vector–Jacobian product. A tied embedding lookup adds a second path to the weight leaf. Frozen heads, head-only gradients, zero masks, non-contiguous tensors and odd dimensions are separate cases. FP32 uses `atol=rtol=1e-5` and relative L2 ≤ 1e-4 on each gradient. BF16 uses 1e-2 and 2%. A zero reference norm demands exact zeros. Relative errors are ratios of norms.
2. **Storage.** For 4096 × 1024 inputs and 32768 or 65536 vocabulary entries, warm twice and time ten synchronized forward/backward calls. Release cached blocks once after warmup. Record peak allocated/reserved bytes, plus peak allocated minus live input storage. For tiled scorers the last quantity must be below both the reference and a single dense logits buffer in the input dtype. Independently, [shapes.py](shapes.py) traces ATen output shapes on an untimed run including first invocation. It counts views and uses a dense positive control. These checks do not observe arbitrary allocations inside an external kernel.
3. **Common shifts.** Use one hidden unit with value 1 and head rows `[s−32] × 127, s−gap, s`, targeting the last row. All logits are exactly representable at both dtypes. For each gap in 4, 6, …, 16, changing the common offset among 0, 4, 8, 16, 32, 64 leaves the mathematical answer unchanged. With `r = exp(−gap) + 127 exp(−32)`, the log probability is `−log1p(r)` and the target derivative is `r/(1+r)`. [sweep.py](sweep.py) records both the requested materialized comparison and an independent scalar FP64 calculation. This separates defects in a path from rounding in the reference itself.
4. **Real gradients.** On a single 1024-token SFT update, capture all FP32 LoRA gradients after accumulation, before clipping, along with all selected scores. Use the same seed, input and model in each process. [compare_gradients.py](compare_gradients.py) reduces the squared errors and squared reference norms over all trainable elements before taking their ratio and square root. It reports the worst nonzero parameter and every tensor above 2% separately. The global result uses a single concatenated gradient norm. A global pass can coexist with individual tensors outside the threshold. [sensitivity.py](sensitivity.py) derives the worst tensor's absolute error by multiplying its saved relative error and reference norm. It independently checks the capture's input, loss and pre-clip norm against the first step of each timing round. The per-parameter capture is deliberately kept outside the timing loop, so the scalar cross-check cannot establish bitwise tensor identity. The oracle also exports the actual hidden states and upstream vector, after checking the frozen head against the original model file. [replay.py](replay.py) runs each packed scorer with these same inputs. A separate backward pass records dX errors for all 64 supervised positions. For dense paths it also observes the gradient at each target logit and counts how many nonzero reference values became exactly zero. Tiled paths do not expose that tensor. A second untimed case changes only the row layout and upstream weights to check singleton rows, sequence tails and signed gradients independently of the model.
5. **Full updates.** Invoke `Trainer.train` on a ready batch. The parent timer includes communication, autograd, optimizer and metric handling. It excludes data construction, rollout and checkpoint I/O. A worker hook synchronizes CUDA before and after all training work, resets peak counters, verifies one call to the expected scorer and checks the optimizer stepped. The separate worker timer covers this synchronized interval. It also compares the actual embedding and head storage pointers. Capture hooks and the oracle are disabled for timed runs. Allocated bytes are live tensor memory. Reserved bytes also include allocator cache and can reflect earlier work. The process tree RSS and sampled device readings provide context and must be interpreted separately.

## Training setup

Use Qwen3-0.6B in BF16 on one discrete GPU, TP=DP=1, native attention, activation checkpointing, eager decode, no model compilation, optimizer offload or quantization. The LoRA adapter uses rank 8, alpha 16, no dropout and the default Qwen3 dense targets (q, k, v, o, gate, up, down). The learning rate is constant at 1e-4, betas are (0.9, 0.95), weight decay is zero and gradient clipping uses norm 1.0. The BF16 output weight is frozen. PyTorch FP32 matmul uses the highest precision. The candidate Triton code retains its own precision settings.

- **SFT** uses seed 588 and one sequence per update. The first 64 response tokens follow the last `context − 64` prompt tokens, for total lengths of 256, 1024 and 4096. Input throughput counts all tokens. Target throughput counts the 64 supervised tokens. [data.py](data.py) generates the included arithmetic examples deterministically. [matrix.py](matrix.py) rotates six paths through a balanced order, with every ordered pair appearing once in consecutive positions at each length. Context order reverses every round. Each trial starts a fresh trainer. Timing uses ten updates after two warmups. Paired throughput is computed from total tokens divided by total elapsed time **within** each trial, before comparing arms within a round. Tables give the median and full range of those ratios, along with the number of rounds won. A separate sensitivity column uses the median step time in each trial to expose the effect of unusually slow steps. Both reductions retain all ten updates.
- **Save and reload** uses the public LoRA adapter checkpoint. Compare tensor-content digests before training, after training, after reload and after another update. Compare greedy tokens and log probabilities before and after loading in a fresh trainer. Optimizer state and counters restart. The first new loss is evaluated before that update on eight held-out 256-token rows, each with 64 targets. Paired runs at training context 1024 use seeds 588, 589 and 590, with the first seed reused from SFT round one. These short tests check numerical consistency. They cannot establish general model quality.
- **GRPO** uses four seeds (588–591). Each update uses one 48-token prompt, four responses sampled with temperature 1.1 and a limit of eight new tokens each, normal EOS handling and a binary reward for the correct first integer. The sampling seed is the run seed plus the zero-based step index. A group with identical rewards can have zero gradient. These steps remain in the reported series. The group advantages and GRPO loss are native AReno functions. SFT has no sampled rollout, so native `train/logp_abs_diff_mean` is reported only from this diagnostic. No surrogate metric is computed. Reward curves and the final four updates give context for these very short runs.
