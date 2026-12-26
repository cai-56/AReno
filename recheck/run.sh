#!/usr/bin/env bash
# Run one supplemental phase. Start in the parent of the source checkouts.
set -euo pipefail
R=$(cd "$(dirname "$0")" && pwd)
E=${EVIDENCE:-"$R/../evidence"}
export OUT=${OUT:-"$PWD/results"} MODEL=${MODEL:-"$PWD/model"}
export CUDA_VISIBLE_DEVICES=0 PYTHONHASHSEED=588 OMP_NUM_THREADS=4 MKL_NUM_THREADS=4
export TOKENIZERS_PARALLELISM=false HF_HUB_OFFLINE=1 NCCL_P2P_DISABLE=1 NCCL_IB_DISABLE=1
export TORCH_ALLOW_TF32_CUBLAS_OVERRIDE=0 NVIDIA_TF32_OVERRIDE=0
export PYTHONPATH="$E"
unset ARENO_CHECK_TOKEN_IDS
mkdir -p "$OUT"
case "$1" in
    head)
        python -c 'from matrix import wait_for_device; wait_for_device()'
        export PYTHONPATH="$PWD/revised:$PWD/revised/scripts"
        python -u revised/scripts/audit_projection.py > "$OUT/head-revised.jsonl"
        python -u "$E/sweep.py" > "$OUT/sweep-revised.jsonl"
        python -u "$E/shapes.py" > "$OUT/shapes-revised.jsonl"
        for name in base prior revised; do
            PYTHONPATH="$PWD/$name" python "$R/tails.py" > "$OUT/tails-$name.jsonl"
            PYTHONPATH="$PWD/$name" python "$R/tails.py" --workspace > "$OUT/workspace-$name.jsonl"
        done
        wc -l "$OUT/head-revised.jsonl" "$OUT/sweep-revised.jsonl" "$OUT/shapes-revised.jsonl" "$OUT"/tails-*.jsonl
        ;;
    replay)
        python -c 'from matrix import wait_for_device; wait_for_device()'
        # Reuse the exact original frozen-head input when available.
        if [[ -z "${EXAMPLE:-}" ]]; then
            mkdir -p "$OUT/calibration"
            bash "$E/record.sh" step oracle oracle-replay --capture "$OUT/calibration/oracle.safetensors" --steps 1 --context 1024
            EXAMPLE="$OUT/calibration/replay/input.safetensors"
        fi
        PYTHONPATH="$PWD/revised:$PWD/revised/scripts" python -u "$E/replay.py" fixed "$EXAMPLE" "$MODEL" > "$OUT/replay-revised.jsonl"
        for name in prior revised; do
            PYTHONPATH="$PWD/$name" python -u "$R/ablation.py" "$EXAMPLE" "$MODEL" > "$OUT/ablation-$name.jsonl"
            cat "$OUT/ablation-$name.jsonl"
        done
        wc -l "$OUT/replay-revised.jsonl"
        ;;
    propagate|single)
        args=()
        if [[ "$1" = single ]]; then args+=(--single); fi
        for n in 256 1024; do
            python -c 'from matrix import wait_for_device; wait_for_device()'
            tag="$OUT/$1-$n"
            test ! -e "$tag.jsonl" && test ! -e "$tag.txt" || exit 1
            PYTHONPATH="$PWD/pr707:$E" python -u "$R/propagate.py" "$n" "${args[@]}" > "$tag.txt" 2>&1 || { tail -30 "$tag.txt"; exit 1; }
            sed -n 's/^AUDIT //p' "$tag.txt" > "$tag.jsonl"
            if [[ "$1" = single ]]; then
                test "$(wc -l < "$tag.jsonl")" -ge 2
            else
                test "$(wc -l < "$tag.jsonl")" -eq 11
            fi
            echo "Gradient propagation check ($1) finished for $n"
        done
        ;;
    joint)
        python -u "$R/joint.py" "${SOURCE:?Set SOURCE to the local artifact checkout}"
        ;;
    mixed)
        python -u "$R/mixed.py"
        ;;
    repeat)
        python -u "$R/repeat.py"
        ;;
    trajectory|budget)
        python -u "$R/probes.py" "$1"
        ;;
    sft|heldout|grpo)
        python -u "$R/timings.py" "$1"
        ;;
    *)
        echo "Use head, replay, repeat, trajectory, sft, heldout, grpo, mixed, propagate, single, joint or budget" >&2
        exit 1
esac
