#!/usr/bin/env bash
# Parent directory contains base, fixed, pr701 and pr707 checkouts and the model.
set -eu
root=$(pwd)
work=$(cd "$(dirname "$0")" && pwd)
export CUDA_VISIBLE_DEVICES=0 PYTHONHASHSEED=588 OMP_NUM_THREADS=4 MKL_NUM_THREADS=4
export TOKENIZERS_PARALLELISM=false HF_HUB_OFFLINE=1
export NCCL_P2P_DISABLE=1 NCCL_IB_DISABLE=1
export TORCH_ALLOW_TF32_CUBLAS_OVERRIDE=0 NVIDIA_TF32_OVERRIDE=0
out=${OUT:-"$work/results"}
mkdir -p "$out"
fixed=${FIXED:-"$root/fixed"}
model=${MODEL:-"$root/model"}
select_source() {
    case "$1" in
        base|oracle) src="$root/base";;
        fixed) src="$fixed";;
        701|701off) src="$root/pr701";;
        707|707off) src="$root/pr707";;
        *) return 1;;
    esac
    export PYTHONPATH="$src"
}
run_training() {
    name="$1"
    tag="$2"
    shift 2
    select_source "$name"
    echo "Running $tag"
    python -u "$work/bench_trainer.py" --path "$name" --model "$model" --logdir "$out/events/$tag" "$@" > "$out/$tag.txt" 2>&1 || { tail -60 "$out/$tag.txt"; exit 1; }
    sed -n 's/^AUDIT //p' "$out/$tag.txt" > "$out/$tag.jsonl"
    test -s "$out/$tag.jsonl"
}
case "$1" in
    head)
        for name in base fixed 701 707; do
            select_source "$name"
            opts=()
            case "$name" in
                701) opts=(--tiled areno.accel.cce:linear_selected_logprobs);;
                707) opts=(--tiled areno.accel.cce:cut_logprobs);;
            esac
            echo "Head $name"
            PYTHONPATH="$src:$fixed/scripts" python -u "$work/shapes.py" "${opts[@]}" > "$out/shapes-$name.jsonl"
            rc=0
            PYTHONPATH="$src:$fixed/scripts" python -u "$work/sweep.py" "${opts[@]}" > "$out/sweep-$name.jsonl" 2>"$out/sweep-$name.stderr" || rc=$?
            echo "sweep $name: exit $rc"
            test "$(wc -l < "$out/sweep-$name.jsonl")" -eq 84 || { tail -60 "$out/sweep-$name.stderr"; exit 1; }
            if [ "$name" = fixed ]; then test "$rc" -eq 0; fi
            rc=0
            python -u "$fixed/scripts/audit_projection.py" "${opts[@]}" > "$out/head-$name.jsonl" 2>"$out/head-$name.stderr" || rc=$?
            echo "$name: exit $rc"
            test "$(wc -l < "$out/head-$name.jsonl")" -eq 19 || { tail -60 "$out/head-$name.stderr"; exit 1; }
            if [ "$name" = fixed ]; then test "$rc" -eq 0; fi
        done;;
    calibrate)
        folder=$(mktemp -d "$out/calibration-XXXXXX")
        for name in oracle base fixed 701 707 701off 707off; do
            run_training "$name" "check-$name" --capture "$folder/$name.safetensors" --steps 1 --context 1024
        done
        python "$work/compare_gradients.py" "$folder" > "$out/calibration.jsonl"
        cat "$out/calibration.jsonl"
        bash "$work/record.sh" replay "$folder/replay/input.safetensors";;
    replay)
        for name in base fixed 701 707; do
            select_source "$name"
            PYTHONPATH="$src:$fixed/scripts" python -u "$work/replay.py" "$name" "$2" "$model" > "$out/replay-$name.jsonl"
            cat "$out/replay-$name.jsonl"
        done;;
    smoke)
        run_training "$2" "smoke-$2" --steps 2 --context 256 --resume;;
    step)
        shift
        run_training "$@";;
    *)
        echo "Expected head, calibrate, replay, smoke or step"; exit 2;;
esac
