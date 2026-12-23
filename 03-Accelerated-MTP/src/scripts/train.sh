#!/usr/bin/env bash
# Default 3B-token single-GPU recipe, initialized from scratch. Pass --resume PATH to continue a checkpoint.
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/.."
python_bin="${PYTHON:-$PWD/.venv/bin/python}"
out_dir="${OUT_DIR:-runs/baseline_3b}"
data_dir="${DATA_DIR:-data/ultrafineweb_3b}"
gpu_id="${GPU_ID:-0}"
stage1_tokens="${STAGE1_TOKENS:-2100000000}"
decay_tokens="${DECAY_TOKENS:-900000000}"
mix_start_tokens="${MIX_START_TOKENS:-1500000000}"
warmup_tokens="${WARMUP_TOKENS:-10000000}"
export OMP_NUM_THREADS="${OMP_NUM_THREADS:-4}"
export TORCHINDUCTOR_COMPILE_THREADS="${TORCHINDUCTOR_COMPILE_THREADS:-4}"
export PYTHONUNBUFFERED=1

mkdir -p "$out_dir"
exec 9>"$out_dir/job.lock"
flock -n 9 || { echo "A job already owns $out_dir" >&2; exit 1; }
resume=0
track=0
branch=0
stop=0
lr=6e-4
matrix_lr=8e-4
original=("$@")
while (( $# )); do
  case "$1" in
    --track-c) track=1 ;;
    --normuon|--short-dense|--range-scaled-mlp) ;;
    --future-supervision|--dense-endpoint|--accelerator|--joint-study)
      key="$1"; shift; value="${1:?missing option value}"
      case "$key:$value" in
        --joint-study:double|--joint-study:extend|--joint-study:cool72) lr=0.0012; matrix_lr=0.0016 ;;
        --joint-study:control|--dense-endpoint:5500|--future-supervision:candidate|--future-supervision:control|--dense-endpoint:8750|--dense-endpoint:9250|--accelerator:phased|--accelerator:continuous|--accelerator:fp16) ;;
        --dense-endpoint:*) [[ "$value" =~ ^[1-9][0-9]{3,4}$ ]] && (( value >= 9250 && value <= 12500 && value % 250 == 0 )) || exit 2 ;;
        *) echo "Unsupported study option $key $value" >&2; exit 2 ;;
      esac ;;
    --resume|--branch-from|--stop-after-update|--resume=*|--branch-from=*|--stop-after-update=*)
      key="${1%%=*}"
      if [[ "$1" == *=* ]]; then value="${1#*=}"; else shift; value="${1:?missing option value}"; fi
      case "$key" in
        --stop-after-update) [[ "$value" =~ ^[1-9][0-9]*$ ]] || exit 2; stop=1 ;;
        *) [[ -f "$value" ]] || { echo "Checkpoint not found: $value" >&2; exit 1; }
           if [[ "$key" == --resume ]]; then resume=1; else branch=1; fi ;;
      esac ;;
    *) echo "Unsupported launcher option: $1" >&2; exit 2 ;;
  esac
  shift
done
set -- "${original[@]}"
if (( (resume && branch) || (branch && ! track) )); then
  echo "Use --track-c for a branch; choose one checkpoint input." >&2; exit 2
fi
if (( ! resume )) && [[ -e "$out_dir/metrics.jsonl" || -e "$out_dir/latest.pt" || -e "$out_dir/run_id" ]]; then
  echo "Output directory already contains training. Use OUT_DIR for a fresh run or --resume PATH." >&2
  exit 1
fi
if (( track && resume )) && [[ ! -s "$out_dir/run_id" ]]; then
  echo "Recovery requires the original Track C run directory and measurements." >&2; exit 1
fi
if (( ! track )) && [[ -e "$out_dir/run_id" ]]; then
  echo "Use --track-c for this instrumented run." >&2; exit 1
fi
trap 'code=$?; if (( code != 0 )); then printf "failed (exit %s)\n" "$code" >"$out_dir/status"; fi' EXIT

for reference in baselines/validation/val_l2.bin baselines/validation/tokenizer.json; do
  [[ -f "$reference" ]] || { echo "Missing frozen course reference: $reference" >&2; exit 1; }
done
if [[ ! -f "$data_dir/metadata.json" ]]; then
  if (( track )); then echo "Prepare and freeze the corpus before a Track C launch." >&2; exit 1; fi
  printf '%s\n' preparing_data >"$out_dir/status"
  prepare_args=(--out-dir "$data_dir"
    --stage1-tokens "$stage1_tokens" --decay-tokens "$decay_tokens"
    --mix-start-tokens "$mix_start_tokens" --val-tokens 5000000
    --validation-reference baselines/validation/val_l2.bin
    --tokenizer-json baselines/validation/tokenizer.json)
  "$python_bin" -u prepare_data.py "${prepare_args[@]}" \
    2>&1 | tee -a "$out_dir/prepare.log"
fi
printf '%s\n' validating_data >"$out_dir/status"
CUDA_VISIBLE_DEVICES="" "$python_bin" -u train.py --data-dir "$data_dir" --validate-data-only \
  2>&1 | tee -a "$out_dir/prepare.log"
prefix=()
if (( track )); then
  "$python_bin" scripts/track_c_launch.py verify "$data_dir"
  prefix=("$python_bin" scripts/track_c_launch.py launch "$data_dir" --out "$out_dir" --)
fi
gpu_uuid="$(nvidia-smi -i "$gpu_id" --query-gpu=uuid --format=csv,noheader)"
export CUDA_VISIBLE_DEVICES="$gpu_uuid"
printf '%s\n' waiting_for_gpu >"$out_dir/status"
while true; do
  active_pids="$(nvidia-smi -i "$gpu_id" --query-compute-apps=pid --format=csv,noheader)"
  [[ -n "$active_pids" ]] || break
  echo "$(date -Is) Waiting for GPU $gpu_id" >>"$out_dir/job.log"
  sleep 60
done
printf '%s\n' training >"$out_dir/status"
"${prefix[@]}" "$python_bin" -u train.py --data-dir "$data_dir" --out-dir "$out_dir" \
  --stage1-tokens "$stage1_tokens" --decay-tokens "$decay_tokens" \
  --mix-start-tokens "$mix_start_tokens" \
  --micro-batch 20 --grad-accum 4 --seq-len 2048 \
  --lr "$lr" --muon-lr "$matrix_lr" --warmup-tokens "$warmup_tokens" \
  --attn flash --loss-backend liger --dtype bf16 \
  --sampled-softmax pr360 --full-softmax-at-decay \
  --compile --compile-mode max-autotune-no-cudagraphs \
  --log-interval 10 --eval-interval 250 --eval-sequences 128 --save-interval 1000 --seed 1337 \
  "$@" 2>&1 | tee -a "$out_dir/train.log"
if (( ! track && ! stop )); then printf '%s\n' complete >"$out_dir/status"; fi
