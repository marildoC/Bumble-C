#!/usr/bin/env bash
# Short profiling run of the reference recipe (Track C).
#
# The train.py flags below are the exact flags of scripts/train.sh (a unit test
# checks that they stay identical), followed by the profiling options. Output is
# never a valid training run: it stops after MAX_STEPS updates and writes no
# final checkpoint.
#
# Usage (GPU):  OUT_DIR=runs/profile_sync_p10240 bash scripts/profile.sh
# Environment:
#   OUT_DIR            fresh output directory (required)
#   DATA_DIR           prepared data (default data/ultrafineweb_3b)
#   GPU_ID             GPU index (default 0); the run refuses a busy GPU
#   PROFILE_MODE       sync (default) | trace | off
#   MAX_STEPS          updates to run (default 60)
#   FORCE_CANDIDATES   -1 = schedule (default), 10240 | 14336 | 0 (= full vocabulary)
#   EVAL_INTERVAL      default 250 (reference); lower it to sample eval cost
#   SAVE_INTERVAL      default 1000 (reference); lower it to sample checkpoint cost
#   PROFILE_SKIP_STEPS updates excluded from steady statistics (default 3)
#   TRACE_START, TRACE_STEPS  trace window (default 20, 5)
#   COMPILE_CACHE      cold (default: fresh dirs in OUT_DIR) or a directory to reuse
#   TORCH_COMPILE_DEBUG=1  write Inductor's generated code, FX graphs and the AOT
#                      partitioner log to OUT_DIR/torch_compile_debug (files, not
#                      the console: TORCH_LOGS=output_code floods Modal's log stream)
#   SPLIT_COMPILE=1, LIGER_CHUNK_MEM_CONST=N, SAMPLED_FP32_WEIGHT=1,
#   MLP_BACKEND=fused|fused_prologue|fused_fp16acc, ROPE_IMPL=pairswap,
#   ATTN_SINK_ROWSUM=flash, QKV_BACKEND=fused, NORM_BACKEND=fused|fused_fwd,
#   MUON_BUCKETS=merged,
#   TARGET_VAL_LOSS=X, STOP_ON_TARGET=1, COMPILED_EVAL=1, DTYPE=fp16, FP16_ACCUM=1
#   FP16_ACCUM_MODE=forward, GRAD_SCALER_INIT_SCALE=X, LIGER_FP16_MODE=sum|bf16,
#   EVAL_DTYPE=bf16, MUON_LR=X, ADAMW_LR=X, LR_DECAY_START_STEP=N, LR_DECAY_END_STEP=N,
#   N_LAYERS=N, D_FF=N, PLE_DIM=N, ATTENTION_PATTERN=GGLL...
#                      opt-in Track C options, same as scripts/train.sh
#   EXTRA_ARGS         extra train.py flags appended last (they override the
#                      reference flags). Only for non-3090 hardware or smoke data;
#                      such runs are NOT the baseline mode.
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/.."
python_bin="${PYTHON:-$PWD/.venv/bin/python}"
out_dir="${OUT_DIR:?Set OUT_DIR to a fresh directory, e.g. runs/profile_sync_p10240}"
data_dir="${DATA_DIR:-data/ultrafineweb_3b}"
gpu_id="${GPU_ID:-0}"
profile_mode="${PROFILE_MODE:-sync}"
max_steps="${MAX_STEPS:-60}"
force_candidates="${FORCE_CANDIDATES:--1}"
eval_interval="${EVAL_INTERVAL:-250}"
save_interval="${SAVE_INTERVAL:-1000}"
skip_steps="${PROFILE_SKIP_STEPS:-3}"
trace_start="${TRACE_START:-20}"
trace_steps="${TRACE_STEPS:-5}"
compile_cache="${COMPILE_CACHE:-cold}"
read -r -a extra_args <<<"${EXTRA_ARGS:-}"
# Track C options (same block in train.sh and profile.sh); unset = reference command.
track_c_args=()
if [[ "${SPLIT_COMPILE:-0}" == 1 ]]; then track_c_args+=(--split-compile); fi
if [[ -n "${LIGER_CHUNK_MEM_CONST:-}" ]]; then
  track_c_args+=(--liger-chunk-mem-const "$LIGER_CHUNK_MEM_CONST")
fi
if [[ "${SAMPLED_FP32_WEIGHT:-0}" == 1 ]]; then track_c_args+=(--sampled-fp32-weight); fi
if [[ -n "${MLP_BACKEND:-}" ]]; then track_c_args+=(--mlp-backend "$MLP_BACKEND"); fi
if [[ -n "${ROPE_IMPL:-}" ]]; then track_c_args+=(--rope-impl "$ROPE_IMPL"); fi
if [[ -n "${ATTN_SINK_ROWSUM:-}" ]]; then
  track_c_args+=(--attn-sink-rowsum "$ATTN_SINK_ROWSUM")
fi
if [[ -n "${QKV_BACKEND:-}" ]]; then track_c_args+=(--qkv-backend "$QKV_BACKEND"); fi
if [[ -n "${NORM_BACKEND:-}" ]]; then track_c_args+=(--norm-backend "$NORM_BACKEND"); fi
if [[ -n "${MUON_BUCKETS:-}" ]]; then track_c_args+=(--muon-buckets "$MUON_BUCKETS"); fi
if [[ -n "${TARGET_VAL_LOSS:-}" ]]; then
  track_c_args+=(--target-val-loss "$TARGET_VAL_LOSS")
fi
if [[ "${STOP_ON_TARGET:-0}" == 1 ]]; then track_c_args+=(--stop-on-target); fi
if [[ "${COMPILED_EVAL:-0}" == 1 ]]; then track_c_args+=(--compiled-eval); fi
if [[ -n "${DTYPE:-}" ]]; then track_c_args+=(--dtype "$DTYPE"); fi
if [[ "${FP16_ACCUM:-0}" == 1 ]]; then track_c_args+=(--fp16-accum); fi
if [[ -n "${FP16_ACCUM_MODE:-}" ]]; then
  track_c_args+=(--fp16-accum-mode "$FP16_ACCUM_MODE")
fi
if [[ -n "${GRAD_SCALER_INIT_SCALE:-}" ]]; then
  track_c_args+=(--grad-scaler-init-scale "$GRAD_SCALER_INIT_SCALE")
fi
if [[ -n "${LIGER_FP16_MODE:-}" ]]; then
  track_c_args+=(--liger-fp16-mode "$LIGER_FP16_MODE")
fi
if [[ -n "${EVAL_DTYPE:-}" ]]; then track_c_args+=(--eval-dtype "$EVAL_DTYPE"); fi
if [[ -n "${MUON_LR:-}" ]]; then track_c_args+=(--muon-lr "$MUON_LR"); fi
if [[ -n "${ADAMW_LR:-}" ]]; then track_c_args+=(--lr "$ADAMW_LR"); fi
if [[ -n "${LR_DECAY_START_STEP:-}" ]]; then
  track_c_args+=(--lr-decay-start-step "$LR_DECAY_START_STEP")
fi
if [[ -n "${LR_DECAY_END_STEP:-}" ]]; then
  track_c_args+=(--lr-decay-end-step "$LR_DECAY_END_STEP")
fi
if [[ -n "${N_LAYERS:-}" ]]; then track_c_args+=(--n-layers "$N_LAYERS"); fi
if [[ -n "${D_FF:-}" ]]; then track_c_args+=(--d-ff "$D_FF"); fi
if [[ -n "${PLE_DIM:-}" ]]; then track_c_args+=(--ple-dim "$PLE_DIM"); fi
if [[ -n "${ATTENTION_PATTERN:-}" ]]; then
  track_c_args+=(--attention-pattern "$ATTENTION_PATTERN")
fi
# End of Track C options.

# Same thread settings as scripts/train.sh.
export OMP_NUM_THREADS="${OMP_NUM_THREADS:-4}"
export TORCHINDUCTOR_COMPILE_THREADS="${TORCHINDUCTOR_COMPILE_THREADS:-4}"
export PYTHONUNBUFFERED=1
# Recompiles and graph breaks are logged once, at compile time.
export TORCH_LOGS="${TORCH_LOGS:-recompiles,graph_breaks}"

if [[ -e "$out_dir" ]]; then
  echo "Output directory exists: $out_dir. Use a fresh OUT_DIR." >&2
  exit 1
fi
mkdir -p "$out_dir"
out_abs="$(cd "$out_dir" && pwd)"
if [[ "${TORCH_COMPILE_DEBUG:-0}" == 1 ]]; then
  export TORCH_COMPILE_DEBUG_DIR="${TORCH_COMPILE_DEBUG_DIR:-$out_abs}"
fi

# The reference run used cold, dedicated compiler caches.
if [[ "$compile_cache" == cold ]]; then
  cache_root="$out_abs/compiler_cache"
else
  cache_root="$compile_cache"
fi
export TORCHINDUCTOR_CACHE_DIR="$cache_root/inductor"
export TRITON_CACHE_DIR="$cache_root/triton"
mkdir -p "$TORCHINDUCTOR_CACHE_DIR" "$TRITON_CACHE_DIR"

if command -v nvidia-smi >/dev/null 2>&1; then
  export CUDA_VISIBLE_DEVICES="$(nvidia-smi -i "$gpu_id" --query-gpu=uuid --format=csv,noheader)"
  if [[ -n "$(nvidia-smi -i "$gpu_id" --query-compute-apps=pid --format=csv,noheader)" ]]; then
    echo "GPU $gpu_id is in use; profiling needs exclusive access." >&2
    exit 1
  fi
  nvidia-smi -q -i "$gpu_id" >"$out_abs/nvidia_smi_before.txt"
else
  echo "nvidia-smi not found: CPU smoke run only (not a timing result)." >&2
fi
"$python_bin" -m pip freeze >"$out_abs/packages.txt" 2>/dev/null || true

"$python_bin" -u train.py --data-dir "$data_dir" --out-dir "$out_dir" \
  --stage1-tokens 2100000000 --decay-tokens 900000000 \
  --mix-start-tokens 1500000000 \
  --micro-batch 20 --grad-accum 4 --seq-len 2048 \
  --lr 6e-4 --muon-lr 8e-4 --warmup-tokens 10000000 \
  --attn flash --loss-backend liger --dtype bf16 \
  --sampled-softmax pr360 --full-softmax-at-decay \
  --compile --compile-mode max-autotune-no-cudagraphs \
  --log-interval 10 --eval-interval "$eval_interval" --eval-sequences 128 \
  --save-interval "$save_interval" --seed 1337 \
  "${track_c_args[@]}" \
  --profile "$profile_mode" --profile-skip-steps "$skip_steps" \
  --profile-trace-start "$trace_start" --profile-trace-steps "$trace_steps" \
  --max-steps "$max_steps" --force-candidates "$force_candidates" \
  "${extra_args[@]}" 2>&1 | tee "$out_abs/train.log"

if command -v nvidia-smi >/dev/null 2>&1; then
  nvidia-smi -q -i "$gpu_id" >"$out_abs/nvidia_smi_after.txt"
fi
