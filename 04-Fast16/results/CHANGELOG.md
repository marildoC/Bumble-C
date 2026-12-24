# Changelog


## 2026-12-15: `rtx3090_eval_slm` results (row 88) — published in Bumble-C as Fast16

- Ledger row 88 (RTX 3090 390 W, commit `03f0850` clean, exit 0, suite wall 406 s): every gate passed. Gate 0: 412 tests OK. Frozen CE **`3.0021373480558395`** (`Δ = 0` vs row 87). Zero-shot, full question sets: HellaSwag **33.64%**, PIQA **63.98%**, ARC-Easy **53.87%**, ARC-Challenge **25.34%**.
- The Bumble-C publication names this model **Fast16** (folder `04-Fast16`, release asset `fast16-17750.pt`). The development identifiers stay unchanged: run `rtx3090_track_c_3b_cand`, suite `rtx3090_eval_slm`.

## 2026-12-15: Post-training evaluation suite `rtx3090_eval_slm` (row 88, proposed)

- `experiments/suites/rtx3090_eval_slm.json` (new): Gate 0 unit tests, SHA256 check of the uploaded row-87 `target_reached.pt`, frozen validation CE (BF16, batch 20), pinned harness install, zero-shot HellaSwag/PIQA/ARC-Easy/ARC-Challenge (full sets, batch 8) and a gated report, for publication in Bumble-C (`04-Fast16`).
- `scripts/plan_uploads.py` (new): optional `uploads` in suite plans (paths under `runs/`, size and SHA256). Hooks: `scripts/run_suite.py` validates them; `scripts/vast_3090.py run-suite` checks them before renting, copies them after the source archive, and now also installs `git` on the instance when missing (the pinned harness installs from GitHub).
- `scripts/verify_uploads.py`, `scripts/install_eval_harness.py`, `scripts/check_eval_suite.py` (new): on-instance upload check before any pickle is loaded; harness install that fails if the commit differs or torch changes; CE-reproduction, checkpoint-identity and completeness gates with `EVAL_REPORT.md` / `eval_summary.json`.
- `scripts/evaluate.py`: records checkpoint and tokenizer SHA256, harness version and install, device, batch size, torch version, sample counts and duration, the metadata of the Bumble-C benchmark files. Scoring is unchanged.
- `tests/test_eval_suite.py` (new); `README.md` section 4 and repository map; `experiments/LEDGER.md` row 88.

## 2026-12-09: Full 3B Track C candidate verified (row 87) & report script fix

- **Ledger row 87 (`runs/rtx3090_track_c_3b_cand`, RTX 3090 350 W `GPU #18`, commit `71b8f19` clean, exit 0): TARGET REACHED.**
  - Crossing at step **`17,750`** (`2,908,160,000` tokens, −3.06% vs 3B cap): qualifying eval **`CE = 3.002137`** (ppl `20.13`, `−6.11e-3` below `3.008244`), preceding eval step `17,500` `CE = 3.008384`. Frozen post-training evaluator (`validation.json`, BF16 batch 20): **`3.0021373480558395`** (`Δ = 0.000000`). Local `target_reached.pt` SHA256 verified (`c0752f89…`).
  - Timers: primary **`26,225.57 s` (`7.285 h`)**, secondary **`26,220.93 s`** (**`1.453×` faster** than supplied 390 W `baselines/3b`, −3 h 18 m / −31.2%); preprocessing `2,080.1 s` (6/6 SHA256 OK). Steady median throughput: `117,676 / 114,414 / 101,133 tok/s` (`P=10,240 / 14,336 / 32,768`), cold compile `113.2 s`, 0 width-switch stalls, 0 GradScaler skips, 0 non-finite losses, run-wide peak VRAM **`19.73 GiB` allocated / `20.29 GiB` reserved**.
- `scripts/make_track_c_report.py` & `tests/test_make_track_c_report.py`: fixed `target_result.json` key parsing to match `timing.py` (`reached`, `qualifying_eval`, `preceding_eval`, `best_eval`, with fallback to legacy names), switched steady throughput to medians, polished plot zoom/label placement, added regression test directly against `timing.TargetTracker`, and regenerated `runs/rtx3090_track_c_3b_cand/report/` (`result.json`, `REPORT_SUMMARY.md`, and 5 PNG+SVG plots).
- `experiments/LEDGER.md` (row 87 completed) and `experiments/HEADROOM.md` (verified 3B decomposition + post-3B further-speedup analysis).

## 2026-12-09: `rtx3090_step2c_final` results (row 86) and 3B candidate update (row 87)

- Ledger row 86 (11/11 steps OK, 350 W RTX 3090 `GPU #17`, 8.85 h, Gate 0 390 OK, 6/6 SHA256 OK, 0 skips, 0 non-finite):
  - Short bracket @1,500 (control `3.64092`, noise `3.36e-4`, anchor vs row 84 `+2.28e-4`): Muon LR `BRACKETED` at ×3 (`2.4e-3`, `−0.0747` vs ×4 `3.2e-3`, `−0.0704`); AdamW LR on Muon ×2 (`1.6e-3`) gave `−0.0954` at ×1.5 (`9e-4`) and **`−0.1132`** at ×2 (`1.2e-3`, `AT_UPPER_EDGE`).
  - Long-horizon confirmation (4,000 updates, cooldown `3,000 → 4,000`): `l_cand` (`MUON_LR=1.6e-3, ADAMW_LR=1.2e-3`) **`3.27006`** vs `l_ctl` `3.31959` (**`Δ = −0.04953`**, `6.2×` above `min_confirm=0.008`); lead narrowed to `−0.0282` at step 3,000 and re-expanded +76% in cooldown.
  - Pre-registered 3B decision: **`ADOPT_LR` (`MUON_LR=1.6e-3, ADAMW_LR=1.2e-3`) + `REFERENCE_SCHEDULE` (18,310) + `STOP_ON_TARGET=1`** (`spendable_budget = +0.01367 < 0.01647` ref gap at 17,500).
- `scripts/vast_3090.py`: updated `TRACK_C_3B_ARMS["candidate"]` with `MUON_LR=1.6e-3` and `ADAMW_LR=1.2e-3`; `scripts/capture_env_snapshot.py`: added `LIGER_FP16_MODE`, `EVAL_DTYPE`, `MLP_BACKEND`, `MUON_LR`, `ADAMW_LR`, `LR_DECAY_START_STEP`, `LR_DECAY_END_STEP` to `SELECTED_ENV_KEYS`; `tests/test_vast_3090.py` updated.
- Final 3B submission & presentation tooling:
  - `timing.py` & `train.py` (`tests/test_timing.py`): added `TargetTracker.note_memory()` called before `torch.cuda.reset_peak_memory_stats()` at every log step so `target_result.json` records run-wide peak allocated/reserved VRAM instead of only the evaluation-pass peak.
  - `scripts/prepare_and_verify_3b.py`: records `prepare_seconds`, `verify_seconds`, `total_seconds` in `data_verify.json` for `result.json["timing"]["preprocessing_seconds"]`.
  - `scripts/vast_3090.py`: after `scripts/train.sh` exits (outside primary/secondary timers), `build_remote_3b_script` runs frozen `scripts/evaluate_loss.py` (`--dtype bf16 --batch-size 20` → `validation.json`) on `target_reached.pt` (or `final_l3_mix.pt`), `loss_plots.py`, and `scripts/make_track_c_report.py`; `download_suite_outputs(include_target_ckpt=True)` keeps `final_l3_mix.pt` as fallback if target is not reached.
  - `scripts/make_track_c_report.py` & `tests/test_make_track_c_report.py` (new): generates `templates/result.json`-compatible JSON, `REPORT_SUMMARY.md`, and 5 PNG+SVG presentation figures (validation CE vs. wall-clock time, validation CE vs. tokens, training CE split by candidate width, throughput & gradient stability, and Track C engineering progression).
- `experiments/HEADROOM.md`, `experiments/LEDGER.md` (row 86 completed, row 87 proposed 3B candidate + matched reference), and `README.md`.

## 2026-12-08: M1 tile analysis, M1-E and suite `rtx3090_m1_tiles` (row 85, proposed)

- `experiments/07_step2c/M1_TILES.md` (new): analysis of M1's two Triton GEMMs: in-model config (already BM128 BN128 BK32 s4 w4, so pinning gains ≈ 0 at run time), the empty autotuner choice and the 0.72 / 0.48 GiB first-call transients of row 84 explained, vectorization, epilogue layout conversion, registers/occupancy/waves, L2 tile order, memory.
- `fp16_mlp_even.py` (new): M1-E, `--mlp-backend fused_fp16acc_even` (`MLP_BACKEND=fused_fp16acc_even`): M1's kernel with an unmasked EVEN path and a two-config list (4 or 3 stages); `PLAIN` diagnostic epilogue for microbenchmarks. Hooks: `model.py` (config value, dispatch), `train.py` (choice), `fp16_mlp.py` (`A11_BACKENDS`: the A11 requirement covers both backends), README. M1 and the reference path are unchanged.
- `scripts/inspect_m1_tiles.py` (new): offline sm_86 compile of every kernel variant (no GPU needed): registers, spills, shared memory, occupancy, waves, PTX/SASS facts; optional Nsight Compute probe that degrades with a message.
- `scripts/microbench_m1_tiles.py` (new): steady-state microbenchmark of the M1 / M1-E GEMMs against cuBLAS and the Triton GEMM alone, back-to-back and single-launch, with first-call memory, autotuner choices and output equality.
- `scripts/microbench_step2a.py --case mlp-tiles`: calls the autotuned ops once before reading the autotuner cache (row 84's choice was read too early and came out empty); those arms' transient memory no longer includes the one-off autotuning buffer.
- `scripts/check_m1_tiles.py` (new) and `experiments/suites/rtx3090_m1_tiles.json` (new): report and pre-registered decision for M1-E vs M1.
- Tests (new): `tests/test_fp16_mlp_even.py`, `tests/test_inspect_m1_tiles.py`, `tests/test_microbench_m1_tiles.py`, `tests/test_check_m1_tiles.py`.

## 2026-12-08: Step 2b test hardening, `ADAMW_LR`, and Step 2c final pre-3B suite (row 86, proposed)

- `ADAMW_LR` opt-in launcher variable (`--lr`, overrides the launcher's reference `6e-4`; checked on resume via `schedule["lr"]`): wired into `scripts/train.sh`, `scripts/profile.sh`, `scripts/run_suite.py`, `scripts/check_starter.py`, `README.md`, and `tests/test_profiling.py`.
- `tests/test_lr_schedule.py`: added automated CPU end-to-end smoke test (`TrainSmokeLrScheduleTests`, ~20 s on CPU, using architecture overrides and patched parameter-band check only inside the test) verifying shortened LR decay (`4 -> 16` of 18 updates): LR = 0 at final update, exact stop at `lr_decay_end` with scheduled validation and `complete` (step/tokens), unchanged reference mixture switches (`mix_start=6`, `stage1=12`), coherent `TargetTracker` not-reached and reached+`--stop-on-target` outputs, bit-identical resume from `mix_start.pt`, and rejection of mismatched LR bounds or `--lr` on resume.
- `scripts/check_step2b_eff.py`: extended for multi-horizon suites (`--final-step`, single-control fallback to `TAU_FLOOR=4e-3`, custom `--controls`/`--arm-prefix`), post-warmup grad-norm stability checks, explicit `◇ assumption` labelling of `K` (`ce_per_percent`), and `check_lr_bracketing` (flags `BRACKETED`, `AT_UPPER_EDGE`, `AT_LOWER_EDGE`, `INSUFFICIENT`); synthetic tests added in `tests/test_check_step2b_eff.py`.
- `scripts/check_step2c_final.py` (new), `scripts/select_and_run_long_lr.py` (new), `experiments/suites/rtx3090_step2c_final.json` (new, ledger row 86), and `tests/test_check_step2c_final.py` (new): short-horizon LR bracketing (1,500 updates, duplicate controls, Muon ×3/×4, AdamW ×1.5/×2 on Muon ×2), automated selection + 4,000-update long-horizon confirmation (cooldown 3,000 → 4,000, before 9,155) on the Step 2a stack (no M1 tile changes mixed in), and pre-registered 3B candidate/schedule decision rule grounded in `baselines/3b/metrics.jsonl`. `TRACK_C_3B_ARMS` unchanged pending GPU results.

## 2026-12-08: Step 2c plan and agent prompts

- `experiments/HEADROOM.md`: header and Step 2b status updated; new "Step 2c" section (M1 tile/memory analysis, final pre-3B suite, 3B launch).
- Ledger rows 85 (M1 tiles, proposed) and 86 (final pre-3B suite, proposed).
- `experiments/07_step2c/PROMPT_M1_TILES.md` and `PROMPT_FINAL_SUITE.md` (new): prompts for two separate agents, with disjoint file ownership and ledger rows.

## 2026-12-08: `rtx3090_step2b_eff` results

- Ledger row 84 (12/12 steps OK, 420 W, 5.71 h): Muon LR ×2 −0.0605 and ×1.5 −0.0433 val CE @1,500 at no time cost (PROMOTE, optimum not bracketed); d_ff 3,584 per-token only (−0.0115, 1.070× time); 15 × 4,096 and PLE 80 no gain. M1 tile sweep: BM128 BN128 BK32 s4 w4 fastest (≈ −10 ms/update vs the autotuned op).
- `experiments/HEADROOM.md`: Step 2b screening result and the open long-horizon question.

## 2026-12-08: Step 2b code and suite `rtx3090_step2b_eff` (proposed)

- `lr_schedule.py` (new): `--lr-decay-start-step` / `--lr-decay-end-step` (`LR_DECAY_START_STEP` / `LR_DECAY_END_STEP`) move only the ends of the linear LR decay; the run ends after the update where the LR reaches zero (a scheduled validation). Data order, mixture boundaries (9,155 / 12,817), softmax schedule, token cap and validation unchanged. Resume must keep the bounds; the final checkpoint and `complete` event report the updates actually run.
- `arch_options.py` (new): `--n-layers`, `--d-ff`, `--ple-dim`, `--attention-pattern` (`N_LAYERS`, `D_FF`, `PLE_DIM`, `ATTENTION_PATTERN`) for fresh runs; resume may only repeat the checkpoint's values; `train.py` checks the parameter band for every run.
- `MUON_LR` launcher variable (`--muon-lr`).
- Hooks: `train.py` (flags, overrides, band check, LR bounds in `wsd_lr` call, stop at the LR end, honest final step/tokens), `scripts/train.sh`, `scripts/profile.sh`, `scripts/run_suite.py`, `scripts/check_starter.py`, README.
- `scripts/microbench_step2a.py --case mlp-tiles` (new case): M1 GEMM per tile config vs cuBLAS, kept out of the Step 2b arms.
- `scripts/check_step2b_eff.py` (new) and `experiments/suites/rtx3090_step2b_eff.json` (new, ledger row 84).
- Tests (new): `tests/test_lr_schedule.py`, `tests/test_arch_options.py`, `tests/test_check_step2b_eff.py`; `tests/test_microbench_step2a.py` extended.

## 2026-12-08: `rtx3090_step2a_speed02` results: M1 kept, COMPILED_EVAL rejected

- Ledger row 83 (15/15 steps OK, 350 W): M1 `1.0487×` steady at P=10,240 (`1.0476×` / `1.0397×` at 14,336 / full), kernel time −62 ms/update, loss within noise, same memory. COMPILED_EVAL reads −2.29e-4 on the release checkpoint: rejected.
- `scripts/vast_3090.py`: `TRACK_C_3B_ARMS["candidate"]` = A11 d4 + M1 with eager BF16 validation (adds the missing `LIGER_FP16_MODE=bf16`, `EVAL_DTYPE=bf16`, `MLP_BACKEND=fused_fp16acc`; drops `COMPILED_EVAL`).
- `experiments/HEADROOM.md`: Step 2a result, 3B projection, cooldown-slope constraint for Step 2b.

## 2026-12-08: `rtx3090_step2a_speed` results (Gate 0 failed), Gate 0 fixes and `rtx3090_step2a_speed02`

- Ledger row 82: the suite stopped at Gate 0 (test process killed by SIGSEGV in the in-process `microbench_step2a` mlp test, after one FAIL in the N2a compiled-decoder test). All new M1 CUDA tests passed. Microbenchmarks: M1 fwd+bwd 9.660 → 8.589 ms/call, bit-identical to the A11 d4 MLP; N2a slower than N1 (+0.068 ms/call, rejected); head d3 = d4.
- `tests/test_fused_norm_fwd.py`: the compiled-decoder CUDA test runs in BF16, like N1's (FP16 with an unscaled mean loss compares subnormal gradients).
- `tests/test_microbench_step2a.py`: CUDA cases run the script in a fresh process with `-X faulthandler`.
- `scripts/run_suite.py`: unittest steps run with `-X faulthandler`.
- `scripts/check_step2a_speed.py`: arms absent from the plan are skipped (test added).
- `experiments/suites/rtx3090_step2a_speed02.json` (new, ledger row 83): M1 only (no N2a arms), same control and decision rule.

## 2026-12-08: Step 2a code (M1, N2a, compiled-eval check) and suite `rtx3090_step2a_speed` (proposed)

- `fp16_mlp.py` (new), `--mlp-backend fused_fp16acc` (M1, needs `--dtype fp16 --fp16-accum`, mode `all`): one Triton GEMM kernel accumulating in FP16 (`tl.dot(..., out_dtype=tl.float16)`) with two epilogues: forward `h = x·W1ᵀ` stores h and `relu(h)²`; backward `da = dy·W2` stores `dh = where(h ≤ 0, 0, da·2h)`. fc2, dW1, dW2 and dx stay cuBLAS. BF16 inputs use an FP32 accumulator; CPU falls back to the reference composition. Only with gradients enabled; validation keeps the reference ops.
- `fused_norm_fwd.py` (new), `--norm-backend fused_fwd` (N2a): N1 with a one-pass Triton forward writing `s = x + attn` and its RMSNorm (the norm of the rounded `s`); the backward is N1's.
- Hooks: `model.py` (config values and validation, one branch in `ReLU2MLP.forward_normed`, `MiniPLEBlock.add_norm`), `train.py` (choices, `validate_mlp_backend`), `scripts/profile.sh` comment, README table and repository map. `MLP_BACKEND`/`NORM_BACKEND` already pass through `scripts/train.sh`, `scripts/profile.sh` and `scripts/run_suite.py`; both are in the resume-must-match list.
- `scripts/microbench_step2a.py` (new): microbenchmarks under A11 numerics (`mlp`, `norm`, `loss-head` with d4/d2/d3 head modes), reusing `scripts/microbench.py`'s protocol.
- `scripts/check_compiled_eval.py` (new): eager vs compiled (`CompiledEvaluator`) validation CE on one checkpoint, frozen protocol, with timing and a tolerance gate.
- `scripts/check_step2a_speed.py` (new): report and pre-registered decision rule of the suite.
- `experiments/suites/rtx3090_step2a_speed.json` (new, ledger row 82, proposed): Gate 0, three microbenchmarks, compiled-eval checks, control vs candidate traces, eval-cost profiles, 8 mirrored ABBA arms on `smoke_ref`, report.
- Tests (new): `tests/test_fp16_mlp.py`, `tests/test_fused_norm_fwd.py`, `tests/test_check_compiled_eval.py`, `tests/test_check_step2a_speed.py`, `tests/test_microbench_step2a.py` (CPU, Triton interpreter, and CUDA tests that skip without a GPU).
- Verified locally (CPU only): `python -m unittest discover -s tests` 315 tests OK (35 skipped), `ruff check`/`ruff format --check` clean on the new files and no new findings in `model.py`/`train.py`, `scripts/check_starter.py` and `scripts/verify_artifacts.py --checkpoints none` PASS, `scripts/vast_3090.py run-suite experiments/suites/rtx3090_step2a_speed.json --dry-run` OK.

## 2026-12-07: `rtx3090_a11_pilot03` results and Step 2 `HEADROOM.md` roadmap

- Ledger row 81: `rtx3090_a11_pilot03` completed on a 420 W RTX 3090 (11/11 steps OK, 277 unit tests OK, 0 `GradScaler` skips, 0 non-finite windows).
  - GPU validation offset on `baselines/3b/final_l3_mix.pt`: BF16 `3.008244` (diff `+0.00e+00` vs official), FP16 `3.007722`, `FP16 − BF16 = −5.21e-4` (`--eval-dtype bf16` confirmed mandatory).
  - Speedup: `1.281×` steady (`1.8350 → 1.4323 s/upd` at P=10,240), `1.284×` at P=14,336 and P=32,768, `1.312×` end-to-end on 1,500 real updates (`3,037.0 → 2,314.3 s`).
  - Convergence & noise floor: pre-registered gates (`2e-3` / `+5e-4`) failed, but pure BF16 `r0` vs official BF16 already hits `+4.08e-3` at step 1,250; `r4 − official` train loss over steps 510–1,500 has mean `+8e-5` and slope `−1.0e-4 / 1k steps` (no systematic drift).
  - Decision: A11 d4 is validated as the new fast base stack, but do **not** run 3B with A11 d4 alone because `3.008244` has zero margin at step 18,310.
- `experiments/HEADROOM.md` updated with verified A11 d4 metrics, the `a11_trace_p10240` post-A11 kernel breakdown (`1,478.6 ms/upd`), and the two-stage Step 2 roadmap: Step 2a (post-A11 systems speedups) and Step 2b (sample efficiency & throughput within 131.8M–161.1M parameters).

## 2026-12-07: diag01 results, CPU numerical audit, `--eval-dtype`, and `rtx3090_a11_pilot03`

- Ledger row 79: `rtx3090_a11_diag01` completed. d1 (FP16 without `--fp16-accum`) diverges like A11 before the fix; d3 and d4 match the BF16 control at update 60; d2 is rejected (small residual drift). d4 (`--liger-fp16-mode bf16`) is the chosen candidate.
- Ledger row 80: CPU audit of the Track C code on the release reference checkpoint. No further implementation bug; FP16 validation reads ≈ 4.2e-4 lower than BF16 on the same weights; FP16 range and FP16-accumulation errors quantified on real activations and gradients.
- `eval_dtype.py` (new) and `--eval-dtype {train,bf16,fp16,fp32}` (`EVAL_DTYPE` in `scripts/train.sh`, `scripts/profile.sh`, `scripts/run_suite.py`, README): autocast dtype of the scheduled validations. Default `train` keeps the reference behaviour (the reference log is unchanged; a line is printed only when the dtypes differ). `tests/test_eval_dtype.py` (new).
- `experiments/suites/rtx3090_a11_pilot03.json` (new, ledger row 81): FP16 validation offset on GPU, smoke phases over 120 updates, 1,500-update real-data pilot; `scripts/check_a11_pilot03.py` (new) applies the pre-registered gates; `tests/test_a11_pilot03.py` (new).
- The release checkpoint `baselines/3b/final_l3_mix.pt` was downloaded and verified locally (allowed addition, ignored by git) for the CPU audit only.

## 2026-12-07: A11 Liger FP16 head fix (`--liger-fp16-mode`) and redesigned `rtx3090_a11_diag01`

- Diagnosis (ledger row 78, CPU only): Liger stores its in-forward logits gradient `(softmax − onehot)/N` in FP16 before the loss scale applies; at N = 40,960 every p < ≈ 1.2e-3 underflows to zero. This explains the A11 divergence of row 77 and does not depend on `--fp16-accum`.
- `liger_head.py` (new): `--liger-fp16-mode {default,sum,bf16}`, training mode only, needs `--dtype fp16`. `sum`: Liger `reduction="sum"` then divide by the token count; `bf16`: head in BF16 (FP32 weights stay FP32). `default` keeps the reference call.
- Hooks: `model.py` (config field, validation, one branch in `_liger_linear_ce`), `train.py` (flag, validation, config, resume check), `scripts/train.sh`, `scripts/profile.sh`, `scripts/run_suite.py` (`LIGER_FP16_MODE`), README table.
- `tests/test_liger_head.py` (new): dispatch, model hook, CPU emulation at N = 40,960 against an FP64 autograd reference, and a CUDA test with the real Liger kernel under A11 settings.
- `experiments/suites/rtx3090_a11_diag01.json` (never run) redesigned with arms d0–d4 (ledger row 79); `scripts/check_a11_diag.py` arm list updated.

## 2026-12-06: FP16 GradScaler overflow and metric-logging fix

- `train.py`: added `clip_gradients(..., scaler_enabled=...)` (`error_if_nonfinite=not scaler_enabled`) and `sanitize_metric_value(..., allow_nonfinite=...)` so FP16 gradient overflows skip via `scaler.step(optimizer)` and serialize non-finite `loss`/`grad_norm` as `null` in `metrics.jsonl` instead of crashing `clip_grad_norm_` or `json.dumps(..., allow_nan=False)`. Default BF16/FP32 paths (`scaler.is_enabled() == False`) keep `error_if_nonfinite=True` and strict finite logging unchanged.
- `tests/test_fp16_grad_scaler.py`: CPU unit tests for both helpers, reference equivalence on finite gradients, and `loss_plots` null handling (skipped when `matplotlib` is absent).
- `experiments/HEADROOM.md`: marked the `GradScaler` fix verified.
- Verified: `python -m unittest discover -s tests -v` (197 tests OK, 22 skipped), `scripts/check_starter.py` PASS, `scripts/verify_artifacts.py --checkpoints none` PASS, `ruff` clean on new/edited code.

## 2026-12-06: HEADROOM.md merged and verified

- `experiments/HEADROOM.md` now merges the first headroom analysis with the later rewrite (3090 measurement hazards, Amdahl framing, roadmap A7b–A11). Every claim is marked ✔ verified from a file, ◇ estimate or ? not verified.
- Corrections against the data:
  - the A10G GEMM efficiency (it is near a ≈ 70 TFLOP/s cap, not at 49% of 140);
  - suite 07 (A7a flatten: −33.7 ms/update, recompute still in 17 of 18 layers);
  - suite 08 (no FP16-accumulation speedup measurable on the A10G; dW error ≈ 6× without promotion);
  - A11's "+15–35%" relabelled as an unmeasured upper-bound estimate;
  - CUDA Graphs capped at ≤ 0.5% (GPU 99.5% busy);
  - the A9 dW cost on the 3090 (cuBLAS 0.726 ms against Inductor's `decompose_k` 0.592 ms, from `train.log`).
- The uncommitted `train.py` `GradScaler` change and `tests/test_fp16_grad_scaler.py` in the working tree are mentioned as unreviewed. They are not part of this commit.

## 2026-12-06: suite 08 results (GEMM precision)

- `a10g_suite08_gemmprec` completed (ledger rows 66, 69).
- **Speed:** on the A10G no precision mode exceeds ≈ 68 TFLOP/s; FP16 accumulation gives at most ×1.08 (cuBLAS, one shape) and nothing with Triton. The A10G cannot screen the FP16-accumulation speedup; the same microbenchmark has to run on the 3090.
- **Error:**
  - with FP32 accumulation every mode sits exactly at the output-rounding floor (BF16 1.66e-3, FP16 2.08e-4);
  - FP16 accumulation adds 0.8–1.7× the BF16 floor for K ≤ 3,072;
  - for the weight gradients (K = 40,960) it adds ≈ 6× (Triton), so any FP16-accumulation design would need FP32 promotion there.
- Note: commit `161ec80` also contains a rewrite of `experiments/HEADROOM.md` that was in the working tree and not written by this change; it was committed by mistake through `git add experiments` and left as is.

## 2026-12-06: suite 07 results (A7a flatten fix)

- `a10g_suite07_a7flat` completed (ledger rows 64, 68).
- In isolation, the 2-D flattening fix does what it should: the fused path saves h and a, and the microbenchmark gains 1.12 ms per call over the pre-fix path.
- In the full model it does not: Inductor still rebuilds `relu(h)²` in 17 of 18 layers (69.5 ms per update in the trace), and peak memory stays at −3.98 GiB.
- A7a end to end: −33.7 ms per update (≈ −1.5%) against the reference on the same GPU.
- The flatten stays (harmless). A7b-lite (plan 06, suite 09), which saves only `h` by design and builds `a` inside the dW2 GEMM, is the targeted fix.

## 2026-12-06: systems round without FP16 accumulation (plan 06) and suite 09

All opt-in; the default path is checked bit-identical to the previous commit on CPU (eager and `aot_eager`). Details, expected gains and gates are in `experiments/06_systems/PLAN.md`; the GPU validation is ledger row 67.

- **A7b-lite** (`--mlp-backend fused_prologue`, `MLP_BACKEND=fused_prologue`): `fused_mlp._ReLU2LinearSaveH` saves only `h`. A new Triton kernel `_relu2_wgrad_mm_kernel` (op `miniple::relu2_wgrad_mm`) computes dW2 = dyᵀ · bf16(relu(h)²), with the activation built while loading `h`. This makes the recompute that Inductor chose in the model free, instead of fighting it.
- **#4** (`--qkv-backend`, `QKV_BACKEND`): new `fused_qkv.py`.
  - `qkv_projection` returns q, k, v as views of one projection.
  - The custom op `miniple::qkv_proj_backward` computes dh with a three-source Triton GEMM and dW with three GEMMs written into row slices, so no gradient `cat` remains.
  - `GQAAttention` uses it only with gradients and without a KV cache.
- **N1** (`--norm-backend`, `NORM_BACKEND`): new `fused_norm.py`.
  - `add_rms_norm` keeps the reference forward ops; its backward (op `miniple::add_rms_norm_backward`) is one Triton pass with per-program weight-gradient partial sums.
  - `MiniPLEBlock` uses it for the residual add + MLP pre-norm. `ReLU2MLP.forward_normed` was split out of `forward`, with the same ops.
- **#5** (`--muon-buckets merged`, `MUON_BUCKETS`): `MuonAdamW(merge_transposed=True)` puts each tall matrix into its transpose's bucket as a `.mT` view. Optimizer state is unchanged, so checkpoints move between modes.
- **Config and resume:** `qkv_backend` and `norm_backend` are stored in `MiniPLEConfig`, validated, and checked on resume. Launchers, `check_starter.py`, the launcher-parity test, `run_suite.py` (including `TORCHINDUCTOR_COMPILE_THREADS` as a suite variable) and the README are updated.
- **Microbenchmarks:** new cases `qkv`, `norm`, `muon`; `mlp` gains the arm `fwdbwd_fused_prologue`.
- **Tests:** new `tests/test_fused_qkv.py`, `tests/test_fused_norm.py`, `tests/test_muon_buckets.py`; A7b tests in `tests/test_fused_mlp.py`. CPU and Triton-interpreter tests run here; CUDA tests run in the suite.
- **Not implemented** (reasons in plan 06): symmetric XXᵀ in Muon, compiled validation, in-place sink forward.
- New plan `experiments/suites/a10g_suite09_systems.json` (row 67, ≈ 3.5 h, not launched).

## 2026-12-06: GEMM precision microbenchmark (FP16 accumulation)

- New `scripts/gemm_precision.py` and `microbench --case gemm-precision`. For the four MLP GEMM shapes (the weight gradients with K = 40,960 and A read transposed, as in the backward) and a square 4096 control, it runs BF16 and FP16 inputs with an FP32 or FP16 accumulator, through cuBLAS (`allow_fp16_accumulation`) and a plain Triton GEMM (`tl.dot(..., out_dtype=tl.float16)`). It records time, TFLOP/s and the accumulation error against an FP64 product of the same rounded inputs.
- The Triton modes matter most, because the model's GEMMs are Inductor Triton templates that always accumulate in FP32.
- Tests:
  - CPU: shapes, mode selection, error statistics against hand-computed values, input layout and scale, restoration of the cuBLAS flag.
  - Triton interpreter (CPU-only machines): odd sizes, transposed A, both accumulators. With the FP32 accumulator the error equals one final rounding; with FP16 it is larger.
  - CUDA: against FP64 and cuBLAS, plus a small end-to-end run of the case.
- New plan `experiments/suites/a10g_suite08_gemmprec.json` (ledger row 66, ≈ 10 min).

## 2026-12-06: plans for norm fusion and the loss head; architecture options

- `experiments/03_norm_fusion/PLAN.md` (proposed):
  - first, fuse the RMSNorm weight-gradient sums into the norm backward. `LigerRMSNorm` (already a dependency) is tried first, then our own kernel. Estimate ≈ −40 ms per update on the A10G, ≈ 1.3% on the 3090.
  - Norm-into-GEMM-prologue is deferred: Inductor accepts only pointwise prologues.
- `experiments/04_loss_head/PLAN.md` (proposed): the loss head is at ≈ 80% of the MLP GEMM rate with C=8, so the upper bound is ≤ 1.8% of a 3090 run.
  - first, a microbenchmark of Liger C=16 and of Cut Cross-Entropy. Its licence, compatibility and exact mode are to be verified, and its gradient filtering must be off.
  - `F.linear_cross_entropy` does not exist in torch 2.8.
- `experiments/05_architecture/OPTIONS.md` (analysis): measured per-block costs of the MLP and the PLE injection, and the options inside the parameter band.
  - The token cap plus a target equal to the reference's final loss mean no architecture change may be worse per token.
- Ledger row 65.

## 2026-12-06: A7a fix (2-D input to the fused Function); validation suite 07

- Suite 05's codegen probe (ledger row 62; outputs moved to `runs/a10g_suite05_a7copy/`) found A7a's "copy" kernel. It recomputes `a = relu(h)²` from the saved `h`: with the model's 3-D input, Inductor keeps only `h` for the fused Function and rebuilds `a` before the `dW2` GEMM. With a 2-D input it saves both. The reference MLP always saves both.
- `fused_mlp.relu2_linear` now passes `h.reshape(-1, d_ff)` to `_ReLU2Linear` and reshapes the output back. The math is unchanged: the CPU bit-identity tests against `ReLU2MLP` and the whole model still pass. Expected effect: ≈ 1 ms per call faster on the A10G; the −4 GiB of the pre-fix path disappears.
- Tests:
  - CPU: the Function receives a 2-D input, and the output and input gradient keep the 3-D shape.
  - CUDA: at the reference shape, the compiled fused backward receives two [tokens, d_ff] tensors like the reference, and has no full-size elementwise kernel (via `scripts/codegen_facts.py`). It runs only on the GPU. Whether it would have failed on the old code is not verified.
  - A CPU reproduction is not possible: the plain partitioner without Inductor saves both tensors with 2-D and 3-D inputs.
- `scripts/microbench.py --case mlp --mlp-layout 3d`: the model's input layout. It adds the arm `fwdbwd_fused_unflattened`, the pre-fix path, so the fix is measured in one process. The default `2d` keeps the arms of suites 01/03.
- New plan `experiments/suites/a10g_suite07_a7flat.json` (row 64, dry run OK, not launched).

## 2026-12-06: suite 05 lost with its client; detached suites, generated code to files, suite 06

- `a10g_suite05_a7copy` (ledger row 62) got an A10G on the 6th attempt and reached the trace steps. Their `TORCH_LOGS=aot_graphs,output_code` logged megabytes of the full model's graphs and code, and Modal dropped the output (`exceeded output rate limit`). Then the local client lost the app (`APP_STATE_STOPPED`, `Jwt is expired`). A non-detached app stops with its client, so the run was killed. Steps that finished before that are on the runs volume (`python scripts/modal_profile.py download --name a10g_suite05_a7copy`).
- `scripts/modal_profile.py suite` now runs the app **detached** (`app.run(detach=True)`), so a lost client no longer kills the container. Client errors exit with code 6 (`CLIENT_LOST_EXIT`, not the wrong-GPU code 3, so `suite_until_gpu.sh` does not relaunch) and print the download command. A test covers the detached call and the error path.
- `profile` steps may set `TORCH_COMPILE_DEBUG=1`. `scripts/profile.sh` then points `TORCH_COMPILE_DEBUG_DIR` at `OUT_DIR`, so Inductor writes `output_code.py`, the FX graphs and the AOT partitioner log to files, with one console line per graph. This was checked on the CPU. `profile.jsonl` records both variables, and `scripts/codegen_facts.py` reads the `output_code.py` files.
- New plan `experiments/suites/a10g_suite06_a7copy.json` (row 63, dry run OK): suite 05's steps with `TORCH_COMPILE_DEBUG=1` instead of the verbose `TORCH_LOGS`, and a 3 h timeout because the dump slows compilation.

## 2026-12-04: fix the revision test; suite 05 replaces suite 04

- `a10g_suite04_a7copy` stopped at its unit-test step (ledger row 60): 149 tests, 1 error, 2 skipped. The error was in my new test `test_profiling.RevisionTests.test_checkout_revision_is_the_git_head`, which ran `git rev-parse HEAD`. The Modal container's source copy has no `.git`, which is the very case the `MINIPLE_SOURCE_COMMIT` fallback exists for. Every other test passed on the GPU, including the new `mlp-codegen` CUDA test.
- The test (`test_revision_is_the_checkout_head_or_the_launched_commit`) now compares with `git rev-parse HEAD` when there is a checkout, and otherwise with the launched commit in `MINIPLE_SOURCE_COMMIT`, which the suite container sets. It skips only if neither exists. Checked on a copy of the tree without `.git`, with and without the variable.
- New plan `experiments/suites/a10g_suite05_a7copy.json` (ledger row 62, dry run OK): the same steps as suite 04 under a fresh name, since the old name is taken on the runs volume. `a10g_suite04_a7copy.json` stays as the record of what ran.

## 2026-12-04: results of suites 01 and 03; codegen probe and suite 04 for A7a's copy kernel; headroom analysis

**Results** (ledger rows 33–59; write-up in `experiments/02_kernel_fusions/RESULTS.md`; A10G development numbers):
- A1: keep.
- A2: keep with C=8 (row 22's rejection of C=8 is corrected).
- Step 0: Inductor never fuses the ReLU² backward on the A10G.
- A7a: keep. Both gates pass, but a new copy kernel appears in the model and peak memory drops by 4.04 GiB, both unexplained.
- A5: keep.
- A6: rejected.
- Corrections recorded in the ledger (rows 15, 22, 24, 30, 32), plan 02, `CODE_REVIEW.md` (A6, A7) and the README (A1 bit-identity on the GPU, noise, A6 status).

**Tooling:**
- `scripts/codegen_facts.py` (new, CPU-only, with tests): lists the Triton kernels of Inductor-generated code with their FX source nodes and ATen ops, the large elementwise kernels and the large backward inputs (saved activations). It reads generated code files or a `train.log` written with `TORCH_LOGS=output_code`. The log-prefix parsing was checked against a real torch 2.8 `output_code` log on the CPU.
- `scripts/microbench.py --case mlp-codegen`: compiles the reference and the fused MLP in growing contexts and keeps the generated code in `codegen/` next to the JSON, with the facts above, peak memory and time per variant. The contexts are a 2-D MLP, a 3-D MLP, two residual MLP layers and a two-layer MiniPLE. A CPU test checks each context's structure and that both backends compute the same gradients; a CUDA test runs the case at a small size.
- `microbench.json` now records package versions from the package metadata (Liger has no `__version__`, so it was `null`) and the git revision.
- `profile.jsonl` had `"git": {}` on Modal because the container's source copy has no `.git`. `scripts/modal_profile.py` now passes the launched commit as `MINIPLE_SOURCE_COMMIT` / `MINIPLE_SOURCE_DIRTY`, and `profiling.git_revision` uses it when git fails. Tests cover both paths.

**New plan `experiments/suites/a10g_suite04_a7copy.json`** (ledger row 60, dry run OK, **not launched**):
- the unit tests;
- `mlp-codegen` for all four contexts;
- reference and `MLP_BACKEND=fused` traces of the full model with `TORCH_LOGS=recompiles,graph_breaks,aot_graphs,output_code`, so the trace's kernel names map to their generated source and the A7a kernel times compare on one GPU.

**Headroom analysis:** `experiments/HEADROOM.md` (ledger row 61; estimates).

## 2026-12-04: second GPU test fix (A5 test); suite 03 for A5–A7

- `a10g_suite02_a567` stopped at its unit-test step (ledger row 31). The real-FlashAttention A5 test passed every comparison against the independent SDPA sink path, with the flag on and off and with global and local windows. It then failed an extra assertion of mine: that `out, dq, dk, dv` are bit-identical between two calls. FlashAttention-2's backward (`deterministic=False`) accumulates `dq` with atomic adds, so the gradients can differ by BF16 rounding between any two calls, with or without the flag.
- The test now checks that `out` is bit-identical (the forward is deterministic) and that `dq, dk, dv` agree within about one BF16 ulp (`rtol=2**-7`).
- I reviewed the other CUDA tests for the same mistake: they make no bit-equality assumptions about nondeterministic kernels, and all of them passed on the A10G.
- New plan `experiments/suites/a10g_suite03_a567.json`, with the same 15 steps under a fresh suite name (the old name is taken on the runs volume). `a10g_suite02_a567.json` stays as the record of what ran.

## 2026-12-04: fixes after the first GPU test run; follow-up suite for A5–A7

The `gpu_unit_tests` step of `a10g_suite01` failed (ledger row 30), so the suite skipped every A5–A7 step by design; its re-runs continue. All three failures were defects in my tests:
- `tests/test_fused_mlp.py::test_fp32_fallback_matches_fp64_on_odd_shapes` cast an FP32 result to FP64 before `assert_close`, which applied FP64 tolerances (1e-7) to FP32 rounding (2.2e-7). It now compares at FP32 tolerances.
- `tests/test_attention_sink_rowsum.py::scores_and_mask` created its mask on the CPU, which broke the CUDA test. The mask is now created on the input's device.
- The Triton interpreter test failed on the Modal image (Python 3.12, numpy 2.5.5) and hid the subprocess's stderr; **the cause is unknown** (not reproducible locally: Python 3.10, numpy 2.2.6). It now reports stderr on failure, and it runs only on machines without CUDA, where it substitutes for the CUDA kernel tests. On a GPU machine those tests, which passed, check the real kernel directly, BF16 included.

All other CUDA tests passed on the A10G for the first time: A1–A3, A7 (kernel and compiled fused MLP) and the microbenchmark cases.

New plan `experiments/suites/a10g_suite02_a567.json` (15 steps, dry run OK): the A5–A7 steps of suite 01, unchanged, behind the GPU unit tests. Its comparisons are self-contained, since a new container means a different physical GPU. Launch with `bash scripts/suite_until_gpu.sh experiments/suites/a10g_suite02_a567.json`.

## 2026-12-04 (night, final): A10G suite again, with automatic relaunch

- The restored A10 suite was rejected by its own GPU guard: Modal's `"A10"` request returned an NVIDIA A10G (ledger row 29). Modal's pools hand out both models for the same request, so no name reliably selects one model.
- Rolled back to the A10G suite as in `fbc5364`:
  - `experiments/suites/a10g_suite01.json`: guard NVIDIA A10G at 300 W, `"modal": {"gpu": "A10G"}`, 29 steps;
  - plan 02 and README with their A10G text, ledger rows 24–25 as they were.
  - The development ledger is based on the A10G, as agreed earlier (closest available match to the RTX 3090, row 25).
- New `scripts/suite_until_gpu.sh PLAN.json`:
  - relaunches `modal_profile.py suite` **only** when it exits with the wrong-GPU code 3, which happens before anything is run or written;
  - success, failed steps and any other error end the loop with their exit code;
  - `MAX_ATTEMPTS` (default 20) and `RETRY_SLEEP` (default 30 s);
  - each wrong-GPU attempt is still logged in `runs/suite_attempts.jsonl`.
- Tests (`tests/test_run_suite.py`, with a fake interpreter returning scripted exit codes): retries only on 3, stops on other codes, gives up after `MAX_ATTEMPTS`, rejects bad arguments, and the exit code matches `run_suite.WRONG_GPU_EXIT`.

## 2026-12-04 (night, last): back to the A10 for good

No A10G could be obtained reliably on Modal: the cloud pin is rejected, and after one successful `modal shell --gpu A10G` probe no A10G was found for the suite (ledger rows 27–28). No other Modal GPU is closer to the RTX 3090:
- L4 and L40S are Ada (sm_89) with a very different compute/bandwidth balance;
- A100 and newer are far off.

The A10 is the only one with the 3090's chip family and compiler target (sm_86).

- `experiments/suites/a10g_suite01.json` removed; `a10_suite01.json` restored as in `7be7134` (guard NVIDIA A10 at 150 W, Modal default `gpu="A10"`, 29 steps, dry run OK).
- The A7 caveat of row 25 is handled on the A10 by the Triton-only reference variants (step `s0_mlp_inductor_triton`, `mlp` arm `fwdbwd_reference_triton_gemms`).
- Plan 02 and README restored to their A10 text, with the reason added; ledger rows 24–25 updated, row 28 added.
- `modal_profile.py suite` keeps the optional `modal` block (`gpu`, `cloud`); no plan uses it.

## 2026-12-04 (night, later): request the A10G by name

- The first launch failed before starting (ledger row 27): Modal rejected `cloud="aws"` ("Pinning cloud aws not supported").
- A probe outside the repo, `modal shell --gpu A10G`, got an **NVIDIA A10G at 300 W** (one sample).
- `a10g_suite01.json` now uses `"modal": {"gpu": "A10G"}` with no cloud pin. The guard is unchanged: any other GPU stops the suite before any step.
- Plan 02 (section R), README and ledger rows 24 and 27 are updated.

## 2026-12-04 (night): agreed, the development ledger is based on the A10G

After the revert to the A10, we reviewed the evidence together and agreed to base the clean development ledger on the A10G. This time it is an agreed decision; the previous entry's revert was right, because the switch had not been agreed.

Why the A10G is the closest available match to the RTX 3090 (ledger row 25; plan 02, section R):
- the same autotune choices for the MLP GEMMs (Triton templates; the A10 picks cuBLAS);
- closer achieved GEMM throughput (`da`: 3090 ≈ 76, A10G ≈ 68, A10 ≈ 87 TFLOP/s);
- closer end-to-end speed (0.87× vs 0.83× the 3090's tokens/s) and compile time (first update 326 s vs 319 s on the 3090).

Limits:
- its memory bandwidth (≈ 600 GB/s) equals the A10's, not the 3090's 936 GB/s;
- the A10G evidence is one run (run 8).

Changes:
- `experiments/suites/a10_suite01.json` → `a10g_suite01.json`: guard `NVIDIA A10G` at 300 W, Modal `gpu="A10"`, `cloud="aws"`, 29 steps.
- The GPU request is unverified: a wrong GPU stops the suite before any step (exit 3, nothing written).
- The Triton-only reference variants stay as a cross-check.
- Plan 02 (section R, step 0, gate 1, budget), README and ledger rows 24–25 are updated.

## 2026-12-04 (late): correction, the suite runs on the A10

The previous entry moved the suite to an A10G (`modal: {gpu: A10, cloud: aws}`). That was my decision, not an agreed one, and it was wrong for this project: **the A10 is the only development GPU.** The A10G suite was never run.

- `experiments/suites/a10g_suite01.json` → `a10_suite01.json`: GPU guard `NVIDIA A10`, 150 W, no `modal` block, 29 steps.
- The row-25 caveat stays: for `da = dy·W2` the A10 picks cuBLAS while the RTX 3090 picks a Triton template, so the A10 default reference cannot show whether Inductor already fuses the ReLU² backward on the 3090. It is now handled **on the A10**:
  - `microbench --case mlp-inductor --gemm-backends TRITON` reproduces the 3090's GEMM choice; suite step `s0_mlp_inductor_triton`, next to the default `s0_mlp_inductor`;
  - the `mlp` case has a new arm, `fwdbwd_reference_triton_gemms`, so gate 1 compares the fused MLP against both references. The Triton-only reference is the one that predicts the 3090.
- `modal_profile.py suite` still accepts an optional `modal` block (`gpu`, `cloud`), but no plan uses it.
- Plan 02 (section R, step 0, gate 1, budget), README and ledger rows 24–25 are updated accordingly.

## 2026-12-04 (evening): plan 02 reviewed; A5, A6, A7a implemented; suite moved to the A10G and extended

Status: **implemented and checked on CPU (ledger rows 25, 26); no GPU run.** `experiments/suites/a10g_suite01.json` (28 steps) is ready to launch.

### Plan 02 review (`experiments/02_kernel_fusions/PLAN.md`, section R)

The plan had been written before ledger rows 14–24. Corrections:
- Run 8 was an **A10G**: its autotune table, timings and the A7b long-K figures are A10G numbers.
- The `bench` subcommand is replaced by `microbench` steps in one-GPU suites.
- P1 is done; P2 is now a suite step.
- The noise figure is ≈ 4% (rows 6 vs 19), and the A10 update time is ≈ 2.4 s (A7 ≈ 2.5%, not 2.6%).
- Decision: smoke data for every A/B screen, canonical corpus only for the final 3090 runs (section 1.5). The work per update does not depend on the data (the 3090 reference never escalated a softmax width); A1 needs the compressed schedule; correctness is tested in-process.

**Step 0, task 1 (ledger row 25) changes the GPU for development.** For `da = dy·W2`:
- the A10 always picks cuBLAS, so the reference cannot fuse the ReLU² backward there;
- the **A10G and the RTX 3090 reference pick a Triton template**, so Inductor may already fuse it on the target GPU.

An A10 would overstate A7. The suite therefore runs on an A10G (`modal: {gpu: A10, cloud: aws}`), and step 0, task 2 (`mlp-inductor`) answers there whether Inductor already fuses.

### A7a: fused ReLU² backward (`fused_mlp.py`, `--mlp-backend fused`, `MLP_BACKEND=fused`)

- One Triton GEMM computes `da = dy·W2` and applies `where(h <= 0, 0, bf16(bf16(da)·2h))` in its epilogue, so `da` never goes to memory.
- Autotuning uses 5 configs: the A10G's best templates, including the 3090 winner.
- It is exposed as `torch.library.triton_op("miniple::relu2_grad_mm")` and used by an `autograd.Function` whose forward runs the reference ops and saves the same tensors.
- Active only with gradients enabled; non-CUDA and FP32 inputs fall back to the reference composition.
- `model.py` has one branch in `ReLU2MLP.forward`.

### A6: interleaved RoPE without `cat` (`rope_pairswap.py`, `--rope-impl pairswap`, `ROPE_IMPL=pairswap`)

- `y = x·cos2 + swap_pairs(x)·sin2`: the same interleaved convention, two new non-persistent buffers, training mode only.
- `RotaryEmbedding` gets an `impl` argument.
- **Finding:** the op is bit-identical, forward and backward, but its backward keeps the incoming gradient's memory layout, so later weight-gradient reductions add in another order (row 26). A6 is therefore recorded as a reduction-order change, not a bit-identical one.

### A5: sink gradient from FlashAttention's row sum (`--attn-sink-rowsum flash`, `ATTN_SINK_ROWSUM=flash`)

`attention_sinks.py` now keeps `softmax_d` (rowsum(dO·O), [B, H, round128(T)]), which `_flash_attn_backward` already returns. When the flag is on and dropout is 0, it uses `softmax_d[:, :, :T]` instead of recomputing the sum. The forward is unchanged.

### Wiring and tooling

- New fields `mlp_backend`, `rope_impl`, `attn_sink_rowsum` in `MiniPLEConfig`. They are validated, saved in checkpoints and **must match on resume**; old configs load with the defaults.
- New `train.py` flags. The launcher variables are in the shared block of `train.sh` and `profile.sh`; `check_starter.py` asserts they are absent from the default command.
- `scripts/microbench.py`: new cases `mlp-inductor`, `mlp`, `rope` and `sink`; timing and memory are shared by all cases.
- `scripts/run_suite.py`:
  - a `unittest` step kind (log stored);
  - `requires`: a step is skipped unless its required steps succeeded;
  - validation of `modal` options and of `microbench` arguments in the dry run;
  - a variable-to-flag table for all Track C options.
- `modal_profile.py suite` passes the plan's `gpu`/`cloud` to `with_options`.
- Dev tool: `triton==3.4.0` in the local `.venv` (test-only, like ruff), for the kernel interpreter test.

### Tests (CPU: 131 run, all pass; 10 skipped: CUDA-only)

- `test_fused_mlp.py`:
  - fallback against FP64, including h ≤ 0, −0.0, NaN and inf;
  - BF16 two-step rounding;
  - fused MLP bit-identical to `ReLU2MLP` in FP32 and BF16 autocast;
  - whole model bit-identical in eager and `aot_eager`;
  - Triton interpreter kernel test (FP16);
  - CUDA: kernel error ≤ the reference composition's error against FP64 at the reference shape, and the compiled fused MLP with `fullgraph=True` within the reference's own compiled-vs-eager difference.
- `test_rope_pairswap.py`: bit-identity, including a transposed incoming gradient; an independent FP64 complex rotation; the pair convention; eval mode runs the reference; state_dict and config checks.
- `test_attention_sink_rowsum.py`:
  - against an independent FA2 stub, the adapter matches the SDPA sink path with the flag on and off (with and without head-dim padding, global and local windows);
  - 128-padding is never read; dropout falls back to the recomputed sum;
  - CUDA: real FlashAttention against SDPA.
- `test_microbench.py`: code-inspection helpers, plus a CUDA run of each case. `test_run_suite.py`: `requires` and skipping, the variable table, microbench argument checks.

### Suite `a10g_suite01` (28 steps, about 4.2 h plus cool-downs, timeout 10 h)

1. `gpu_unit_tests`, required by every A5–A7 step.
2. The re-runs of rows 6–9 and 14–21 and the A2 microbenchmark.
3. Step 0 (`mlp-inductor`).
4. The A7, A6 and A5 microbenchmarks.
5. Eight end-to-end runs in ABCD DCBA order (two reference arms).
6. One trace with all three flags.

If no A10G is available, the plan's `fallback` describes the A10 variant and how A7 results must then be labelled.

## 2026-12-04 (later): A1 control fix, one-GPU experiment suites, microbenchmarks

Status: **implemented and checked on CPU; no GPU run.** The first suite (`experiments/suites/a10_suite01_rerun.json`) is prepared but not launched. It waits for the fixes to the problems caused by runs landing on different GPUs.

### Fix: the default compiled path is the reference again (A1)

**Problem (ledger rows 14, 23).** In `3b4fbb1` the loss code had moved from `forward` into a new `_head` method. Under `torch.compile` the graph break then fell at the `_head` call, so the decoder graph no longer contained the candidate gather. The math was unchanged, but compilation was not: the "control" recompiled in ≈ 31 s instead of ≈ 140–196 s, so it was not the reference. The CPU bit-identity check had used `--no-compile` and missed it.

**Change.**
- `model.py`: `forward` has the reference code again (no `_head`), plus one optional argument `hidden: torch.Tensor | None = None`. When given, the decoder is skipped. With the default `None` the compiled graph is identical to the reference.
- `split_compile.py`: computes `hidden` with the compiled decoder and calls the uncompiled `model(..., hidden=hidden)`.

**Checks (CPU).**
- The Dynamo graphs of the default path are identical to `6c423d4` over widths 20 → 28 → full; the same harness detects the `3b4fbb1` regression (6 graphs instead of 3).
- `ReferenceGraphStructureTests` keeps this check permanently; it fails on `3b4fbb1`.
- The `--no-compile` smoke run is still bit-identical to `6c423d4`: metrics and all checkpoint tensors.

### New: `scripts/run_suite.py`, experiment suites on one GPU

**Why.** Every Modal run so far landed on a different physical GPU, and once on an A10G instead of an A10. Identical runs differed by ≈ 4%, more than most of the effects we want to measure (ledger notes).

**What it does.** It runs a committed JSON plan (`experiments/suites/`) sequentially in one process on one GPU:
- It checks the GPU model and power limit first. On a mismatch it stops without running or writing anything (exit 3), so the user can restart the same suite.
- The idle GPU settles for 180 s; its temperature then becomes the baseline for that GPU.
- Before each step it checks that the GPU UUID is unchanged and waits, polling and capped, until the temperature is within the tolerance of the baseline. It only reads temperatures and never changes clocks or power.
- Each step gets a fresh output directory and a cold compiler cache.
- `suite.json` records the GPU, the baseline and, for each step, the temperatures, cool-down wait, times and exit code.

Steps are `profile` (a `profile.sh` run) or `microbench`. A `--dry-run` mode validates the plan and the `train.py` flags without a GPU.

**Modal.** `python scripts/modal_profile.py suite <plan>` validates the plan locally and requires a clean, committed tree. It then runs the whole suite in one container: the data is copied once, each step is saved to the runs volume as soon as it finishes, and `runs/<suite>/` is downloaded at the end. The time limit comes from the plan. Wrong-GPU attempts are logged in `runs/suite_attempts.jsonl`.

### New: `scripts/microbench.py`, steady-state microbenchmarks

- All arms run in one process.
- After a warm-up per arm, the arms are timed in rounds with a rotating order, so slow drift is spread over all arms.
- Timing uses CUDA events with a synchronize per iteration; the output is median, IQR, per-round medians and peak/transient memory.
- Results are labelled as steady-state microbenchmarks, never as end-to-end time.
- First case, `loss-head` (A2): it calls `MiniPLE.forward` with a precomputed `hidden`. It therefore times exactly the training loss-head path (gather, cast, Liger forward and backward, `/grad_accum`) for each width and `chunk_mem_const`.

### Tests

- `tests/test_run_suite.py` (17 tests: fake GPU, clock and steps):
  - plan validation, including that committed plans are valid;
  - `nvidia-smi` parsing and wrong-model / wrong-power-limit detection;
  - cool-down: reaching the baseline, the cap, and no wait when already cool;
  - full runs: wrong GPU runs and writes nothing, baseline after settling, step order, UUID change stops the suite, failed steps are recorded, output directories are never reused;
  - environment and command construction, and the dry run.
- `tests/test_microbench.py`: statistics against hand-computed values, rotation, warm-up and interleaving order, and fresh output paths. A CUDA test (skipped on CPU) runs a small loss-head benchmark.
- 98 tests pass on CPU (3 skipped: CUDA). `check_starter.py` and `verify_artifacts.py` pass. `ruff` is clean on new files; no new findings in `model.py` or `train.py`.

### Suite 01 (prepared, not run)

`experiments/suites/a10_suite01_rerun.json` re-runs every GPU experiment so far on one A10, for a clean ledger:
- the reference sync and trace profiles (ledger rows 6, 7, 9);
- A1 control and split, two of each, alternating;
- A2 with C ∈ {1, 4, 8} in the full phase and at P=10,240 (in reverse order);
- the A2 loss-head microbenchmark (widths 10,240 / 14,336 / 32,768 × C ∈ {1, 4, 8}).

Three same-GPU pairs double as run-to-run noise measurements. Estimated time: 2.2–4.7 h; timeout 5.5 h.

## 2026-12-04: code review items A1, A2, A3 (`experiments/CODE_REVIEW.md`)

Status: **implemented; checked on CPU only.** There has been no GPU run yet, so there are no speed numbers. All three options are **off by default**. With no new environment variables, `scripts/train.sh` and `scripts/profile.sh` produce exactly the reference command, and the reference code path runs (bit-identity checked on CPU, ledger row 10). The changes are uncommitted, on top of `6c423d4`.

Order agreed: A1, then A2, each with its own tests and ledger row. A3 is implemented but stays a **separate, later experiment**. It is a training change and must not be mixed into the A1/A2 comparison.

### A1: compile only the decoder (`--split-compile`, `SPLIT_COMPILE=1`)

**Why.** `torch.compile(raw_model)` compiles the whole of `MiniPLE.forward`, including the sampled-softmax candidate `index_select`. Dynamo guards on the shape of `sampled_candidates` (or on it being `None`). Each softmax-width change (P = 10,240 → 14,336 → full vocabulary) therefore recompiles the whole decoder with max-autotune. Run 8 measured ≈ 140 s + 195 s on the A10; the review estimates ≈ 131 s + 183 s for the 3090 reference.

**What changed.**
- `model.py`: the code after `hidden = self._decoder(input_ids)` in `forward` moved, unchanged, into a new method `MiniPLE._head(hidden, targets, return_logits, sampled_candidates, sampled_targets)`. `forward` now returns `self._head(self._decoder(input_ids), ...)`. The compiled reference `forward` still traces through `_head`.
- New `split_compile.py`: `SplitCompiledModel(model, mode, backend)` compiles only `model._decoder` (`dynamic=False`, same mode) and calls `model._head` eagerly. The head is the reshape, the candidate gather, the cast and the Liger call, which was already excluded from Dynamo. The head contains nothing compiled, so a width change recompiles nothing.
- `train.py`: new `--split-compile` flag; it requires `--compile`. When set, `SplitCompiledModel(raw_model, args.compile_mode)` replaces `compile_training_model(...)`. Validation still runs eagerly on `raw_model`. The flag is an execution detail: it is stored only in the run args, and it may change on resume.

**Math.** Identical. The gather is exact, the cast is deterministic and the candidate indices are unique (no duplicate atomic adds in the backward), so the result should be bit-identical. On the GPU, small differences are acceptable if they come from fusion near the compile boundary, but they must be recorded.

**Trade-off still to measure.** The gather and cast (2 small kernels) and their backward now run eagerly every microbatch instead of inside the compiled graph.

### A2: Liger chunk budget (`--liger-chunk-mem-const N`, `LIGER_CHUNK_MEM_CONST=N`)

**Why.** Liger sizes its chunks to bound the transient logits to about BT×H elements (`chunk_mem_const=1`). At full vocabulary that means 40 chunks per microbatch (BT = 40,960, H = 640). Each chunk re-reads the weight and reads and writes the FP32 `grad_weight` (review estimate: ≈ 10 GB of traffic per microbatch, ≈ 50 ms per update in the full phase).

**What changed.**
- `model.py`: new config field `MiniPLEConfig.liger_chunk_mem_const` (default 1, must be a positive int), next to `ce_chunk_size`. In `_liger_linear_ce`, the configured value is used only when `self.training` is true. If it is not 1, the code calls `liger_kernel.transformers.functional.liger_fused_linear_cross_entropy(..., chunk_mem_const=N)`. The Liger 0.8.4 module class accepts `accum_dtype` but not `chunk_mem_const`. With N = 1, or in eval mode, the reference module call is used unchanged.
- **Validation stays at 1.** `evaluate()` already calls `model.eval()`, and `scripts/evaluate_loss.py` uses eval mode too, so the scoring path is unchanged. This matters near the target, which the reference reaches only at its last evaluation. Under `no_grad` the larger chunk would save almost nothing anyway.
- `train.py`: new `--liger-chunk-mem-const` flag (default 1, must be positive), copied into `cfg` and saved in `model_config`. **It must match the checkpoint on resume**, because it changes training rounding. A mismatch raises an error, like the other resume checks. Checkpoints from before this change resume as 1.

Chunks per microbatch (BT = 40,960, H = 640), computed with Liger 0.8.4's formula:

| width | C=1 | C=4 | C=8 |
|---|---|---|---|
| P = 10,240 | 10 | 3 | 2 |
| P = 14,336 | 20 | 5 | 3 |
| V = 32,768 | 40 | 10 | 5 |

Largest transient logits buffer at C=4: ≈ 268 MB at full vocabulary, ≈ 335 MB at P = 10,240 (16,384 × 10,240 in BF16). Both fit in the free memory: 19.25 of 22.5 GiB used on the A10, ≈ 4.7 GiB free on the 3090. At C=8 the buffer reaches ≈ 670 MB at P = 10,240, so watch memory there.

**Math.** Equivalent. Per-row losses are unchanged apart from effects of the different matmul shapes. The order in which chunk partial sums are added into `grad_weight` changes.

### A3: FP32 sampled-softmax weight (`--sampled-fp32-weight`, `SAMPLED_FP32_WEIGHT=1`), separate experiment

**Why.** In the sampled path, `model.py` casts the gathered rows to BF16 before Liger, so Liger's `grad_weight` is BF16. The full-vocabulary path passes the FP32 leaf weight and accumulates in FP32. The two phases therefore use different gradient precision.

**Why not `accum_dtype=torch.float32` (the review's suggestion).** I checked on CPU that the autograd engine casts a gradient back to its input's dtype. With `accum_dtype` alone, one BF16 rounding would remain at the `.to(bf16)` boundary. The flag instead **removes that cast**. The FP32 rows go to Liger exactly as in the full-vocabulary path, which the reference run already exercises (autocast inside Liger, FP32 `grad_weight` on the `addmm` fast path).

**What changed.**
- `model.py`: new config field `MiniPLEConfig.sampled_fp32_weight` (default `False`, must be a bool; `TypeError` otherwise). When set, the `.to(hidden.dtype)` of the gathered rows is skipped.
- `train.py`: new `--sampled-fp32-weight` flag, copied into `cfg`. **It must match the checkpoint on resume.**

**Math.** **This changes training numerics (more precise).** The forward is unchanged, because autocast rounds the FP32 rows to BF16 for the matmul. Cost: an FP32 gather of 26 MB instead of 13 MB at P = 10,240, plus a cast in every chunk (well under 1 ms per microbatch). It needs its own labelled ablation. Whether it goes into the final Track C candidate will be decided after that ablation.

### Launchers and docs

- `scripts/train.sh` and `scripts/profile.sh` share the same block of opt-in environment variables (`SPLIT_COMPILE=1`, `LIGER_CHUNK_MEM_CONST=N`, `SAMPLED_FP32_WEIGHT=1`), placed between marker comments. Each variable adds its flag only when set. `train.sh` still forwards only `--resume`.
- `scripts/check_starter.py`: also asserts that none of the three flags appears in the default command, and unsets the three variables for its mock launch. It still passes.
- `README.md`: an options table (variable, flag, effect, math, resume rule) and `split_compile.py` in the repository map.

### Tests

`tests/test_track_c_loss_head.py` (new):
- A1 (CPU, `aot_eager`):
  - Loss, every parameter gradient and the logits are **bit-identical** (`torch.equal`) to the uncompiled reference `forward`, on both the sampled and full paths.
  - Three AdamW updates with 2 accumulated microbatches each, crossing widths 20 → 28 → full vocabulary, end with bit-identical parameters.
  - A counting Dynamo backend shows the decoder is compiled **once** across the width changes. The control, compiling the whole model, gives 3 graphs.
- A2: with Liger mocked, N = 1 uses the reference module. In training mode, N > 1 calls the functional with `chunk_mem_const=N`. In eval mode the module is used. Also covered: config validation, and old checkpoint configs loading with the defaults.
- A3 (CPU, BF16 autocast): without the flag the loss receives BF16 rows; with it, FP32 rows.
- CUDA + Liger only (**skipped here, not yet run**):
  - Liger loss and weight gradient at C = 1 (64 chunks) and C = 4 (16 chunks) match an unfused FP64 reference.
  - A3: the forward loss is identical with and without the flag. Without it, every sampled-row gradient is exactly representable in BF16. With it, the gradient is at least as close to FP64.

`tests/test_profiling.py`:
- The launcher-flag comparison now accounts for the shared `${track_c_args[@]}` placeholder.
- New test: the option block is identical in both launchers, adds nothing when unset and the correct flag for each variable.
- The default-flag test also checks the three new defaults.

### Checks run (CPU, this machine: torch 2.8.0+cpu, no Liger or flash-attn)

- `python -m unittest discover -s tests`: 74 tests OK, 2 skipped (CUDA/Liger).
- `python3 scripts/check_starter.py`: PASS. `python3 scripts/verify_artifacts.py --checkpoints none`: PASS.
- `ruff check` and `ruff format` are clean on the new files. `model.py`, `train.py`, `tests/test_profiling.py` and `scripts/check_starter.py` have no new `ruff check` findings compared with `6c423d4`.
- **Bit-identity smoke run** (ledger row 10): CPU smoke data, 24 updates crossing P = 10,240 → 14,336 → full, all options off, run from a `6c423d4` worktree and from this tree. All 13 `metrics.jsonl` rows are identical, and the model and optimizer tensors are bit-identical in all three checkpoints.

### Fix after the first GPU check (ledger row 13)

On Modal, with Liger installed, `MiniPLE._liger_ce` is a registered child `nn.Module`. The 3 A2 dispatch tests assigned a `Mock` to it, which `nn.Module.__setattr__` rejects with `TypeError`. Locally `_liger_ce` is `None`, so this was hidden. The tests now register a small `nn.Module` stub, after first registering a module so the CPU run follows the same rules as the GPU. Only test code changed.

### Compatibility

- Old checkpoints load: missing config keys take their defaults. Evaluation and generation read the config from the checkpoint and need no changes.
- New checkpoints have two extra `model_config` keys, which the reference source (`ab78ea34`) would reject in `MiniPLEConfig(**config)`.

### Next steps (GPU budget needed)

1. Run the two CUDA tests on the GPU.
2. A1 (ledger row 11): A10 pilot with `SPLIT_COMPILE=1`, 120 updates crossing both P switches, against a matched full-compile run. Check that loss and gradients are equal, and that the switch stalls drop from ≈ 140/195 s to a few seconds.
3. A2 (ledger row 12): steady-state loss-head microbenchmark at C ∈ {1, 4, 8} for each width, with peak memory, then a sync-profiled pilot in the full phase compared with run 9.
4. A3: a separate labelled ablation, later.
