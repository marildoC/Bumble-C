"""Select the best healthy LR from the short bracket and run the 4,000-update arm.

Called by the ``l_cand`` step of ``experiments/suites/rtx3090_step2c_final.json``:
1. Summarizes the 1,500-update short bracket in ``--suite-dir`` and calls the
   pre-registered ``check_step2c_final.select_best_short_lr``.
2. Writes ``<step_dir>/selected_lr.json`` with the full selection audit trail.
3. Launches ``bash scripts/profile.sh`` for 4,000 real updates (cooldown
   3,000 -> 4,000, strictly before the 9,155 mixture boundary) on the verified
   Step 2a stack (A11 d4 + M1, eager BF16 validation) with the chosen LRs, then
   cleans ``compiler_cache/`` to bound disk usage.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))

import check_step2b_eff
import check_step2c_final
import run_suite

STEP2A_BASE_ENV: dict[str, str] = {
    "PROFILE_MODE": "off",
    "EVAL_INTERVAL": "250",
    "SAVE_INTERVAL": "1000",
    "FORCE_CANDIDATES": "-1",
    "DTYPE": "fp16",
    "FP16_ACCUM": "1",
    "LIGER_FP16_MODE": "bf16",
    "EVAL_DTYPE": "bf16",
    "MLP_BACKEND": "fused_fp16acc",
    "SPLIT_COMPILE": "1",
    "LIGER_CHUNK_MEM_CONST": "8",
    "ATTN_SINK_ROWSUM": "flash",
    "NORM_BACKEND": "fused",
    "TORCHINDUCTOR_COMPILE_THREADS": "8",
}


def build_long_env(
    selection: dict,
    *,
    data_dir: Path,
    out_dir: Path,
    max_steps: int = check_step2c_final.LONG_FINAL_STEP,
    decay_start: int = 3000,
    decay_end: int = check_step2c_final.LONG_FINAL_STEP,
    python_bin: str = sys.executable,
) -> dict[str, str]:
    """Build the ``scripts/profile.sh`` environment for the long-horizon arm."""
    env = dict(STEP2A_BASE_ENV)
    env.update(
        MAX_STEPS=str(max_steps),
        LR_DECAY_START_STEP=str(decay_start),
        LR_DECAY_END_STEP=str(decay_end),
        MUON_LR=f"{float(selection['muon_lr']):g}",
        OUT_DIR=str(out_dir),
        DATA_DIR=str(data_dir),
        PYTHON=python_bin,
        COMPILE_CACHE="cold",
    )
    adamw_lr = float(selection["adamw_lr"])
    if not math.isclose(adamw_lr, check_step2c_final.REF_ADAMW_LR, rel_tol=1e-9):
        env["ADAMW_LR"] = f"{adamw_lr:g}"
    return env


def run_selected_long_arm(
    suite_dir: Path,
    step_dir: Path,
    data_dir: Path,
    *,
    max_steps: int = check_step2c_final.LONG_FINAL_STEP,
    decay_start: int = 3000,
    decay_end: int = check_step2c_final.LONG_FINAL_STEP,
    dry_run: bool = False,
    runner=subprocess.run,
) -> tuple[int, dict]:
    short_summary = check_step2b_eff.build_summary(
        suite_dir,
        check_step2b_eff.DEFAULT_CE_PER_PERCENT,
        final_step=check_step2c_final.SHORT_FINAL_STEP,
        controls=check_step2c_final.SHORT_CONTROLS,
        arm_prefix="s_",
    )
    selection = check_step2c_final.select_best_short_lr(short_summary)
    run_dir = step_dir / "run"
    env = build_long_env(
        selection,
        data_dir=data_dir,
        out_dir=run_dir,
        max_steps=max_steps,
        decay_start=decay_start,
        decay_end=decay_end,
    )
    step_dir.mkdir(parents=True, exist_ok=True)
    record = {**selection, "profile_env": env}
    (step_dir / "selected_lr.json").write_text(json.dumps(record, indent=2) + "\n")
    print(f"Selected long-horizon LR: {selection['reason']}", flush=True)
    print(
        f"  MUON_LR={env['MUON_LR']} ADAMW_LR={env.get('ADAMW_LR', '6e-4 (default)')}",
        flush=True,
    )
    if dry_run:
        from check_starter import parser_defaults

        argv = run_suite.train_argv_for_step({"env": env}, str(data_dir))
        parser_defaults("train.py", argv)
        print("dry run: OK", flush=True)
        return 0, record
    try:
        res = runner(
            ["bash", "scripts/profile.sh"],
            cwd=ROOT,
            env={**os.environ, **env},
            check=False,
        )
        return int(res.returncode), record
    finally:
        run_suite.cleanup_step_cache(run_dir)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--suite-dir", type=Path, required=True)
    parser.add_argument("--step-dir", type=Path, required=True)
    parser.add_argument("--data-dir", type=Path, default=Path("data/ultrafineweb_3b"))
    parser.add_argument(
        "--max-steps", type=int, default=check_step2c_final.LONG_FINAL_STEP
    )
    parser.add_argument("--decay-start", type=int, default=3000)
    parser.add_argument(
        "--decay-end", type=int, default=check_step2c_final.LONG_FINAL_STEP
    )
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args(argv)
    code, _ = run_selected_long_arm(
        args.suite_dir,
        args.step_dir,
        args.data_dir,
        max_steps=args.max_steps,
        decay_start=args.decay_start,
        decay_end=args.decay_end,
        dry_run=args.dry_run,
    )
    return code


if __name__ == "__main__":
    sys.exit(main())
