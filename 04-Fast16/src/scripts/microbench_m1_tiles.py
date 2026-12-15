"""Steady-state microbenchmark of the M1 / M1-E Triton GEMMs (CUDA, ledger row 85).

Not end-to-end training time. Protocol of ``scripts/microbench.py`` (warm-up
per arm, rotated rounds, CUDA events with a synchronize per sample; its helpers
are reused), under A11 numerics (cuBLAS FP16 accumulation, ``fp16_accum.py``),
at the reference shape: 40,960 rows, d_model 640, d_ff 3,072.

A sample runs ``--inner`` back-to-back launches and is reported per launch, so
the GPU stays busy after the first launch and the host's launch latency is
not counted (as in the model, where launches are queued ahead). The
``single_*`` arms time one launch per sample, the protocol of row 84, whose
CUDA events also include the eager launch latency.

Arms, for the forward (``fwd``: h = x W1ᵀ, stores h and relu(h)²) and the
backward (``bwd``: da = dy W2, stores dh) GEMM:
  cublas            cuBLAS GEMM alone (writes only h or da)
  m1_op             M1's op as the eager path runs it (six-config autotuner)
  m1_s4w4, m1_s3w4  M1's kernel at a fixed config (BM128 BN128 BK32, 4 or 3 stages)
  even_op           M1-E's op (EVEN path, two-config autotuner): the candidate
  even_s{2,3,4}w4, even_s{3,4}w8   M1-E's kernel, EVEN path, fixed config
  plain_s{3,4}w4    M1-E's kernel with the diagnostic PLAIN epilogue: the
                    Triton GEMM alone (writes only the GEMM output)
  even_s4w4_G{1,4,16,32,col}  tile order: GROUP_M 1 is row-major, col is
                    column-major (GROUP_M = number of row blocks); G8 is even_s4w4
  single_*          one launch per sample (row 84 protocol)

Facts: the first-call time and memory of each autotuned op (autotuning runs
then), the steady transient memory of one call, each autotuner's choice and
its per-config timings, and output equality between the variants.

Usage:
  python scripts/microbench_m1_tiles.py --out runs/bench/microbench.json
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from collections.abc import Callable
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

import microbench

DIRECTIONS = ("fwd", "bwd")
GROUPS = (1, 4, 16, 32, "col")
TIMING_KEYS = ("median_ms", "q1_ms", "q3_ms", "iqr_ms", "min_ms", "max_ms")


def tile(stages: int, warps: int, group: int = 8) -> dict:
    return {
        "BLOCK_M": 128,
        "BLOCK_N": 128,
        "BLOCK_K": 32,
        "GROUP_M": group,
        "num_stages": stages,
        "num_warps": warps,
    }


def column_major_group(rows: int, block_m: int = 128) -> int:
    """GROUP_M that makes the grouped order column-major: one group of all rows."""
    return -(-rows // block_m)


def arm_plan(rows: int) -> dict[str, dict]:
    """name -> {direction, kind, config, single} for every arm."""
    plan = {}
    for d in DIRECTIONS:
        plan[f"cublas_{d}"] = {"direction": d, "kind": "cublas"}
        plan[f"m1_op_{d}"] = {"direction": d, "kind": "m1_op"}
        plan[f"even_op_{d}"] = {"direction": d, "kind": "even_op"}
        for stages in (4, 3):
            plan[f"m1_s{stages}w4_{d}"] = {
                "direction": d,
                "kind": "m1",
                "config": tile(stages, 4),
            }
            plan[f"plain_s{stages}w4_{d}"] = {
                "direction": d,
                "kind": "plain",
                "config": tile(stages, 4),
            }
        for stages, warps in ((4, 4), (3, 4), (2, 4), (3, 8), (4, 8)):
            plan[f"even_s{stages}w{warps}_{d}"] = {
                "direction": d,
                "kind": "even",
                "config": tile(stages, warps),
            }
        for group in GROUPS:
            value = column_major_group(rows) if group == "col" else group
            plan[f"even_s4w4_G{group}_{d}"] = {
                "direction": d,
                "kind": "even",
                "config": tile(4, 4, value),
            }
        for name in ("cublas", "m1_op", "even_op", "m1_s4w4"):
            plan[f"single_{name}_{d}"] = {**plan[f"{name}_{d}"], "single": True}
    return plan


def per_call(summary: dict, calls: int) -> dict:
    """Divide every time of a ``run_interleaved`` summary by the launches per sample."""
    result = dict(summary)
    for key in TIMING_KEYS:
        result[key] = summary[key] / calls
    result["round_medians_ms"] = [v / calls for v in summary["round_medians_ms"]]
    result["launches_per_sample"] = calls
    return result


def repeat(fn: Callable[[], object], calls: int) -> Callable[[], None]:
    def step() -> None:
        for _ in range(calls):
            fn()

    return step


def autotuner_facts(tuner) -> dict:
    """Choice and per-config timings [median, p20, p80] of a Triton autotuner."""
    timings = getattr(tuner, "configs_timings", None) or {}
    return {
        "choice": {str(k): str(v) for k, v in getattr(tuner, "cache", {}).items()},
        "configs_timings_ms": {str(k): list(v) for k, v in timings.items()},
        "bench_time_s": getattr(tuner, "bench_time", None),
    }


def build(args):
    """Inputs, launch callables per arm and the first-call facts (CUDA)."""
    import torch

    import fp16_mlp
    import fp16_mlp_even
    from model import MiniPLEConfig

    cfg = MiniPLEConfig()
    torch.manual_seed(args.seed)
    m, k, n = args.rows, cfg.d_model, cfg.d_ff
    x = torch.randn(m, k, device="cuda").half()
    w1 = (torch.randn(n, k, device="cuda") * 0.02).half()
    dy = torch.randn(m, k, device="cuda").half()
    w2 = (torch.randn(k, n, device="cuda") * 0.02).half()
    h = torch.randn(m, n, device="cuda").half()
    out = {name: torch.empty_like(h) for name in ("h", "a", "dh")}
    m1_kernel = fp16_mlp._relu2_gemm_kernel
    even_kernel = fp16_mlp_even._relu2_gemm_even_kernel

    ops = {
        ("m1_op", "fwd"): lambda: fp16_mlp.fc1_relu2(x, w1),
        ("m1_op", "bwd"): lambda: fp16_mlp.relu2_grad(dy, w2, h),
        ("even_op", "fwd"): lambda: fp16_mlp_even.fc1_relu2(x, w1),
        ("even_op", "bwd"): lambda: fp16_mlp_even.relu2_grad(dy, w2, h),
        ("cublas", "fwd"): lambda: torch.mm(x, w1.t()),
        ("cublas", "bwd"): lambda: torch.mm(dy, w2),
    }

    def fixed(kind: str, direction: str, config: dict) -> Callable[[], None]:
        even = fp16_mlp_even.is_even(m, n, k, config)
        if kind == "m1" and direction == "fwd":
            return lambda: fp16_mlp.launch_fc1_relu2(
                x, w1, out["h"], out["a"], kernel=m1_kernel, **config
            )
        if kind == "m1":
            return lambda: fp16_mlp.launch_relu2_grad(
                dy, w2, h, out["dh"], kernel=m1_kernel, **config
            )
        plain = kind == "plain"
        if direction == "fwd":
            return lambda: fp16_mlp_even.launch_fc1_relu2(
                x, w1, out["h"], out["a"], even=even, plain=plain,
                kernel=even_kernel, **config,
            )  # fmt: skip
        return lambda: fp16_mlp_even.launch_relu2_grad(
            dy, w2, h, out["dh"], even=even, plain=plain,
            kernel=even_kernel, **config,
        )  # fmt: skip

    # First calls of the autotuned ops, before anything else touches them.
    first_calls = {}
    for (kind, direction), fn in ops.items():
        if kind == "cublas":
            continue
        record = {}
        for label in ("first", "second"):
            torch.cuda.synchronize()
            base = torch.cuda.memory_allocated()
            torch.cuda.reset_peak_memory_stats()
            start = time.perf_counter()
            fn()
            torch.cuda.synchronize()
            record[f"{label}_call_s"] = time.perf_counter() - start
            peak = torch.cuda.max_memory_allocated()
            record[f"{label}_transient_gib"] = (peak - base) / 2**30
        first_calls[f"{kind}_{direction}"] = record
    facts = {
        "first_calls": first_calls,
        "autotuners": {
            "m1": autotuner_facts(fp16_mlp._relu2_gemm_autotuned),
            "even": autotuner_facts(fp16_mlp_even._relu2_gemm_even_autotuned),
        },
        "output_bytes_gib": h.numel() * h.element_size() / 2**30,
    }

    launches = {}
    for name, spec in arm_plan(m).items():
        kind, direction = spec["kind"], spec["direction"]
        if (kind, direction) in ops:
            launches[name] = ops[kind, direction]
        else:
            launches[name] = fixed(kind, direction, spec["config"])
    facts["equal_outputs"] = output_equality(launches, out, ops)
    return launches, facts


def output_equality(launches: dict, out: dict, ops: dict) -> dict:
    """Bitwise equality where the arithmetic is the same, max rel. diff elsewhere.

    Same tile config (BM128 BN128 BK32) means the same tl.dot sequence per
    output, whatever the stages, warps, tile order or masks.
    """
    import torch
    from microbench_step2a import max_relative_difference

    def fwd(name):
        launches[name]()
        return out["h"].clone(), out["a"].clone()

    def bwd(name):
        launches[name]()
        return out["dh"].clone()

    result = {}
    m1 = fwd("m1_s4w4_fwd")
    for name in ("even_s4w4_fwd", "even_s3w4_fwd", "even_s4w4_Gcol_fwd"):
        got = fwd(name)
        result[f"{name}_vs_m1_s4w4"] = all(map(torch.equal, got, m1))
    m1_dh = bwd("m1_s4w4_bwd")
    for name in ("even_s4w4_bwd", "even_s3w4_bwd", "even_s4w4_Gcol_bwd"):
        result[f"{name}_vs_m1_s4w4"] = torch.equal(bwd(name), m1_dh)
    launches["plain_s4w4_fwd"]()
    result["plain_fwd_vs_cublas_max_rel"] = max_relative_difference(
        out["a"], ops["cublas", "fwd"]()
    )
    h_op, a_op = ops["even_op", "fwd"]()
    result["even_op_fwd_vs_m1_s4w4"] = torch.equal(h_op, m1[0]) and torch.equal(
        a_op, m1[1]
    )
    result["even_op_bwd_vs_m1_s4w4"] = torch.equal(ops["even_op", "bwd"](), m1_dh)
    return result


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--rows", type=int, default=20 * 2048)
    parser.add_argument("--inner", type=int, default=10)
    parser.add_argument("--warmup", type=int, default=3)
    parser.add_argument("--rounds", type=int, default=6)
    parser.add_argument("--iters-per-round", type=int, default=5)
    parser.add_argument("--seed", type=int, default=1337)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args(argv)
    if args.rows % 128 or args.inner < 1:
        parser.error("--rows must be a multiple of 128 and --inner >= 1")
    return args


def main(argv=None) -> int:
    args = parse_args(argv)
    if args.out.exists():
        raise SystemExit(f"{args.out} exists; use a fresh output path")
    from fp16_accum import fp16_accumulation_context

    record = {
        "label": microbench.LABEL,
        "numerics": "A11: FP16 inputs, FP16 accumulation (Triton and cuBLAS)",
        "args": {
            k: str(v) if isinstance(v, Path) else v for k, v in vars(args).items()
        },
        "environment": microbench.environment(),
    }
    plan = arm_plan(args.rows)
    with fp16_accumulation_context(True, gemm_backends=None):
        launches, facts = build(args)
        calls = {n: 1 if plan[n].get("single") else args.inner for n in plan}
        steps = {n: repeat(launches[n], calls[n]) for n in plan}
        arms, memory = microbench.timed_arms(steps, lambda: None)
        results = microbench.run_interleaved(
            arms, args.warmup, args.rounds, args.iters_per_round
        )
    record["arms"] = {
        name: {**per_call(result, calls[name]), **memory[name], **plan[name]}
        for name, result in results.items()
    }
    record["facts"] = facts
    for name, result in record["arms"].items():
        print(
            f"{name:28} median {result['median_ms']:7.4f} ms/launch  "
            f"IQR {result['iqr_ms']:6.4f}  n={result['n']}"
        )
    print(json.dumps(facts, indent=2))
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(record, indent=2) + "\n")
    print(microbench.LABEL)
    return 0


if __name__ == "__main__":
    sys.exit(main())
