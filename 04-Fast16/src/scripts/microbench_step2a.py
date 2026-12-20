"""Steady-state microbenchmarks of the Step 2a candidates on the A11 stack (CUDA).

Not end-to-end training time. Same protocol as ``scripts/microbench.py``
(warm-up per arm, rotated rounds, CUDA events with a synchronize per iteration;
its helpers are reused), but every case runs the A11 numerics: FP16 autocast
with cuBLAS FP16 accumulation and ATEN GEMMs in Inductor (``fp16_accum.py``).

Cases (reference shape: 20 x 2048 tokens):
  mlp        M1: compiled ReLU2MLP, ``reference`` (cuBLAS + separate ReLU²
             kernels, the A11 d4 path) vs ``fused_fp16acc`` (fp16_mlp.py),
             forward and forward+backward; plus each fused GEMM alone against
             cuBLAS + the compiled elementwise pass it replaces. Records the
             output and gradient differences between the two backends.
  norm       N2a: compiled N1 (``fused``) vs ``fused_fwd`` (fused_norm_fwd.py)
             in the block context ``s, y = add_norm(x, attn); x2 = s + mlp``,
             forward+backward, plus the plain reference ops.
  loss-head  The FP16 Liger head modes per softmax width (chunk_mem_const 8):
             ``bf16`` (A11 d4), ``sum`` (d2, rejected for drift, row 79) and
             ``sum`` with FP32 sampled rows (d3), through MiniPLE.forward with a
             precomputed hidden state.
  mlp-tiles  M1's Triton GEMM per tile config (forward and backward
             epilogues), the autotuned op and cuBLAS's GEMM alone at the same
             shape, plus the autotuner's choice (a quick sweep, separate from
             the Step 2b training arms).

Usage:
  python scripts/microbench_step2a.py --case mlp --out runs/bench/microbench.json
"""

from __future__ import annotations

import argparse
import json
import sys
from collections.abc import Callable
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

import microbench

CASE_NAMES = ("mlp", "norm", "loss-head", "mlp-tiles")
# M1 tile sweep: the autotuned configs plus larger-stage variants (sm_86 has
# 101,376 bytes of shared memory; configs that do not fit are recorded as errors).
EXTRA_TILE_CONFIGS = (
    {"BLOCK_M": 256, "BLOCK_N": 128, "BLOCK_K": 32, "num_stages": 4, "num_warps": 8},
    {"BLOCK_M": 128, "BLOCK_N": 256, "BLOCK_K": 32, "num_stages": 4, "num_warps": 8},
    {"BLOCK_M": 128, "BLOCK_N": 128, "BLOCK_K": 64, "num_stages": 3, "num_warps": 4},
    {"BLOCK_M": 128, "BLOCK_N": 128, "BLOCK_K": 64, "num_stages": 3, "num_warps": 8},
    {"BLOCK_M": 256, "BLOCK_N": 64, "BLOCK_K": 32, "num_stages": 4, "num_warps": 4},
    {"BLOCK_M": 64, "BLOCK_N": 128, "BLOCK_K": 64, "num_stages": 3, "num_warps": 4},
)
HEAD_MODES = {  # arm suffix: (liger_fp16_mode, sampled_fp32_weight)
    "d4_bf16": ("bf16", False),
    "d2_sum": ("sum", False),
    "d3_sum_fp32w": ("sum", True),
}


def max_relative_difference(got, ref) -> float:
    """max |got - ref| / max |ref| (FP32), the comparison used in the CUDA tests."""
    got, ref = got.float(), ref.float()
    scale = ref.abs().max().clamp_min(1e-12)
    return float((got - ref).abs().max() / scale)


def mlp_case(args) -> tuple[dict, Callable[[], None], dict]:
    import torch

    import fp16_mlp
    from fused_mlp import relu2_grad_reference
    from model import MiniPLEConfig, ReLU2MLP

    cfg = MiniPLEConfig()
    torch.manual_seed(args.seed)
    reference = ReLU2MLP(cfg).cuda()
    torch.nn.init.normal_(reference.fc2.weight, std=0.02)
    fused = ReLU2MLP(MiniPLEConfig(mlp_backend=fp16_mlp.BACKEND)).cuda()
    fused.load_state_dict(reference.state_dict())
    seq = min(cfg.max_seq_len, args.rows)
    shape = (args.rows // seq, seq, cfg.d_model)
    x = torch.randn(shape, device="cuda").half().requires_grad_()
    grad = torch.randn(shape, device="cuda").half()
    compiled = {
        name: torch.compile(module, mode=args.compile_mode, dynamic=False)
        for name, module in (("reference", reference), ("fused", fused))
    }

    def forward(module):
        def step() -> None:
            with torch.autocast("cuda", dtype=torch.float16):
                module(x)

        return step

    def forward_backward(module):
        def step() -> None:
            with torch.autocast("cuda", dtype=torch.float16):
                y = module(x)
            y.backward(grad)

        return step

    # The fused GEMMs alone, against cuBLAS plus the compiled pass they replace.
    rows = args.rows
    xin = torch.randn(rows, cfg.d_model, device="cuda").half()
    w1 = (torch.randn(cfg.d_ff, cfg.d_model, device="cuda") * 0.02).half()
    dy = torch.randn(rows, cfg.d_model, device="cuda").half()
    w2 = (torch.randn(cfg.d_model, cfg.d_ff, device="cuda") * 0.02).half()
    h = torch.randn(rows, cfg.d_ff, device="cuda").half()
    fc1_composition = torch.compile(
        fp16_mlp.fc1_relu2_reference, mode=args.compile_mode, dynamic=False
    )
    da_composition = torch.compile(
        relu2_grad_reference, mode=args.compile_mode, dynamic=False
    )

    differences = {}
    outputs = {}
    for name, module in compiled.items():
        module.zero_grad(set_to_none=True)
        x.grad = None
        with torch.autocast("cuda", dtype=torch.float16):
            y = module(x)
        y.backward(grad)
        outputs[name] = [y.detach(), x.grad.detach().clone()] + [
            p.grad.detach().clone() for p in module.parameters()
        ]
    labels = ["y", "dx"] + [n for n, _ in reference.named_parameters()]
    for label, ref, got in zip(labels, outputs["reference"], outputs["fused"]):
        differences[label] = max_relative_difference(got, ref)

    def clear() -> None:
        reference.zero_grad(set_to_none=True)
        fused.zero_grad(set_to_none=True)
        x.grad = None

    steps = {
        "fwd_reference": forward(compiled["reference"]),
        "fwd_fused_fp16acc": forward(compiled["fused"]),
        "fwdbwd_reference": forward_backward(compiled["reference"]),
        "fwdbwd_fused_fp16acc": forward_backward(compiled["fused"]),
        "fc1_cublas_plus_relu2": lambda: fc1_composition(xin, w1),
        "fc1_relu2_kernel": lambda: fp16_mlp.fc1_relu2(xin, w1),
        "da_cublas_plus_relu2_grad": lambda: da_composition(dy, w2, h),
        "da_relu2_grad_kernel": lambda: fp16_mlp.relu2_grad(dy, w2, h),
    }
    return steps, clear, {"max_relative_difference_vs_reference": differences}


def norm_case(args) -> tuple[dict, Callable[[], None], dict]:
    import torch

    import fused_norm
    import fused_norm_fwd
    from model import MiniPLEConfig

    cfg = MiniPLEConfig()
    torch.manual_seed(args.seed)
    norm = torch.nn.RMSNorm(cfg.d_model, eps=cfg.rms_eps).cuda()
    seq = min(cfg.max_seq_len, args.rows)
    shape = (args.rows // seq, seq, cfg.d_model)
    x = torch.randn(shape, device="cuda").half().requires_grad_(True)
    attn = torch.randn(shape, device="cuda").half().requires_grad_(True)
    mlp = torch.randn(shape, device="cuda").half().requires_grad_(True)
    grad_x2 = torch.randn(shape, device="cuda").half()
    grad_y = torch.randn(shape, device="cuda").half()

    def reference(x, attn, mlp):
        s = x + attn
        return s + mlp, norm(s)

    def n1(x, attn, mlp):
        s, y = fused_norm.add_rms_norm(x, attn, norm.weight, norm.eps)
        return s + mlp, y

    def n2a(x, attn, mlp):
        s, y = fused_norm_fwd.add_rms_norm_one_pass(x, attn, norm.weight, norm.eps)
        return s + mlp, y

    steps, outputs = {}, {}
    for name, function in (("reference", reference), ("n1", n1), ("n2a", n2a)):
        compiled = torch.compile(function, mode=args.compile_mode, dynamic=False)

        def step(compiled=compiled) -> None:
            with torch.autocast("cuda", dtype=torch.float16):
                x2, y = compiled(x, attn, mlp)
            torch.autograd.backward((x2, y), (grad_x2, grad_y.to(y.dtype)))

        steps[f"fwdbwd_{name}"] = step
        with torch.autocast("cuda", dtype=torch.float16):
            outputs[name] = [t.detach() for t in compiled(x, attn, mlp)]

    differences = {
        f"{label}_n2a_vs_n1": max_relative_difference(got, ref)
        for label, ref, got in zip(("x2", "y"), outputs["n1"], outputs["n2a"])
    }

    def clear() -> None:
        norm.zero_grad(set_to_none=True)
        for tensor in (x, attn, mlp):
            tensor.grad = None

    return steps, clear, {"max_relative_difference": differences}


def loss_head_case(args) -> tuple[dict, Callable[[], None], dict]:
    import torch

    from model import MiniPLE, MiniPLEConfig

    torch.manual_seed(args.seed)
    cfg = MiniPLEConfig(
        n_layers=1, attention_pattern="G", loss_backend="liger", attn_backend="sdpa"
    )
    cfg.liger_chunk_mem_const = args.chunk_mem_const
    model = MiniPLE(cfg).cuda().train()
    vocab = cfg.vocab_size
    hidden = torch.randn(args.rows, cfg.d_model, device="cuda")
    hidden = hidden.half().requires_grad_(True)
    targets = torch.randint(0, vocab, (args.rows,), device="cuda")
    inputs = {}
    for width in args.widths:
        if width >= vocab:
            inputs[width] = {}
            continue
        candidates = torch.randperm(vocab, device="cuda")[:width].sort().values
        positions = torch.randint(0, width, (args.rows,), device="cuda")
        inputs[width] = {"sampled_candidates": candidates, "sampled_targets": positions}

    def make(width: int, mode: str, fp32_weight: bool) -> Callable[[], None]:
        def step() -> None:
            model.cfg.liger_fp16_mode = mode
            model.cfg.sampled_fp32_weight = fp32_weight
            with torch.autocast("cuda", dtype=torch.float16):
                loss = model(None, targets, hidden=hidden, **inputs[width])
            (loss / args.grad_accum).backward()

        return step

    def clear() -> None:
        model.zero_grad(set_to_none=True)
        hidden.grad = None

    steps = {
        f"P{width}_{arm}": make(width, mode, fp32_weight)
        for width in args.widths
        for arm, (mode, fp32_weight) in HEAD_MODES.items()
    }
    return steps, clear, {"chunk_mem_const": args.chunk_mem_const}


def tile_name(config: dict) -> str:
    return "BM{BLOCK_M}_BN{BLOCK_N}_BK{BLOCK_K}_s{num_stages}_w{num_warps}".format(
        **config
    )


def mlp_tiles_case(args) -> tuple[dict, Callable[[], None], dict]:
    """M1 kernel per tile config (forward and backward epilogue) vs cuBLAS alone."""
    import torch

    import fp16_mlp
    from model import MiniPLEConfig

    cfg = MiniPLEConfig()
    torch.manual_seed(args.seed)
    rows = args.rows
    x = torch.randn(rows, cfg.d_model, device="cuda").half()
    w1 = (torch.randn(cfg.d_ff, cfg.d_model, device="cuda") * 0.02).half()
    w2 = (torch.randn(cfg.d_model, cfg.d_ff, device="cuda") * 0.02).half()
    h = torch.randn(rows, cfg.d_ff, device="cuda").half()
    out = torch.empty_like(h)
    out2 = torch.empty_like(h)
    steps = {
        "cublas_fc1_gemm_only": lambda: torch.mm(x, w1.t()),
        "cublas_da_gemm_only": lambda: torch.mm(x, w2),
        "autotuned_fc1_relu2": lambda: fp16_mlp.fc1_relu2(x, w1),
        "autotuned_relu2_grad": lambda: fp16_mlp.relu2_grad(x, w2, h),
    }
    from triton.compiler.errors import CompilationError
    from triton.runtime.errors import OutOfResources

    kernel = fp16_mlp._relu2_gemm_kernel
    errors = {}
    for config in (*fp16_mlp.AUTOTUNE_CONFIGS, *EXTRA_TILE_CONFIGS):
        meta = {k: config[k] for k in ("BLOCK_M", "BLOCK_N", "BLOCK_K")}
        meta.update(GROUP_M=8, num_stages=config["num_stages"])
        meta["num_warps"] = config["num_warps"]

        def forward(meta=meta):
            fp16_mlp.launch_fc1_relu2(x, w1, out, out2, kernel=kernel, **meta)

        def backward(meta=meta):
            fp16_mlp.launch_relu2_grad(x, w2, h, out, kernel=kernel, **meta)

        for direction, step in (("fwd", forward), ("bwd", backward)):
            name = f"{direction}_{tile_name(config)}"
            try:
                step()
                torch.cuda.synchronize()
            except (OutOfResources, CompilationError, RuntimeError) as exc:
                errors[name] = f"{type(exc).__name__}: {exc}"[:300]
                continue
            steps[name] = step
    # The autotuner fills its cache on its first call; row 84 read it before
    # any call, so its choice came out empty (row 85).
    steps["autotuned_fc1_relu2"]()
    steps["autotuned_relu2_grad"]()
    torch.cuda.synchronize()
    tuned = getattr(fp16_mlp, "_relu2_gemm_autotuned", None)
    chosen = {str(k): str(v) for k, v in getattr(tuned, "cache", {}).items()}
    return steps, lambda: None, {"errors": errors, "autotuner_choice": chosen}


CASES = {
    "mlp": mlp_case,
    "norm": norm_case,
    "loss-head": loss_head_case,
    "mlp-tiles": mlp_tiles_case,
}


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--case", choices=CASE_NAMES, required=True)
    parser.add_argument("--widths", type=int, nargs="+", default=[10240, 14336, 32768])
    parser.add_argument("--chunk-mem-const", type=int, default=8)
    parser.add_argument("--rows", type=int, default=20 * 2048)
    parser.add_argument("--grad-accum", type=int, default=4)
    parser.add_argument("--warmup", type=int, default=10)
    parser.add_argument("--rounds", type=int, default=6)
    parser.add_argument("--iters-per-round", type=int, default=10)
    parser.add_argument("--compile-mode", default="max-autotune-no-cudagraphs")
    parser.add_argument("--seed", type=int, default=1337)
    parser.add_argument("--out", type=Path, required=True)
    return parser.parse_args(argv)


def main(argv=None) -> int:
    args = parse_args(argv)
    if args.out.exists():
        raise SystemExit(f"{args.out} exists; use a fresh output path")
    from fp16_accum import fp16_accumulation_context

    record = {
        "label": microbench.LABEL,
        "numerics": "A11: FP16 autocast, cuBLAS FP16 accumulation, ATEN GEMMs",
        "case": args.case,
        "args": {
            k: str(v) if isinstance(v, Path) else v for k, v in vars(args).items()
        },
        "environment": microbench.environment(),
    }
    with fp16_accumulation_context(True):
        steps, clear, facts = CASES[args.case](args)
        arms, memory = microbench.timed_arms(steps, clear)
        results = microbench.run_interleaved(
            arms, args.warmup, args.rounds, args.iters_per_round
        )
    for name in results:
        results[name].update(memory[name])
    record["arms"] = results
    record["facts"] = facts
    for name, result in results.items():
        print(
            f"{name:32} median {result['median_ms']:8.3f} ms  "
            f"IQR {result['iqr_ms']:6.3f}  n={result['n']}  "
            f"transient {result['transient_gib']:.3f} GiB"
        )
    print(json.dumps(facts, indent=2))
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(record, indent=2) + "\n")
    print(microbench.LABEL)
    return 0


if __name__ == "__main__":
    sys.exit(main())
