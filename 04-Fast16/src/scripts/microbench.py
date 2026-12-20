"""Steady-state microbenchmarks for Track C (CUDA). Not end-to-end training time.

Every arm runs in this one process on one GPU. After a warm-up per arm, the arms
are timed in rounds whose order rotates (A B C, B C A, C A B, ...), so slow
drift (temperature, clocks) is spread evenly over the arms instead of favouring
whichever ran first. Times come from CUDA events around one forward+backward,
with a synchronize after each iteration.

Cases (all at the reference shape: 20 x 2048 tokens, BF16 autocast):
  loss-head     A2: the MiniPLE loss head (candidate gather + cast + Liger
                linear-CE, forward and backward) per softmax width and Liger
                chunk_mem_const, via MiniPLE.forward with a precomputed hidden.
  mlp-inductor  Plan 02 step 0: compile the reference ReLU2MLP --compiles times
                with caches disabled and record whether Inductor computes
                da = dy @ W2 with cuBLAS or a Triton template, and whether the
                ReLU^2 backward is a separate kernel or in a template epilogue.
  mlp           A7a: compiled ReLU2MLP, reference vs fused (forward, and
                forward+backward), plus the reference restricted to Triton
                GEMMs (the RTX 3090's choice for da), and the da step alone:
                cuBLAS GEMM, compiled reference composition, fused Triton op.
                --mlp-layout 3d uses the model's [batch, seq, d_model] input and
                adds fwdbwd_fused_unflattened, the fused path before the 2-D
                flattening fix (ledger row 62). fwdbwd_fused_prologue is A7b-lite
                (saves only h; dW2 recomputes relu(h)**2 in its prologue).
  rope          A6: compiled RotaryEmbedding on q and k, reference vs pairswap.
  sink          A5: compiled FlashAttention with sink (global and local window),
                row sum recomputed vs taken from FlashAttention.
  qkv           #4: the qkv projection + split, reference vs the backward
                without the dq/dk/dv cat (fused_qkv.py).
  norm          N1: residual add + MLP pre-norm, reference vs the one-pass
                backward (fused_norm.py).
  muon          #5: one MuonAdamW step on the full model, per-shape buckets vs
                tall matrices merged into their transpose's bucket.
  gemm-precision  The MLP GEMM shapes in BF16/FP16 with an FP32 or FP16
                accumulator, cuBLAS and a plain Triton GEMM: time, TFLOP/s and
                the accumulation error against FP64 (scripts/gemm_precision.py).
                Does FP16 accumulation run at twice the rate on this GPU?
  mlp-codegen   A7 follow-up: compile the reference and the fused MLP in growing
                contexts (--variants: mlp2d, mlp3d, residual3d, model) and keep
                Inductor's generated code next to the JSON (codegen/), with the
                large elementwise kernels, the large backward inputs (saved
                activations), peak memory and fwd+bwd time of each. It shows in
                which context the fused path gains the full-size copy kernel and
                loses one saved tensor (ledger row 59).

Usage:
  python scripts/microbench.py --case loss-head --widths 10240 32768 \\
      --chunk-mem-consts 1 4 --out runs/bench/microbench.json
"""

from __future__ import annotations

import argparse
import functools
import importlib.metadata
import json
import re
import statistics
import sys
from collections.abc import Callable
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
LABEL = "steady-state microbenchmark (warm-up, synchronize, repeat); not end-to-end"


def summarize(times_ms: list[float]) -> dict:
    """Median, quartiles and range of a list of times."""
    if not times_ms:
        raise ValueError("no times to summarize")
    if len(times_ms) == 1:
        q1 = q3 = times_ms[0]
    else:
        q1, _, q3 = statistics.quantiles(times_ms, n=4, method="inclusive")
    return {
        "n": len(times_ms),
        "median_ms": statistics.median(times_ms),
        "q1_ms": q1,
        "q3_ms": q3,
        "iqr_ms": q3 - q1,
        "min_ms": min(times_ms),
        "max_ms": max(times_ms),
    }


def rotated_orders(names: list[str], rounds: int) -> list[list[str]]:
    """Arm order per round, rotated by one position each round."""
    count = len(names)
    return [[names[(r + i) % count] for i in range(count)] for r in range(rounds)]


def run_interleaved(
    arms: dict[str, Callable[[], float]],
    warmup: int,
    rounds: int,
    iters_per_round: int,
) -> dict[str, dict]:
    """Time every arm; each callable runs one iteration and returns milliseconds."""
    for run in arms.values():
        for _ in range(warmup):
            run()
    times = {name: [] for name in arms}
    round_medians = {name: [] for name in arms}
    for order in rotated_orders(list(arms), rounds):
        for name in order:
            batch = [arms[name]() for _ in range(iters_per_round)]
            times[name].extend(batch)
            round_medians[name].append(statistics.median(batch))
    return {
        name: {**summarize(times[name]), "round_medians_ms": round_medians[name]}
        for name in arms
    }


def cuda_time_ms(fn: Callable[[], None]) -> float:
    import torch

    start = torch.cuda.Event(enable_timing=True)
    end = torch.cuda.Event(enable_timing=True)
    start.record()
    fn()
    end.record()
    torch.cuda.synchronize()
    return start.elapsed_time(end)


def package_version(name: str) -> str | None:
    """Installed version from the package metadata (liger_kernel has no __version__)."""
    try:
        return importlib.metadata.version(name.replace("_", "-"))
    except importlib.metadata.PackageNotFoundError:
        return None


def environment() -> dict:
    import torch

    import_repo()
    from profiling import git_revision

    props = torch.cuda.get_device_properties(0)
    packages = {"torch": torch.__version__, "cuda": torch.version.cuda}
    for name in ("triton", "liger_kernel", "flash_attn"):
        packages[name] = package_version(name)
    return {
        "gpu": torch.cuda.get_device_name(0),
        "gpu_uuid": str(getattr(props, "uuid", "")),
        "multiprocessors": props.multi_processor_count,
        "packages": packages,
        "git": git_revision(ROOT),
    }


def timed_arms(steps: dict, clear: Callable[[], None]) -> tuple[dict, dict]:
    """Wrap step callables into timed arms and record each arm's peak memory."""
    import torch

    arms, memory = {}, {}
    for name, step in steps.items():
        clear()
        torch.cuda.synchronize()
        base = torch.cuda.memory_allocated()
        torch.cuda.reset_peak_memory_stats()
        step()
        torch.cuda.synchronize()
        peak = torch.cuda.max_memory_allocated()
        memory[name] = {
            "peak_allocated_gib": peak / 2**30,
            "transient_gib": (peak - base) / 2**30,
        }

        def timed(step=step) -> float:
            clear()
            return cuda_time_ms(step)

        arms[name] = timed
    return arms, memory


def import_repo():
    if str(ROOT) not in sys.path:
        sys.path.insert(0, str(ROOT))


def loss_head_case(args) -> tuple[dict, Callable[[], None]]:
    """One step per (width, chunk_mem_const) through the real MiniPLE head."""
    import torch

    import_repo()
    from model import MiniPLE, MiniPLEConfig

    torch.manual_seed(args.seed)
    device = torch.device("cuda")
    cfg = MiniPLEConfig(
        n_layers=1, attention_pattern="G", loss_backend="liger", attn_backend="sdpa"
    )
    model = MiniPLE(cfg).to(device).train()
    vocab = cfg.vocab_size
    hidden = torch.randn(args.rows, cfg.d_model, device=device)
    hidden = hidden.to(torch.bfloat16).requires_grad_(True)
    full_targets = torch.randint(0, vocab, (args.rows,), device=device)
    inputs = {}
    for width in args.widths:
        if width >= vocab:
            inputs[width] = {}
            continue
        candidates = torch.randperm(vocab, device=device)[:width].sort().values
        positions = torch.randint(0, width, (args.rows,), device=device)
        inputs[width] = {"sampled_candidates": candidates, "sampled_targets": positions}

    def make(width: int, chunk_mem_const: int) -> Callable[[], None]:
        def step() -> None:
            model.cfg.liger_chunk_mem_const = chunk_mem_const
            with torch.autocast("cuda", dtype=torch.bfloat16):
                loss = (
                    model(None, full_targets, hidden=hidden, **inputs[width])
                    / args.grad_accum
                )
            loss.backward()

        return step

    def clear() -> None:
        model.zero_grad(set_to_none=True)
        hidden.grad = None

    steps = {
        f"P{width}_C{c}": make(width, c)
        for width in args.widths
        for c in args.chunk_mem_consts
    }
    return steps, clear


def mlp_modules(seed: int):
    """Reference and fused ReLU2MLP with identical weights, on CUDA."""
    import torch

    import_repo()
    from model import MiniPLEConfig, ReLU2MLP

    torch.manual_seed(seed)
    reference = ReLU2MLP(MiniPLEConfig()).cuda()
    torch.nn.init.normal_(reference.fc2.weight, std=0.02)
    fused = ReLU2MLP(MiniPLEConfig(mlp_backend="fused")).cuda()
    fused.load_state_dict(reference.state_dict())
    return reference, fused


def mlp_module(backend: str, like):
    """A ReLU2MLP with ``backend`` and the weights of ``like``, on CUDA."""
    import_repo()
    from model import MiniPLEConfig, ReLU2MLP

    module = ReLU2MLP(MiniPLEConfig(mlp_backend=backend)).cuda()
    module.load_state_dict(like.state_dict())
    return module


def qkv_case(args) -> tuple[dict, Callable[[], None]]:
    """#4: the qkv projection + split, reference vs the backward without the cat."""
    import torch

    import_repo()
    import fused_qkv
    from model import MiniPLEConfig

    cfg = MiniPLEConfig()
    widths = (
        cfg.n_heads * cfg.head_dim,
        cfg.n_kv_heads * cfg.head_dim,
        cfg.n_kv_heads * cfg.head_dim,
    )
    torch.manual_seed(args.seed)
    linear = torch.nn.Linear(cfg.d_model, sum(widths), bias=False).cuda()
    seq = min(cfg.max_seq_len, args.rows)
    h = torch.randn(args.rows // seq, seq, cfg.d_model, device="cuda")
    h = h.bfloat16().requires_grad_(True)
    grads = [torch.randn(*h.shape[:-1], w, device="cuda").bfloat16() for w in widths]

    def reference(h):
        return linear(h).split(widths, dim=-1)

    def fused(h):
        return fused_qkv.qkv_projection(h, linear.weight, widths)

    steps = {}
    for name, function in (("reference", reference), ("fused", fused)):
        compiled = torch.compile(function, mode=args.compile_mode, dynamic=False)

        def step(compiled=compiled) -> None:
            with torch.autocast("cuda", dtype=torch.bfloat16):
                outputs = compiled(h)
            torch.autograd.backward(outputs, grads)

        steps[f"fwdbwd_{name}"] = step

    def clear() -> None:
        linear.zero_grad(set_to_none=True)
        h.grad = None

    return steps, clear


def norm_case(args) -> tuple[dict, Callable[[], None]]:
    """N1: residual add + MLP pre-norm, reference vs the one-pass backward."""
    import torch

    import_repo()
    import fused_norm
    from model import MiniPLEConfig

    cfg = MiniPLEConfig()
    torch.manual_seed(args.seed)
    norm = torch.nn.RMSNorm(cfg.d_model, eps=cfg.rms_eps).cuda()
    seq = min(cfg.max_seq_len, args.rows)
    shape = (args.rows // seq, seq, cfg.d_model)
    x = torch.randn(shape, device="cuda").bfloat16().requires_grad_(True)
    delta = torch.randn(shape, device="cuda").bfloat16().requires_grad_(True)
    grad_s = torch.randn(shape, device="cuda").bfloat16()

    def reference(x, delta):
        s = x + delta
        return s, norm(s)

    def fused(x, delta):
        return fused_norm.add_rms_norm(x, delta, norm.weight, norm.eps)

    steps = {}
    for name, function in (("reference", reference), ("fused", fused)):
        compiled = torch.compile(function, mode=args.compile_mode, dynamic=False)

        def step(compiled=compiled) -> None:
            with torch.autocast("cuda", dtype=torch.bfloat16):
                s, y = compiled(x, delta)
            # y feeds fc1 in the model; a BF16 gradient of y's shape stands in.
            torch.autograd.backward((s, y), (grad_s, grad_s.to(y.dtype)))

        steps[f"fwdbwd_{name}"] = step

    def clear() -> None:
        norm.zero_grad(set_to_none=True)
        x.grad = None
        delta.grad = None

    return steps, clear


def muon_case(args) -> tuple[dict, Callable[[], None]]:
    """#5: one MuonAdamW step on the full model, per-shape vs merged buckets."""
    import torch

    import_repo()
    from model import MiniPLE, MiniPLEConfig
    from muon import MuonAdamW

    torch.manual_seed(args.seed)
    model = MiniPLE(MiniPLEConfig()).cuda()
    for p in model.parameters():
        p.grad = torch.randn_like(p) * 1e-3
    # Two optimizers compile 8 + 5 distinct update_bucket specializations in one process.
    torch._dynamo.config.cache_size_limit = max(
        torch._dynamo.config.cache_size_limit, 32
    )
    torch._dynamo.config.accumulated_cache_size_limit = max(
        torch._dynamo.config.accumulated_cache_size_limit, 128
    )
    steps = {}
    for name, merge in (("shape", False), ("merged", True)):
        optimizer = MuonAdamW(
            model, lr=6e-4, muon_lr=8e-4, weight_decay=0.1, betas=(0.9, 0.95),
            compile_ns=True, merge_transposed=merge,
        )  # fmt: skip
        steps[f"step_{name}"] = optimizer.step

    return steps, lambda: None


def mlp_case(args) -> tuple[dict, Callable[[], None]]:
    import copy

    import torch
    from torch._inductor import config as inductor_config

    import_repo()
    import fused_mlp
    from model import MiniPLEConfig

    reference, fused = mlp_modules(args.seed)
    d_model, d_ff = reference.fc1.in_features, reference.fc1.out_features
    shape = (args.rows, d_model)
    if args.mlp_layout == "3d":  # the model's [batch, seq, d_model] layout
        seq = min(MiniPLEConfig().max_seq_len, args.rows)
        shape = (args.rows // seq, seq, d_model)
    x = torch.randn(shape, device="cuda").bfloat16().requires_grad_()
    grad = torch.randn(shape, device="cuda").bfloat16()
    # A7b-lite: saves only h; dW2 recomputes relu(h)**2 while loading h.
    prologue = mlp_module("fused_prologue", reference)
    compiled = {
        "reference": torch.compile(reference, mode=args.compile_mode, dynamic=False),
        "fused": torch.compile(fused, mode=args.compile_mode, dynamic=False),
        "fused_prologue": torch.compile(
            prologue, mode=args.compile_mode, dynamic=False
        ),
    }
    # The reference restricted to Triton GEMMs: on the A10 cuBLAS always wins da,
    # but on the RTX 3090 a Triton template wins (ledger row 25), so Inductor may
    # fuse the ReLU^2 backward there. This arm reproduces that situation on the
    # A10 and is the comparison that matters for the 3090.
    triton_only = copy.deepcopy(reference)
    compiled["reference_triton_gemms"] = torch.compile(
        triton_only, mode=args.compile_mode, dynamic=False
    )
    with inductor_config.patch(max_autotune_gemm_backends="TRITON"):
        with torch.autocast("cuda", dtype=torch.bfloat16):
            warm = compiled["reference_triton_gemms"](x)
        warm.backward(grad)  # compiles forward and backward under the patch
    # The da step alone, at the same shapes: [M, 640] @ [640, 3072] and h [M, 3072].
    dy = torch.randn(args.rows, d_model, device="cuda").bfloat16()
    w2 = reference.fc2.weight.detach().bfloat16()
    h = torch.randn(args.rows, d_ff, device="cuda").bfloat16()
    composition = torch.compile(
        fused_mlp.relu2_grad_reference, mode=args.compile_mode, dynamic=False
    )

    def forward(module):
        def step() -> None:
            with torch.autocast("cuda", dtype=torch.bfloat16):
                module(x)

        return step

    def forward_backward(module):
        def step() -> None:
            with torch.autocast("cuda", dtype=torch.bfloat16):
                y = module(x)
            y.backward(grad)

        return step

    unflattened = None
    if args.mlp_layout == "3d":
        # The A7a path before the 2-D flattening (ledger row 62): the Function
        # gets the 3-D h, so the fix can be measured in this process.
        class UnflattenedFusedMLP(torch.nn.Module):
            def __init__(self, mlp):
                super().__init__()
                self.mlp = mlp

            def forward(self, x):
                h = self.mlp.fc1(self.mlp.norm(x))
                weight = self.mlp.fc2.weight.to(torch.get_autocast_dtype("cuda"))
                return fused_mlp._ReLU2Linear.apply(h, weight)

        unflattened = UnflattenedFusedMLP(copy.deepcopy(fused))
        compiled["fused_unflattened"] = torch.compile(
            unflattened, mode=args.compile_mode, dynamic=False
        )

    def clear() -> None:
        reference.zero_grad(set_to_none=True)
        fused.zero_grad(set_to_none=True)
        prologue.zero_grad(set_to_none=True)
        triton_only.zero_grad(set_to_none=True)
        if unflattened is not None:
            unflattened.zero_grad(set_to_none=True)
        x.grad = None

    steps = {
        "fwd_reference": forward(compiled["reference"]),
        "fwd_fused": forward(compiled["fused"]),
        "fwdbwd_reference": forward_backward(compiled["reference"]),
        "fwdbwd_fused": forward_backward(compiled["fused"]),
        "fwdbwd_fused_prologue": forward_backward(compiled["fused_prologue"]),
        "fwdbwd_reference_triton_gemms": forward_backward(
            compiled["reference_triton_gemms"]
        ),
        "da_gemm_only_cublas": lambda: torch.mm(dy, w2),
        "da_reference_composition_compiled": lambda: composition(dy, w2, h),
        "da_fused_kernel": lambda: fused_mlp.relu2_grad_mm(dy, w2, h),
    }
    if unflattened is not None:
        steps["fwdbwd_fused_unflattened"] = forward_backward(
            compiled["fused_unflattened"]
        )
    return steps, clear


def kernel_names(code: str) -> list[str]:
    """Triton kernel names defined in Inductor-generated code."""
    return re.findall(r"(triton_\w+) = async_compile\.triton\(", code)


def inductor_facts(codes: list[str]) -> dict:
    """What the generated forward/backward code does with the MLP's da GEMM."""
    backward = codes[-1] if codes else ""
    names = kernel_names(backward)
    relu2_kernels = [n for n in names if "threshold_backward" in n]
    return {
        "backward_extern_mm_calls": backward.count("extern_kernels.mm("),
        "backward_template_kernels": [n for n in names if n.startswith("triton_tem")],
        "relu2_backward_kernels": relu2_kernels,
        "relu2_backward_in_template_epilogue": any(
            n.startswith("triton_tem") for n in relu2_kernels
        ),
        "relu2_backward_separate_kernel": any(
            not n.startswith("triton_tem") for n in relu2_kernels
        ),
        "codes": len(codes),
    }


def mlp_inductor_case(args) -> dict:
    """Compile the reference MLP --compiles times without caches; record the code.

    ``--gemm-backends TRITON`` restricts Inductor to Triton GEMM templates, which
    reproduces on the A10 the choice the RTX 3090 makes for da (ledger row 25).
    """
    import torch
    from torch._inductor import config as inductor_config
    from torch._inductor.utils import run_and_get_code

    reference, _ = mlp_modules(args.seed)
    x = torch.randn(args.rows, reference.fc1.in_features, device="cuda").bfloat16()
    x.requires_grad_(True)
    grad = torch.randn_like(x)
    results = []
    for index in range(args.compiles):
        torch._dynamo.reset()
        patch = {"force_disable_caches": True}
        if args.gemm_backends:
            patch["max_autotune_gemm_backends"] = args.gemm_backends
        with inductor_config.patch(patch):
            module = torch.compile(reference, mode=args.compile_mode, dynamic=False)

            def run(module=module) -> None:
                with torch.autocast("cuda", dtype=torch.bfloat16):
                    y = module(x)
                y.backward(grad)

            _, codes = run_and_get_code(run)
        times = [cuda_time_ms(run) for _ in range(args.iters_per_round)]
        results.append({"compile": index, **inductor_facts(codes), **summarize(times)})
    return {"compiles": results}


def rope_case(args) -> tuple[dict, Callable[[], None]]:
    import torch

    import_repo()
    from model import MiniPLEConfig, RotaryEmbedding

    cfg = MiniPLEConfig()
    batch = args.rows // cfg.max_seq_len
    q = torch.randn(batch, cfg.max_seq_len, cfg.n_heads, cfg.head_dim, device="cuda")
    k = torch.randn(batch, cfg.max_seq_len, cfg.n_kv_heads, cfg.head_dim, device="cuda")
    q = q.bfloat16().requires_grad_(True)
    k = k.bfloat16().requires_grad_(True)
    grads = (torch.randn_like(q), torch.randn_like(k))
    steps = {}
    for impl in ("reference", "pairswap"):
        rope = RotaryEmbedding(
            cfg.head_dim, cfg.max_seq_len, cfg.rope_base, impl=impl
        ).cuda()
        rope.train()
        compiled = torch.compile(rope, mode=args.compile_mode, dynamic=False)

        def step(compiled=compiled) -> None:
            outputs = (compiled(q), compiled(k))
            torch.autograd.backward(outputs, grads)

        steps[f"fwdbwd_{impl}"] = step

    def clear() -> None:
        q.grad = None
        k.grad = None

    return steps, clear


def sink_case(args) -> tuple[dict, Callable[[], None]]:
    import torch

    import_repo()
    from attention_sinks import flash_attention_with_sink
    from model import MiniPLEConfig

    cfg = MiniPLEConfig()
    batch = args.rows // cfg.max_seq_len
    shape = (batch, cfg.max_seq_len, cfg.n_heads, cfg.head_dim)
    kv_shape = (batch, cfg.max_seq_len, cfg.n_kv_heads, cfg.head_dim)
    q = torch.randn(shape, device="cuda").bfloat16().requires_grad_(True)
    k = torch.randn(kv_shape, device="cuda").bfloat16().requires_grad_(True)
    v = torch.randn(kv_shape, device="cuda").bfloat16().requires_grad_(True)
    sink = torch.zeros(cfg.n_heads, device="cuda", requires_grad=True)
    grad = torch.randn(shape, device="cuda").bfloat16()
    steps = {}
    for label, window_left in (("global", -1), ("local", cfg.local_window - 1)):
        for rowsum in ("recompute", "flash"):

            def attend(q, k, v, sink, window_left=window_left, rowsum=rowsum):
                return flash_attention_with_sink(
                    q, k, v, sink, 0.0, window_left, rowsum == "flash"
                )

            compiled = torch.compile(attend, mode=args.compile_mode, dynamic=False)

            def step(compiled=compiled) -> None:
                compiled(q, k, v, sink).backward(grad)

            steps[f"{label}_fwdbwd_{rowsum}"] = step

    def clear() -> None:
        for tensor in (q, k, v, sink):
            tensor.grad = None

    return steps, clear


CODEGEN_VARIANTS = ("mlp2d", "mlp3d", "residual3d", "model")


def codegen_variant(variant: str, backend: str, rows: int, seed: int, device: str):
    """(module, step, clear) for one mlp-codegen context, under BF16 autocast.

    mlp2d: ReLU2MLP on [rows, d_model], as in the mlp case; mlp3d: the same on
    [batch, seq, d_model], the model's layout; residual3d: two
    ``x = x + mlp(x).to(x.dtype)`` layers, as in MiniPLEBlock; model: a two-layer
    MiniPLE ("GL") with its loss, as in training (FlashAttention and Liger on
    CUDA, SDPA and the chunked loss elsewhere).
    """
    import torch

    import_repo()
    from model import MiniPLE, MiniPLEConfig, ReLU2MLP

    if variant not in CODEGEN_VARIANTS:
        raise ValueError(f"unknown codegen variant {variant!r}")
    torch.manual_seed(seed)
    base = MiniPLEConfig()
    seq = min(base.max_seq_len, rows)
    batch = rows // seq
    on_cuda = torch.device(device).type == "cuda"
    if variant == "model":
        backends = {"attn_backend": "flash", "loss_backend": "liger"}
        if not on_cuda:
            backends = {"attn_backend": "sdpa", "loss_backend": "chunked"}
        cfg = MiniPLEConfig(
            n_layers=2, attention_pattern="GL", mlp_backend=backend, **backends
        )
        module = MiniPLE(cfg).to(device).train()
        ids = torch.randint(0, cfg.vocab_size, (batch, seq), device=device)

        def loss_of(compiled):
            return compiled(ids, ids)

        inputs = []
    else:
        cfg = MiniPLEConfig(mlp_backend=backend)
        layers = 2 if variant == "residual3d" else 1
        mlps = torch.nn.ModuleList(ReLU2MLP(cfg) for _ in range(layers))
        for mlp in mlps:
            torch.nn.init.normal_(mlp.fc2.weight, std=0.02)
        shape = (rows, cfg.d_model) if variant == "mlp2d" else (batch, seq, cfg.d_model)
        x = torch.randn(shape, device=device).bfloat16().requires_grad_(True)
        grad = torch.randn(shape, device=device).bfloat16()
        if variant == "residual3d":

            class Residual(torch.nn.Module):
                def __init__(self, mlps):
                    super().__init__()
                    self.mlps = mlps

                def forward(self, x):
                    for mlp in self.mlps:
                        x = x + mlp(x).to(x.dtype)
                    return x

            module = Residual(mlps).to(device)
        else:
            module = mlps[0].to(device)

        def loss_of(compiled):
            return (compiled(x).float() * grad.float()).sum()

        inputs = [x]

    def step(compiled) -> None:
        with torch.autocast(torch.device(device).type, dtype=torch.bfloat16):
            loss = loss_of(compiled)
        loss.backward()

    def clear() -> None:
        module.zero_grad(set_to_none=True)
        for tensor in inputs:
            tensor.grad = None

    return module, step, clear


def mlp_codegen_case(args) -> dict:
    """Generated code, saved inputs, peak memory and time per variant and backend."""
    import codegen_facts
    import torch
    from torch._inductor import config as inductor_config
    from torch._inductor.utils import run_and_get_code

    import_repo()
    from model import MiniPLEConfig

    code_dir = args.out.parent / "codegen"
    code_dir.mkdir(parents=True, exist_ok=False)
    min_numel = args.rows * MiniPLEConfig().d_ff
    results = []
    for variant in args.variants:
        for backend in ("reference", "fused"):
            module, step, clear = codegen_variant(
                variant, backend, args.rows, args.seed, "cuda"
            )
            torch._dynamo.reset()
            with inductor_config.patch(force_disable_caches=True):
                compiled = torch.compile(module, mode=args.compile_mode, dynamic=False)
                clear()
                _, codes = run_and_get_code(step, compiled)
            files = []
            for index, code in enumerate(codes):
                path = code_dir / f"{variant}_{backend}_{index}.py"
                path.write_text(code)
                files.append(
                    {"file": path.name, **codegen_facts.facts(code, min_numel)}
                )
            clear()
            torch.cuda.synchronize()
            base = torch.cuda.memory_allocated()
            torch.cuda.reset_peak_memory_stats()
            step(compiled)
            torch.cuda.synchronize()
            transient = (torch.cuda.max_memory_allocated() - base) / 2**30
            run = functools.partial(step, compiled)
            times = []
            for _ in range(args.iters_per_round):
                clear()
                times.append(cuda_time_ms(run))
            results.append(
                {
                    "variant": variant,
                    "backend": backend,
                    "codes": files,
                    "transient_gib": transient,
                    **summarize(times),
                }
            )
            module = compiled = run = step = clear = None  # free before the next
            torch.cuda.empty_cache()
    return {"variants": results}


def gemm_precision_case(args) -> dict:
    """Time and FP64-referenced error per GEMM shape and precision mode."""
    import gemm_precision
    import torch

    import_repo()
    from model import MiniPLEConfig

    cfg = MiniPLEConfig()
    shapes = gemm_precision.gemm_shapes(args.rows, cfg.d_model, cfg.d_ff)
    has_fp16_acc = hasattr(torch.backends.cuda.matmul, "allow_fp16_accumulation")
    modes = gemm_precision.available_modes(
        has_fp16_acc, gemm_precision.triton is not None
    )
    steps, errors, flops = {}, {}, {}
    for index, (shape, (m, k, n, transposed)) in enumerate(shapes.items()):
        a32, b32 = gemm_precision.make_inputs(
            m, k, n, transposed, "cuda", args.seed + index
        )
        dtypes = {gemm_precision.MODES[mode][0] for mode in modes}
        inputs = {dtype: (a32.to(dtype), b32.to(dtype)) for dtype in dtypes}
        del a32, b32
        for dtype, (a, b) in inputs.items():
            ref = a.double() @ b.double()  # same rounded inputs: accumulation only
            for mode in modes:
                if gemm_precision.MODES[mode][0] != dtype:
                    continue
                name = f"{shape}_{mode}"
                out = gemm_precision.run_mode(mode, a, b)
                errors[name] = gemm_precision.error_stats(out, ref)
                steps[name] = functools.partial(gemm_precision.run_mode, mode, a, b)
                flops[name] = 2 * m * n * k
            del ref, out
            torch.cuda.empty_cache()
    arms, memory = timed_arms(steps, lambda: None)
    results = run_interleaved(arms, args.warmup, args.rounds, args.iters_per_round)
    for name, result in results.items():
        result.update(memory[name])
        result["tflops"] = flops[name] / (result["median_ms"] * 1e9)
    return {
        "shapes": {name: list(shape) for name, shape in shapes.items()},
        "modes": modes,
        "cublas_fp16_accumulation_available": has_fp16_acc,
        "arms": results,
        "errors": errors,
    }


CASES = {
    "loss-head": loss_head_case,
    "mlp": mlp_case,
    "rope": rope_case,
    "sink": sink_case,
    "qkv": qkv_case,
    "norm": norm_case,
    "muon": muon_case,
}


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument(
        "--case",
        choices=(*CASES, "mlp-inductor", "mlp-codegen", "gemm-precision"),
        required=True,
    )
    parser.add_argument("--widths", type=int, nargs="+", default=[10240, 14336, 32768])
    parser.add_argument("--chunk-mem-consts", type=int, nargs="+", default=[1, 4])
    parser.add_argument("--rows", type=int, default=20 * 2048)
    parser.add_argument("--grad-accum", type=int, default=4)
    parser.add_argument("--warmup", type=int, default=10)
    parser.add_argument("--rounds", type=int, default=6)
    parser.add_argument("--iters-per-round", type=int, default=10)
    parser.add_argument("--compiles", type=int, default=3)
    parser.add_argument("--compile-mode", default="max-autotune-no-cudagraphs")
    parser.add_argument(
        "--gemm-backends",
        default=None,
        help="mlp-inductor: Inductor max_autotune_gemm_backends (default: Inductor's)",
    )
    parser.add_argument(
        "--mlp-layout",
        choices=("2d", "3d"),
        default="2d",
        help="mlp: input [rows, d_model] (default, as in suites 01/03) or the "
        "model's [batch, seq, d_model], which adds the pre-fix fused arm",
    )
    parser.add_argument(
        "--variants",
        nargs="+",
        choices=CODEGEN_VARIANTS,
        default=list(CODEGEN_VARIANTS),
        help="mlp-codegen: contexts to compile (default: all)",
    )
    parser.add_argument("--seed", type=int, default=1337)
    parser.add_argument("--out", type=Path, required=True)
    return parser.parse_args(argv)


def main(argv=None) -> int:
    args = parse_args(argv)
    if args.out.exists():
        raise SystemExit(f"{args.out} exists; use a fresh output path")
    record = {
        "label": LABEL,
        "case": args.case,
        "args": {
            k: str(v) if isinstance(v, Path) else v for k, v in vars(args).items()
        },
        "environment": environment(),
    }
    if args.case == "mlp-inductor":
        record.update(mlp_inductor_case(args))
        for result in record["compiles"]:
            print(json.dumps(result))
    elif args.case == "gemm-precision":
        record.update(gemm_precision_case(args))
        for name, result in record["arms"].items():
            error = record["errors"][name]
            print(
                f"{name:34} median {result['median_ms']:8.3f} ms  "
                f"IQR {result['iqr_ms']:6.3f}  {result['tflops']:6.1f} TFLOP/s  "
                f"rel_fro {error['rel_fro']:.2e}  nonfinite {error['nonfinite']}"
            )
    elif args.case == "mlp-codegen":
        record.update(mlp_codegen_case(args))
        for result in record["variants"]:
            print(json.dumps(result))
    else:
        steps, clear = CASES[args.case](args)
        arms, memory = timed_arms(steps, clear)
        results = run_interleaved(arms, args.warmup, args.rounds, args.iters_per_round)
        for name in results:
            results[name].update(memory[name])
        record["arms"] = results
        for name, result in results.items():
            print(
                f"{name:36} median {result['median_ms']:8.3f} ms  "
                f"IQR {result['iqr_ms']:6.3f}  n={result['n']}  "
                f"transient {result['transient_gib']:.3f} GiB"
            )
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(record, indent=2) + "\n")
    print(LABEL)
    return 0


if __name__ == "__main__":
    sys.exit(main())
