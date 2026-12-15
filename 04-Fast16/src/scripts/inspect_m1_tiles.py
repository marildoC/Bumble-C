"""Static and Nsight Compute inspection of the M1 / M1-E Triton GEMMs (row 85).

Not a timing. Two modes:

``--offline`` (no GPU needed): compile every kernel variant for sm_86 with the
installed Triton and its bundled ptxas, with the specialization the model's
launches get (unit strides as constexprs, 16-divisible pointers, sizes and
strides). For each variant it records registers, local memory (spills),
static shared memory, CTAs per SM (limits from registers, shared memory and
threads), waves at the reference shape, and PTX/SASS facts: cp.async width,
global load/store vector widths, the shared-memory traffic of the epilogue
layout conversion, barriers, MMA count and the SASS instruction count.

``--ncu``: if Nsight Compute (``ncu``) is on PATH, profile one launch of each
main variant at the reference shape (shared-memory bank conflicts, DRAM bytes,
L2 hit rate, tensor-pipe activity, achieved occupancy). Without ``ncu``, or
when the container forbids GPU performance counters, it records why and
exits 0.

Usage:
  python scripts/inspect_m1_tiles.py --offline --out runs/x/inspect.json
  python scripts/inspect_m1_tiles.py --ncu --out runs/x/ncu.json
"""

from __future__ import annotations

import argparse
import json
import math
import re
import shutil
import subprocess
import sys
import tempfile
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]

# sm_86 (RTX 3090 / A10 / A10G) limits per SM.
SM86 = {
    "registers": 65536,
    "register_unit": 256,  # registers are allocated per warp in units of 256
    "max_warps": 48,
    "max_ctas": 16,
    "shared_bytes": 102400,  # 100 KiB usable per SM
    "shared_reserved": 1024,  # reserved by the driver per CTA
    "sms": 82,  # RTX 3090
}
SHAPE = {"M": 40960, "N": 3072, "K": 640}  # 20 x 2048 tokens, d_ff, d_model
NCU_METRICS = (
    "gpu__time_duration.sum",
    "dram__bytes_read.sum",
    "dram__bytes_write.sum",
    "lts__t_sector_hit_rate.pct",
    "l1tex__data_bank_conflicts_pipe_lsu_mem_shared_op_st.sum",
    "l1tex__data_bank_conflicts_pipe_lsu_mem_shared_op_ld.sum",
    "l1tex__data_pipe_lsu_wavefronts_mem_shared_op_st.sum",
    "l1tex__data_pipe_lsu_wavefronts_mem_shared_op_ld.sum",
    "sm__pipe_tensor_op_hmma_cycles_active.avg.pct_of_peak_sustained_active",
    "sm__warps_active.avg.pct_of_peak_sustained_active",
    "launch__registers_per_thread",
    "launch__occupancy_limit_registers",
    "launch__occupancy_limit_shared_mem",
)


def config(bm, bn, bk, stages, warps, group=8) -> dict:
    return {
        "BLOCK_M": bm,
        "BLOCK_N": bn,
        "BLOCK_K": bk,
        "GROUP_M": group,
        "num_stages": stages,
        "num_warps": warps,
    }


def variants() -> list[dict]:
    """(kernel, direction, epilogue flags, config) of every inspected variant."""
    m1_configs = [
        config(256, 128, 32, 3, 8),
        config(128, 256, 32, 3, 8),
        config(128, 128, 32, 4, 4),
        config(128, 128, 64, 2, 4),
        config(128, 128, 32, 3, 8),
        config(64, 256, 32, 4, 4),
        config(128, 128, 32, 2, 4),
        config(128, 128, 32, 3, 4),
        config(128, 128, 32, 5, 4),
    ]
    even_configs = [
        config(128, 128, 32, 4, 4),
        config(128, 128, 32, 3, 4),
        config(128, 128, 32, 2, 4),
        config(128, 128, 32, 3, 8),
        config(128, 128, 32, 4, 8),
    ]
    result = []
    for backward in (False, True):
        for cfg in m1_configs:
            result.append(
                {"kernel": "m1", "backward": backward, "flags": {}, "config": cfg}
            )
        for cfg in even_configs:
            for even in (True, False):
                flags = {"EVEN": even, "PLAIN": False}
                result.append(
                    {
                        "kernel": "even",
                        "backward": backward,
                        "flags": flags,
                        "config": cfg,
                    }
                )
        for stages in (4, 3):
            flags = {"EVEN": True, "PLAIN": True}
            cfg = config(128, 128, 32, stages, 4)
            result.append(
                {"kernel": "even", "backward": backward, "flags": flags, "config": cfg}
            )
    return result


def variant_name(variant: dict) -> str:
    cfg = variant["config"]
    flags = variant["flags"]
    kind = variant["kernel"]
    if flags.get("PLAIN"):
        kind = "plain"
    elif variant["kernel"] == "even" and not flags.get("EVEN"):
        kind = "even_masked"
    direction = "bwd" if variant["backward"] else "fwd"
    return (
        f"{kind}_{direction}_BM{cfg['BLOCK_M']}_BN{cfg['BLOCK_N']}_BK{cfg['BLOCK_K']}"
        f"_s{cfg['num_stages']}_w{cfg['num_warps']}_G{cfg['GROUP_M']}"
    )


def ceil_to(value: int, unit: int) -> int:
    return -(-value // unit) * unit


def sm86_occupancy(registers: int, warps: int, shared_bytes: int, sm=SM86) -> dict:
    """CTAs per SM allowed by registers, shared memory, threads and the CTA cap."""
    per_warp = ceil_to(registers * 32, sm["register_unit"])
    by_registers = (sm["registers"] // per_warp) // warps
    by_shared = sm["shared_bytes"] // (shared_bytes + sm["shared_reserved"])
    by_warps = sm["max_warps"] // warps
    ctas = min(by_registers, by_shared, by_warps, sm["max_ctas"])
    return {
        "by_registers": by_registers,
        "by_shared": by_shared,
        "by_warps": by_warps,
        "ctas_per_sm": ctas,
        "warps_per_sm": ctas * warps,
        "occupancy": ctas * warps / sm["max_warps"],
    }


def waves(tiles: int, ctas_per_sm: int, sms: int = SM86["sms"]) -> dict:
    """Full waves and the last wave's fill (wave quantization)."""
    concurrent = ctas_per_sm * sms
    count = tiles / concurrent if concurrent else math.inf
    full = math.ceil(count) if concurrent else math.inf
    return {
        "tiles": tiles,
        "concurrent_ctas": concurrent,
        "waves": count,
        "tail_efficiency": count / full if concurrent else 0.0,
    }


def parse_resource_usage(text: str) -> dict:
    """REG / STACK / LOCAL / SHARED of ``cuobjdump -res-usage`` (first function)."""
    result = {}
    for key in ("REG", "STACK", "LOCAL", "SHARED"):
        match = re.search(rf"\b{key}:(\d+)", text)
        result[key.lower()] = int(match.group(1)) if match else None
    return result


def ptx_facts(ptx: str) -> dict:
    """Memory-instruction counts of a PTX listing, by kind and vector width."""
    cp_async = Counter(
        int(size, 0)
        for size in re.findall(
            r"cp\.async\.c[ag]\.shared\.global[^;]*?,\s*(0x[0-9a-f]+|\d+)", ptx
        )
    )
    memory = Counter(
        match.group(1)
        for match in re.finditer(
            r"\b((?:ld|st)\.(?:global|shared)(?:\.[a-z]+)*?(?:\.v[248])?\.[bfsu]\d+)\b",
            ptx,
        )
    )
    return {
        "cp_async_bytes": {str(k): v for k, v in sorted(cp_async.items())},
        "memory_ops": dict(sorted(memory.items())),
        "bar_sync": len(re.findall(r"\bbar\.sync\b|\bbarrier\.sync\b", ptx)),
        "mma_sync": len(re.findall(r"\bmma\.sync\b", ptx)),
        "ldmatrix": len(re.findall(r"\bldmatrix\b", ptx)),
    }


SASS_LINE = re.compile(r"^\s+/\*[0-9a-f]{4,}\*/\s+(?:@!?U?P\w+\s+)?([A-Z][A-Z0-9_.]*)")
SASS_KEYS = (
    "LDGSTS",
    "LDG",
    "STG",
    "LDS",
    "STS",
    "LDSM",
    "BAR",
    "HMMA",
    "ISETP",
    "SEL",
)


def sass_facts(sass: str) -> dict:
    """Total SASS instructions and counts of the memory/MMA/predicate opcodes."""
    opcodes = [m.group(1) for line in sass.splitlines() if (m := SASS_LINE.match(line))]
    base = Counter(op.split(".")[0] for op in opcodes)

    def wide(name: str) -> int:
        return sum(1 for op in opcodes if op.split(".")[0] == name and "128" in op)

    return {
        "instructions": len(opcodes),
        "opcodes": {key: base.get(key, 0) for key in SASS_KEYS},
        "wide_stores": wide("STG"),
        "wide_loads": wide("LDG"),
    }


def tool(name: str) -> str | None:
    """Path of a CUDA binary bundled with Triton, or on PATH."""
    try:
        import triton
    except ImportError:
        return shutil.which(name)
    bundled = Path(triton.__file__).parent / "backends" / "nvidia" / "bin" / name
    return str(bundled) if bundled.is_file() else shutil.which(name)


def kernel_function(kernel: str):
    sys.path.insert(0, str(ROOT))
    if kernel == "m1":
        import fp16_mlp

        return fp16_mlp._relu2_gemm_kernel
    import fp16_mlp_even

    return fp16_mlp_even._relu2_gemm_even_kernel


def specialization(arg_names, backward: bool, constexprs: dict):
    """Signature, constexprs and divisibility attributes of the model's launches.

    Forward reads B = W1.T (unit stride along K), backward B = W2 (unit stride
    along N); A and the outputs are row-major. Triton specializes unit strides
    to constexprs and marks 16-divisible pointers and integers.
    """
    unit = ("stride_ak", "stride_cn") + (("stride_bn",) if backward else ("stride_bk",))
    constants = {name: 1 for name in unit}
    constants.update(constexprs)
    signature = {}
    attrs = {}
    for index, name in enumerate(arg_names):
        if name in constants:
            signature[name] = "constexpr"
        else:
            signature[name] = "*fp16" if name.endswith("_ptr") else "i32"
            attrs[(index,)] = [["tt.divisibility", 16]]
    return signature, constants, attrs


def compile_variant(variant: dict) -> dict:
    """Compile one variant for sm_86 and collect its static facts."""
    import triton
    from triton.backends.compiler import GPUTarget
    from triton.compiler import ASTSource

    fn = kernel_function(variant["kernel"])
    cfg = variant["config"]
    constexprs = {
        "BACKWARD": variant["backward"],
        "FP16_ACC": True,
        **{k: cfg[k] for k in ("BLOCK_M", "BLOCK_N", "BLOCK_K", "GROUP_M")},
        **variant["flags"],
    }
    signature, constants, attrs = specialization(
        fn.arg_names, variant["backward"], constexprs
    )
    source = ASTSource(fn, signature, constants, attrs)
    options = {"num_warps": cfg["num_warps"], "num_stages": cfg["num_stages"]}
    compiled = triton.compile(source, target=GPUTarget("cuda", 86, 32), options=options)
    facts = {"shared_bytes": compiled.metadata.shared}
    with tempfile.TemporaryDirectory() as tmp:
        cubin = Path(tmp) / "kernel.cubin"
        cubin.write_bytes(compiled.asm["cubin"])
        cuobjdump = tool("cuobjdump")
        if cuobjdump:
            usage = subprocess.run(
                [cuobjdump, "-res-usage", str(cubin)],
                capture_output=True,
                text=True,
                check=False,
            )
            facts.update(parse_resource_usage(usage.stdout))
            sass = subprocess.run(
                [cuobjdump, "-sass", str(cubin)],
                capture_output=True,
                text=True,
                check=False,
            )
            facts["sass"] = sass_facts(sass.stdout)
    facts["ptx"] = ptx_facts(compiled.asm["ptx"])
    if facts.get("reg") is not None:
        occupancy = sm86_occupancy(
            facts["reg"], cfg["num_warps"], facts["shared_bytes"]
        )
        tiles = math.ceil(SHAPE["M"] / cfg["BLOCK_M"]) * math.ceil(
            SHAPE["N"] / cfg["BLOCK_N"]
        )
        facts["occupancy"] = occupancy
        facts["waves"] = waves(tiles, occupancy["ctas_per_sm"])
    return facts


def offline(out: Path) -> dict:
    import triton
    from triton.compiler.errors import CompilationError

    records = {}
    for variant in variants():
        name = variant_name(variant)
        try:
            records[name] = {**variant, **compile_variant(variant)}
        except (CompilationError, RuntimeError, OSError, ValueError) as exc:
            # a config that cannot compile is a result
            records[name] = {**variant, "error": f"{type(exc).__name__}: {exc}"[:300]}
        row = records[name]
        print(
            f"{name:48} reg {row.get('reg')} local {row.get('local')} "
            f"shared {row.get('shared_bytes')} "
            f"ctas/SM {row.get('occupancy', {}).get('ctas_per_sm')} "
            f"sass {row.get('sass', {}).get('instructions')}"
        )
    return {
        "label": "static inspection (offline sm_86 compile); not a timing",
        "triton": triton.__version__,
        "ptxas": tool("ptxas"),
        "shape": SHAPE,
        "sm86": SM86,
        "variants": records,
    }


NCU_TARGETS = (  # (label, kernel, backward, EVEN, num_stages), launch order
    ("m1_fwd_s4", "m1", False, None, 4),
    ("m1_bwd_s4", "m1", True, None, 4),
    ("even_fwd_s4", "even", False, True, 4),
    ("even_bwd_s4", "even", True, True, 4),
    ("even_fwd_s3", "even", False, True, 3),
    ("even_bwd_s3", "even", True, True, 3),
)


def ncu_target() -> int:
    """Launch each NCU_TARGETS kernel once at the reference shape (CUDA)."""
    import torch

    sys.path.insert(0, str(ROOT))
    import fp16_mlp
    import fp16_mlp_even

    m, n, k = SHAPE["M"], SHAPE["N"], SHAPE["K"]
    torch.manual_seed(0)
    x = torch.randn(m, k, device="cuda").half()
    w1 = (torch.randn(n, k, device="cuda") * 0.02).half()
    w2 = (torch.randn(k, n, device="cuda") * 0.02).half()
    h = torch.randn(m, n, device="cuda").half()
    out = torch.empty_like(h)
    out2 = torch.empty_like(h)
    for label, kernel, backward, even, stages in NCU_TARGETS:
        meta = config(128, 128, 32, stages, 4)
        if kernel == "m1":
            if backward:
                fp16_mlp.launch_relu2_grad(
                    x, w2, h, out, kernel=fp16_mlp._relu2_gemm_kernel, **meta
                )
            else:
                fp16_mlp.launch_fc1_relu2(
                    x, w1, out, out2, kernel=fp16_mlp._relu2_gemm_kernel, **meta
                )
        else:
            module = fp16_mlp_even
            launch = module.launch_relu2_grad if backward else module.launch_fc1_relu2
            second = (w2, h, out) if backward else (w1, out, out2)
            launch(x, *second, even=even, kernel=module._relu2_gemm_even_kernel, **meta)
        torch.cuda.synchronize()
        print(f"launched {label}", flush=True)
    return 0


def parse_ncu_csv(text: str) -> list[dict]:
    """Rows of ``ncu --csv --page raw`` output (header line first, units second)."""
    lines = [line for line in text.splitlines() if line.startswith('"')]
    if len(lines) < 2:
        return []
    import csv

    rows = list(csv.reader(lines))
    header = rows[0]
    body = [r for r in rows[1:] if r and r[0] != ""]
    return [dict(zip(header, row)) for row in body]


def find_ncu() -> str | None:
    """``ncu`` on PATH or in the CUDA toolkit of the image."""
    found = shutil.which("ncu")
    if found is None and Path("/usr/local/cuda/bin/ncu").is_file():
        found = "/usr/local/cuda/bin/ncu"
    return found


def ncu(out: Path) -> dict:
    executable = find_ncu()
    if executable is None:
        return {"available": False, "reason": "ncu not on PATH"}
    command = [
        executable,
        "--csv",
        "--page",
        "raw",
        "--target-processes",
        "all",
        "--kernel-name",
        "regex:_relu2_gemm",
        "--metrics",
        ",".join(NCU_METRICS),
        sys.executable,
        "-u",
        str(Path(__file__).resolve()),
        "--ncu-target",
    ]
    try:
        result = subprocess.run(
            command, capture_output=True, text=True, timeout=1200, check=False
        )
    except subprocess.TimeoutExpired:
        return {"available": True, "ok": False, "reason": "ncu timed out (1,200 s)"}
    text = result.stdout + "\n" + result.stderr
    (out.parent / "ncu_raw.txt").write_text(text)
    if "ERR_NVGPUCTRPERM" in text:
        return {
            "available": True,
            "ok": False,
            "reason": "ERR_NVGPUCTRPERM: the container may not read GPU counters",
        }
    rows = parse_ncu_csv(result.stdout)
    if result.returncode != 0 or not rows:
        return {
            "available": True,
            "ok": False,
            "reason": f"ncu exit {result.returncode}, {len(rows)} rows",
            "tail": text[-2000:],
        }
    labelled = {}
    for (label, *_), row in zip(NCU_TARGETS, rows):
        labelled[label] = {k: row.get(k) for k in ("Kernel Name", *NCU_METRICS)}
    return {"available": True, "ok": True, "metrics": labelled}


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--offline", action="store_true")
    mode.add_argument("--ncu", action="store_true")
    mode.add_argument("--ncu-target", action="store_true", help=argparse.SUPPRESS)
    parser.add_argument("--out", type=Path)
    args = parser.parse_args(argv)
    if args.ncu_target:
        return ncu_target()
    if args.out is None:
        parser.error("--out is required")
    if args.out.exists():
        raise SystemExit(f"{args.out} exists; use a fresh output path")
    args.out.parent.mkdir(parents=True, exist_ok=True)
    record = offline(args.out) if args.offline else ncu(args.out)
    if args.ncu:
        print(json.dumps(record, indent=2)[:4000])
    args.out.write_text(json.dumps(record, indent=2) + "\n")
    return 0


if __name__ == "__main__":
    sys.exit(main())
