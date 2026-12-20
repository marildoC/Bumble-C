"""Facts from Inductor-generated wrapper code (Track C codegen probes). CPU only.

Inductor writes one Python wrapper module per compiled graph. Each Triton kernel
is defined as ``triton_<kind>_<name>_<n> = async_compile.triton('...', '''<src>''')``
and preceded by a comment naming the FX source nodes and ATen ops it came from.
The functions below list those kernels, the large elementwise ones among them
and the large tensors a backward graph receives (saved activations), so that an
unexpected kernel in a trace can be traced back to the operation that made it.

Input is either generated code (``microbench.py --case mlp-codegen`` writes it
to ``codegen/``; a profile run with ``TORCH_COMPILE_DEBUG=1`` writes one
``output_code.py`` per graph under ``torch_compile_debug/``) or a ``train.log``
produced with ``TORCH_LOGS=output_code``.

Usage:

  python scripts/codegen_facts.py runs/<suite>/<step>/train.log --min-numel 125829120
  python scripts/codegen_facts.py runs/<suite>/<step>/codegen/model_fused_1.py
  python scripts/codegen_facts.py runs/<suite>/<step>/torch_compile_debug/*/torchinductor/*/output_code.py
"""

from __future__ import annotations

import argparse
import json
import math
import re
import sys
from pathlib import Path

KERNEL_DEF = re.compile(
    r"^(triton_\w+) = async_compile\.triton\('[^']*', '''(.*?)'''",
    re.MULTILINE | re.DOTALL,
)
METADATA = re.compile(
    r"^# (?:Topologically Sorted|Unsorted) Source Nodes: \[(.*?)\], "
    r"Original ATen: \[(.*?)\]\s*$",
    re.MULTILINE,
)
XNUMEL = re.compile(r"^\s*xnumel = (\d+)\s*$", re.MULTILINE)
SIZE_ASSERT = re.compile(r"assert_size_stride\((\w+), \(([\d, ]*)\)")
LOGGED_LINE = re.compile(
    r"^[A-Z]\d{4} \S+ \d+ \S+:\d+\](?: \[[^\]]*\])* \[__output_code\] ?"
)


def split_names(text: str) -> list[str]:
    return [item.strip() for item in text.split(",") if item.strip()]


def kernels(code: str) -> list[dict]:
    """Every Triton kernel defined in ``code``, with its source nodes and ATen ops.

    A metadata comment belongs to a kernel only if it lies between the previous
    kernel definition and this one, so kernels without metadata (templates) never
    inherit a neighbour's comment.
    """
    metadata = [
        (match.start(), split_names(match.group(1)), split_names(match.group(2)))
        for match in METADATA.finditer(code)
    ]
    result, previous_end = [], 0
    for match in KERNEL_DEF.finditer(code):
        own = [m for m in metadata if previous_end <= m[0] < match.start()]
        nodes, aten = (own[-1][1], own[-1][2]) if own else ([], [])
        numel = XNUMEL.search(match.group(2))
        result.append(
            {
                "name": match.group(1),
                "source_nodes": nodes,
                "aten": aten,
                "xnumel": int(numel.group(1)) if numel else None,
            }
        )
        previous_end = match.end()
    return result


def large_elementwise(code: str, min_numel: int) -> list[dict]:
    """Non-template Triton kernels over at least ``min_numel`` elements."""
    return [
        kernel
        for kernel in kernels(code)
        if not kernel["name"].startswith("triton_tem")
        and kernel["xnumel"] is not None
        and kernel["xnumel"] >= min_numel
    ]


def graph_inputs(code: str) -> list[dict]:
    """Shapes the graph's ``call`` checks for its inputs (not for its buffers)."""
    seen, result = set(), []
    for name, dims in SIZE_ASSERT.findall(code):
        if name.startswith("buf") or name in seen:
            continue
        seen.add(name)
        shape = [int(dim) for dim in dims.replace(" ", "").split(",") if dim]
        result.append({"name": name, "shape": shape, "numel": math.prod(shape)})
    return result


def is_backward(code: str) -> bool:
    """AOTAutograd names the incoming gradients of a backward graph tangents_<n>."""
    return "tangents_" in code


def facts(code: str, min_numel: int) -> dict:
    inputs = graph_inputs(code)
    return {
        "kind": "backward" if is_backward(code) else "forward",
        "kernels": len(kernels(code)),
        "large_elementwise": large_elementwise(code, min_numel),
        "large_inputs": [item for item in inputs if item["numel"] >= min_numel],
    }


def split_logged_code(log_text: str) -> list[str]:
    """Generated modules from a TORCH_LOGS=output_code log, in compile order."""
    codes, current = [], None
    for line in log_text.splitlines():
        prefix = LOGGED_LINE.match(line)
        if prefix is None:
            continue
        content = line[prefix.end() :]
        if content.startswith("Output code written to"):
            if current is not None:
                codes.append("\n".join(current))
            current = None
        elif content.startswith("Output code:"):
            if current is not None:
                codes.append("\n".join(current))
            current = []
        elif current is not None:
            current.append(content)
    if current is not None:
        codes.append("\n".join(current))
    return codes


def read_codes(path: Path) -> list[str]:
    text = Path(path).read_text()
    if "[__output_code]" in text:
        return split_logged_code(text)
    return [text]


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("paths", type=Path, nargs="+")
    parser.add_argument("--min-numel", type=int, default=40960 * 3072)
    args = parser.parse_args(argv)
    report = []
    for path in args.paths:
        for index, code in enumerate(read_codes(path)):
            report.append(
                {"file": str(path), "code": index, **facts(code, args.min_numel)}
            )
    json.dump(report, sys.stdout, indent=2)
    print()
    return 0


if __name__ == "__main__":
    sys.exit(main())
