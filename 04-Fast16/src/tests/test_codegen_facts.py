"""CPU checks for scripts/codegen_facts.py on hand-written generated code."""

import json
import sys
import tempfile
import unittest
from contextlib import redirect_stdout
from io import StringIO
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))

import codegen_facts

# Shaped like an Inductor backward wrapper: a pointwise kernel with metadata, a
# template without metadata, and a call() that checks its inputs' shapes.
BACKWARD = """
# kernel path: /tmp/a.py
# Topologically Sorted Source Nodes: [a, h], Original ATen: [aten._to_copy]
# Source node to ATen node mapping:
#   a => convert_element_type
triton_poi_fused__to_copy_0 = async_compile.triton('triton_poi_fused__to_copy_0', '''
@triton.jit
def triton_poi_fused__to_copy_0(in_ptr0, out_ptr0, xnumel, XBLOCK : tl.constexpr):
    xnumel = 1536
    xoffset = tl.program_id(0) * XBLOCK
''', device_str='cuda')

# kernel path: /tmp/b.py
triton_tem_fused_mm_1 = async_compile.triton('triton_tem_fused_mm_1', '''
@triton.jit
def triton_tem_fused_mm_1(arg_A, arg_B, out_ptr0):
    pass
''', device_str='cuda')

# Unsorted Source Nodes: [rsqrt], Original ATen: [aten.rsqrt, aten.mean]
triton_per_fused_mean_rsqrt_2 = async_compile.triton('triton_per_fused_mean_rsqrt_2', '''
def triton_per_fused_mean_rsqrt_2(in_ptr0, xnumel, r0_numel):
    xnumel = 16
    r0_numel = 96
''', device_str='cuda')

def call(args):
    primals_2, mm, view_1, tangents_1 = args
    assert_size_stride(primals_2, (96, ), (1, ))
    assert_size_stride(mm, (16, 96), (96, 1))
    assert_size_stride(view_1, (16, 96), (96, 1))
    assert_size_stride(tangents_1, (16, 32), (32, 1))
    buf0 = empty_strided_cuda((16, 96), (96, 1), torch.bfloat16)
    assert_size_stride(buf0, (16, 96), (96, 1))
    assert_size_stride(mm, (16, 96), (96, 1))
"""

FORWARD = "def call(args):\n    primals_1, = args\n    return (buf0, )\n"


def logged(code: str, trace_id: str = "[1/0]") -> str:
    """The code as TORCH_LOGS=output_code prints it: every line prefixed."""
    prefix = f"V1204 11:43:05.356000 52882 torch/_inductor/graph.py:2345] {trace_id} [__output_code]"
    lines = ["Output code: ", *code.splitlines()]
    body = "\n".join(f"{prefix} {line}" for line in lines)
    return f"{body}\n{prefix} Output code written to: /tmp/x.py\n"


class KernelTableTests(unittest.TestCase):
    def test_kernels_carry_their_own_metadata_and_numel(self):
        table = codegen_facts.kernels(BACKWARD)
        self.assertEqual(
            [k["name"] for k in table],
            [
                "triton_poi_fused__to_copy_0",
                "triton_tem_fused_mm_1",
                "triton_per_fused_mean_rsqrt_2",
            ],
        )
        self.assertEqual(table[0]["source_nodes"], ["a", "h"])
        self.assertEqual(table[0]["aten"], ["aten._to_copy"])
        self.assertEqual(table[0]["xnumel"], 1536)
        # The template has no comment of its own and must not inherit one.
        self.assertEqual((table[1]["source_nodes"], table[1]["xnumel"]), ([], None))
        self.assertEqual(table[2]["aten"], ["aten.rsqrt", "aten.mean"])
        self.assertEqual(table[2]["xnumel"], 16)

    def test_large_elementwise_skips_templates_and_small_kernels(self):
        large = codegen_facts.large_elementwise(BACKWARD, min_numel=1000)
        self.assertEqual([k["name"] for k in large], ["triton_poi_fused__to_copy_0"])
        self.assertEqual(codegen_facts.large_elementwise(BACKWARD, 10**6), [])

    def test_graph_inputs_ignore_buffers_and_repeats(self):
        inputs = codegen_facts.graph_inputs(BACKWARD)
        self.assertEqual(
            [(i["name"], i["shape"], i["numel"]) for i in inputs],
            [
                ("primals_2", [96], 96),
                ("mm", [16, 96], 1536),
                ("view_1", [16, 96], 1536),
                ("tangents_1", [16, 32], 512),
            ],
        )

    def test_facts_classify_backward_and_forward(self):
        facts = codegen_facts.facts(BACKWARD, min_numel=1536)
        self.assertEqual(facts["kind"], "backward")
        self.assertEqual(facts["kernels"], 3)
        self.assertEqual([i["name"] for i in facts["large_inputs"]], ["mm", "view_1"])
        self.assertEqual(codegen_facts.facts(FORWARD, 1)["kind"], "forward")


class LoggedCodeTests(unittest.TestCase):
    def test_split_logged_code_recovers_each_module(self):
        noise = (
            "step 1/120 | loss 9.3 \nV1204 11:43:05 1 x.py:1] [0/0] [__recompiles] y\n"
        )
        text = noise + logged(FORWARD, "[0/0]") + noise + logged(BACKWARD)
        codes = codegen_facts.split_logged_code(text)
        self.assertEqual(len(codes), 2)
        self.assertEqual(codes[0].strip(), FORWARD.strip())
        self.assertEqual(
            codegen_facts.kernels(codes[1]), codegen_facts.kernels(BACKWARD)
        )

    def test_cli_reads_a_log_and_reports_each_module(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "train.log"
            path.write_text(logged(FORWARD) + logged(BACKWARD))
            out = StringIO()
            with redirect_stdout(out):
                codegen_facts.main([str(path), "--min-numel", "1536"])
        report = json.loads(out.getvalue())
        self.assertEqual([r["kind"] for r in report], ["forward", "backward"])
        self.assertEqual(
            report[1]["large_elementwise"][0]["name"], "triton_poi_fused__to_copy_0"
        )


if __name__ == "__main__":
    unittest.main()
