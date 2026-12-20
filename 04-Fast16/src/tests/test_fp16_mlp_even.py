"""Checks for M1-E (fp16_mlp_even.py): M1 with an EVEN kernel path, two configs.

CPU tests compare the backend with the reference ReLU2MLP (the CPU fallback runs
the reference composition) and with an independent FP64 autograd, and check its
wiring. The Triton kernel runs on CPU in the Triton interpreter on a shape that
divides the blocks (EVEN path) and on one that does not (masked path), against
FP64 with the error bound of a K-term FP16 sum and against M1's kernel. The CUDA
tests check the real FP16-accumulation error against cuBLAS at the reference
shape, that the EVEN kernel computes M1's arithmetic (same tile config, same
tl.dot sequence: identical bits), and the compiled MLP.
"""

import importlib.util
import json
import os
import subprocess
import sys
import textwrap
import unittest
import unittest.mock
from pathlib import Path

import torch
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import fp16_mlp
import fp16_mlp_even
from model import MiniPLE, MiniPLEConfig, ReLU2MLP
from train import parse_args

HAS_TRITON = importlib.util.find_spec("triton") is not None
CUDA_TRITON = torch.cuda.is_available() and HAS_TRITON
HAS_FP16_ACC = hasattr(torch.backends.cuda.matmul, "allow_fp16_accumulation")
BACKEND = "fused_fp16acc_even"


def tiny_config(**overrides):
    values = {
        "vocab_size": 32,
        "max_seq_len": 8,
        "n_layers": 2,
        "d_model": 8,
        "d_ff": 16,
        "n_heads": 2,
        "n_kv_heads": 1,
        "head_dim": 4,
        "local_window": 4,
        "attention_pattern": "GL",
        "ple_dim": 4,
        "attn_backend": "sdpa",
        "loss_backend": "chunked",
        "ce_chunk_size": 5,
    }
    values.update(overrides)
    return MiniPLEConfig(**values)


def mlp_pair(seed=0):
    torch.manual_seed(seed)
    reference = ReLU2MLP(tiny_config())
    torch.nn.init.normal_(reference.fc2.weight, std=0.2)
    candidate = ReLU2MLP(tiny_config(mlp_backend=BACKEND))
    candidate.load_state_dict(reference.state_dict())
    return reference, candidate


class ConfigTests(unittest.TestCase):
    def test_configs_share_the_blocks_and_include_m1s_model_choice(self):
        for config in fp16_mlp_even.CONFIGS:
            for key, value in fp16_mlp_even.BLOCKS.items():
                self.assertEqual(config[key], value)
        # Row 83 trace: grid 7,680 (128 x 128 tiles), 128 threads, 4 stages.
        m1_choice = {"BLOCK_M": 128, "BLOCK_N": 128, "BLOCK_K": 32}
        m1_choice.update(num_stages=4, num_warps=4)
        self.assertIn(m1_choice, fp16_mlp.AUTOTUNE_CONFIGS)
        self.assertTrue(
            any(
                all(c[k] == v for k, v in m1_choice.items())
                for c in fp16_mlp_even.CONFIGS
            )
        )

    def test_is_even(self):
        blocks = fp16_mlp_even.BLOCKS
        self.assertTrue(fp16_mlp_even.is_even(40960, 3072, 640, blocks))
        self.assertFalse(fp16_mlp_even.is_even(40960 + 1, 3072, 640, blocks))
        self.assertFalse(fp16_mlp_even.is_even(40960, 3072 - 64, 640, blocks))
        self.assertFalse(fp16_mlp_even.is_even(40960, 3072, 640 + 16, blocks))


class FallbackOpTests(unittest.TestCase):
    def test_fc1_relu2_matches_fp64(self):
        torch.manual_seed(0)
        x, w1 = torch.randn(7, 5), torch.randn(11, 5)
        h, a = fp16_mlp_even.fc1_relu2(x, w1)
        exact = x.double() @ w1.double().t()
        torch.testing.assert_close(h, exact.float())
        torch.testing.assert_close(a, exact.clamp_min(0).square().float())

    def test_relu2_grad_boundary_values(self):
        h = torch.tensor([[2.0, 0.0, -0.0, -1.0, float("nan"), 0.5]])
        result = fp16_mlp_even.relu2_grad(torch.ones(1, 1), torch.ones(1, 6), h)
        self.assertEqual(result[0, 0].item(), 4.0)
        for index in (1, 2, 3):  # h <= 0 (including -0.0) gives +0.0
            self.assertEqual(result[0, index].item(), 0.0)
            self.assertFalse(torch.signbit(result[0, index]).item())
        self.assertTrue(torch.isnan(result[0, 4]).item())

    def test_function_gradients_match_fp64_autograd(self):
        torch.manual_seed(1)
        x, w1, w2 = torch.randn(9, 6), torch.randn(10, 6), torch.randn(6, 10) / 3
        grad = torch.randn(9, 6)
        leaves = [t.clone().requires_grad_(True) for t in (x, w1, w2)]
        y = fp16_mlp_even.relu2_mlp(*leaves)
        y.backward(grad)
        exact = [t.detach().double().requires_grad_(True) for t in (x, w1, w2)]
        y_exact = F.relu(exact[0] @ exact[1].t()).square() @ exact[2].t()
        y_exact.backward(grad.double())
        torch.testing.assert_close(y.double(), y_exact, rtol=1e-5, atol=1e-5)
        for got, want in zip(leaves, exact):
            torch.testing.assert_close(
                got.grad.double(), want.grad, rtol=1e-5, atol=1e-5
            )


class WiringTests(unittest.TestCase):
    def test_matches_relu2mlp_and_saves_h_and_a(self):
        reference, candidate = mlp_pair()
        x = torch.randn(2, 3, 8)
        grad = torch.randn(2, 3, 8)
        outputs = {}
        for name, module in (("reference", reference), ("candidate", candidate)):
            shapes = []

            def pack(tensor, shapes=shapes):
                shapes.append(tuple(tensor.shape))
                return tensor

            inp = x.clone().requires_grad_(True)
            with torch.autograd.graph.saved_tensors_hooks(pack, lambda t: t):
                y = module(inp)
            y.backward(grad)
            outputs[name] = [y.detach(), inp.grad] + [
                p.grad for p in module.parameters()
            ]
            wide = sum(1 for s in shapes if torch.Size(s).numel() == 6 * 16)
            outputs[name + "_wide"] = wide
        self.assertEqual(outputs["candidate_wide"], 2)  # h and relu(h)**2
        for ref, got in zip(outputs["reference"], outputs["candidate"]):
            torch.testing.assert_close(got, ref)

    def test_no_grad_uses_the_reference_ops(self):
        reference, candidate = mlp_pair()
        x = torch.randn(2, 3, 8)
        patch = unittest.mock.patch.object(
            fp16_mlp_even._ReLU2MLPEven, "apply", side_effect=AssertionError("called")
        )
        with patch, torch.no_grad():
            self.assertTrue(torch.equal(candidate(x), reference(x)))

    def test_whole_model_eager_and_aot_eager_match_reference(self):
        results = {}
        for backend in ("reference", BACKEND):
            for compile_backend in (None, "aot_eager"):
                torch.manual_seed(3)
                model = MiniPLE(tiny_config(mlp_backend=backend))
                with torch.no_grad():
                    for block in model.blocks:
                        block.mlp.fc2.weight.normal_(0.0, 0.2)
                forward = model
                if compile_backend is not None:
                    torch._dynamo.reset()
                    forward = torch.compile(
                        model, backend=compile_backend, dynamic=False, fullgraph=True
                    )
                generator = torch.Generator().manual_seed(4)
                ids = torch.randint(0, 32, (2, 8), generator=generator)
                targets = torch.randint(0, 32, (2, 8), generator=generator)
                loss = forward(ids, targets)
                loss.backward()
                grads = {n: p.grad.clone() for n, p in model.named_parameters()}
                results[backend, compile_backend] = (loss.detach(), grads)
                torch._dynamo.reset()
        ref_loss, ref_grads = results["reference", None]
        for key, (loss, grads) in results.items():
            with self.subTest(key=key):
                torch.testing.assert_close(loss, ref_loss, rtol=1e-6, atol=1e-6)
                for name, value in ref_grads.items():
                    torch.testing.assert_close(
                        grads[name], value, rtol=1e-4, atol=1e-6, msg=name
                    )

    def test_config_cli_and_a11_requirement(self):
        tiny_config(mlp_backend=BACKEND).validate()
        reference = MiniPLE(tiny_config())
        candidate = MiniPLE(tiny_config(mlp_backend=BACKEND))
        self.assertEqual(set(reference.state_dict()), set(candidate.state_dict()))
        argv = ["train.py", "--data-dir", "unused", "--mlp-backend", BACKEND]
        with unittest.mock.patch.object(sys, "argv", argv):
            self.assertEqual(parse_args().mlp_backend, BACKEND)
        fp16_mlp.validate_mlp_backend(BACKEND, torch.float16, True, "all")
        for dtype, accum, mode in (
            (torch.bfloat16, True, "all"),
            (torch.float16, False, "all"),
            (torch.float16, True, "forward"),
        ):
            with self.assertRaisesRegex(ValueError, BACKEND):
                fp16_mlp.validate_mlp_backend(BACKEND, dtype, accum, mode)


INTERPRETER_SCRIPT = textwrap.dedent(
    """
    import json, sys, torch
    sys.path.insert(0, sys.argv[1])
    import fp16_mlp, fp16_mlp_even as E

    U = 2.0**-11  # FP16 unit roundoff

    def gamma(k):
        return k * U / (1 - k * U)

    torch.manual_seed(0)
    facts = {}
    blocks = dict(BLOCK_M=16, BLOCK_N=16, BLOCK_K=16)
    for label, (m, k, n) in (("even", (48, 32, 64)), ("masked", (37, 29, 45))):
        even = E.is_even(m, n, k, blocks)
        facts[f"{label}_path_selected"] = even == (label == "even")
        x = torch.randn(m, k).half()
        w1 = (torch.randn(n, k) / 4).half()
        x[0, 0] = float("nan")
        exact = x.double() @ w1.double().t()
        finite = torch.isfinite(exact)
        bound = gamma(k) * (x.double().abs() @ w1.double().abs().t())
        bound += exact.abs() * U + 2.0**-24
        ref_h = torch.empty(m, n, dtype=torch.half)
        ref_a = torch.empty_like(ref_h)
        meta = dict(blocks, GROUP_M=2)
        fp16_mlp.launch_fc1_relu2(
            x, w1, ref_h, ref_a, kernel=fp16_mlp._relu2_gemm_kernel, **meta
        )
        for group in (1, 2, 64):  # row-major, grouped, column-major
            h = torch.empty(m, n, dtype=torch.half)
            a = torch.empty_like(h)
            E.launch_fc1_relu2(
                x, w1, h, a, even=even, kernel=E._relu2_gemm_even_kernel,
                **dict(blocks, GROUP_M=group),
            )
            key = f"{label}_G{group}"
            facts[key + "_h_within_bound"] = bool(
                ((h.double() - exact).abs()[finite] <= bound[finite]).all()
            )
            a_from_h = torch.relu(h.float()).square().half()
            facts[key + "_a_is_relu2_of_h"] = bool(torch.equal(a[finite], a_from_h[finite]))
            facts[key + "_nan_row"] = bool(torch.isnan(h[0]).all() and torch.isnan(a[0]).all())
            facts[key + "_same_as_m1"] = bool(
                torch.equal(h[finite], ref_h[finite]) and torch.equal(a[finite], ref_a[finite])
            )
        plain = torch.empty(m, n, dtype=torch.half)
        E.launch_fc1_relu2(
            x, w1, ref_a, plain, even=even, plain=True,
            kernel=E._relu2_gemm_even_kernel, **meta,
        )
        facts[f"{label}_plain_is_h"] = bool(torch.equal(plain[finite], ref_h[finite]))

        dy = torch.randn(m, k).half()
        w2 = (torch.randn(k, n) / 4).half()
        hh = torch.randn(m, n).half()
        hh[1, :4] = torch.tensor([0.0, -0.0, -1.0, float("nan")]).half()
        out = torch.empty(m, n, dtype=torch.half)
        E.launch_relu2_grad(
            dy, w2, hh, out, even=even, kernel=E._relu2_gemm_even_kernel, **meta
        )
        ref = torch.empty_like(out)
        fp16_mlp.launch_relu2_grad(
            dy, w2, hh, ref, kernel=fp16_mlp._relu2_gemm_kernel, **meta
        )
        hd = hh.double()
        da = dy.double() @ w2.double()
        exact_dh = torch.where(hd <= 0, torch.zeros_like(da), da * 2 * hd)
        da_bound = gamma(k) * (dy.double().abs() @ w2.double().abs()) + da.abs() * U
        dh_bound = 2 * hd.abs() * da_bound + exact_dh.abs() * U + 2.0**-24
        keep = torch.isfinite(exact_dh)
        facts[f"{label}_dh_within_bound"] = bool(
            ((out.double() - exact_dh).abs()[keep] <= dh_bound[keep]).all()
        )
        masked = out[1, :3]
        facts[f"{label}_masked_positive_zero"] = bool(
            (masked == 0).all() and not torch.signbit(masked).any()
        )
        facts[f"{label}_nan_h_kept"] = bool(torch.isnan(out[1, 3]))
        facts[f"{label}_dh_same_as_m1"] = bool(torch.equal(out[keep], ref[keep]))
    print(json.dumps(facts))
    """
)


@unittest.skipUnless(HAS_TRITON, "Triton is not installed")
@unittest.skipIf(
    torch.cuda.is_available(),
    "CPU substitute for the CUDA kernel tests, which run instead on a GPU machine",
)
class TritonInterpreterTests(unittest.TestCase):
    def test_even_and_masked_paths(self):
        result = subprocess.run(
            [sys.executable, "-c", INTERPRETER_SCRIPT, str(ROOT)],
            env={**os.environ, "TRITON_INTERPRET": "1"},
            capture_output=True,
            text=True,
            check=False,
        )
        self.assertEqual(result.returncode, 0, result.stderr[-3000:])
        facts = json.loads(result.stdout.strip().splitlines()[-1])
        self.assertGreater(len(facts), 20)
        for key, value in facts.items():
            self.assertTrue(value, (key, facts))


def cublas_fp16_acc(fn):
    matmul = torch.backends.cuda.matmul
    previous = matmul.allow_fp16_accumulation
    matmul.allow_fp16_accumulation = True
    try:
        return fn()
    finally:
        matmul.allow_fp16_accumulation = previous


def mean_abs_error(got, exact, keep):
    return (got.double() - exact)[keep].abs().mean().item()


def m1_fixed(stages):
    return {
        "BLOCK_M": 128,
        "BLOCK_N": 128,
        "BLOCK_K": 32,
        "GROUP_M": 8,
        "num_stages": stages,
        "num_warps": 4,
    }


@unittest.skipUnless(CUDA_TRITON and HAS_FP16_ACC, "needs CUDA, Triton, FP16 acc")
class CudaTests(unittest.TestCase):
    """At the reference shape: 40,960 rows, d_model 640, d_ff 3,072."""

    def test_fc1_error_no_worse_than_cublas_and_m1_arithmetic(self):
        torch.manual_seed(5)
        x = torch.randn(40960, 640, device="cuda").half()
        w1 = (torch.randn(3072, 640, device="cuda") / 640**0.5).half()
        h, a = fp16_mlp_even.fc1_relu2(x, w1)
        reference = cublas_fp16_acc(lambda: x @ w1.t())
        exact = x.double() @ w1.double().t()
        keep = torch.isfinite(exact)
        # Both accumulate 640 terms in FP16; allow 2x cuBLAS's mean error.
        self.assertLessEqual(
            mean_abs_error(h, exact, keep), 2 * mean_abs_error(reference, exact, keep)
        )
        self.assertTrue(torch.equal(a, torch.relu(h.float()).square().half()))
        # Same tile config as M1's kernel: the same tl.dot sequence per output,
        # so the EVEN path (no masks) must give M1's bits, at either stage count.
        m1_h, m1_a = torch.empty_like(h), torch.empty_like(h)
        fp16_mlp.launch_fc1_relu2(
            x, w1, m1_h, m1_a, kernel=fp16_mlp._relu2_gemm_kernel, **m1_fixed(4)
        )
        self.assertTrue(torch.equal(h, m1_h) and torch.equal(a, m1_a))
        for stages in (3, 4):
            even_h, even_a = torch.empty_like(h), torch.empty_like(h)
            fp16_mlp_even.launch_fc1_relu2(
                x, w1, even_h, even_a, even=True,
                kernel=fp16_mlp_even._relu2_gemm_even_kernel, **m1_fixed(stages),
            )  # fmt: skip
            self.assertTrue(torch.equal(even_h, m1_h), stages)
            self.assertTrue(torch.equal(even_a, m1_a), stages)

    def test_relu2_grad_error_no_worse_than_cublas_and_m1_arithmetic(self):
        torch.manual_seed(6)
        dy = (torch.randn(40960, 640, device="cuda") / 8).half()
        w2 = (torch.randn(640, 3072, device="cuda") / 8).half()
        h = torch.randn(40960, 3072, device="cuda").half()
        h[0, :3] = torch.tensor([0.0, -0.0, float("nan")], device="cuda").half()
        fused = fp16_mlp_even.relu2_grad(dy, w2, h)
        reference = cublas_fp16_acc(lambda: fp16_mlp.relu2_grad_reference(dy, w2, h))
        hd = h.double()
        exact = torch.where(hd <= 0, 0.0, (dy.double() @ w2.double()) * 2 * hd)
        keep = torch.isfinite(exact)
        self.assertLessEqual(
            mean_abs_error(fused, exact, keep),
            2 * mean_abs_error(reference, exact, keep),
        )
        self.assertTrue((fused[h <= 0] == 0).all().item())
        self.assertFalse(torch.signbit(fused[0, :2]).any().item())
        self.assertTrue(torch.isnan(fused[0, 2]).item())
        m1 = torch.empty_like(h)
        fp16_mlp.launch_relu2_grad(
            dy, w2, h, m1, kernel=fp16_mlp._relu2_gemm_kernel, **m1_fixed(4)
        )
        self.assertTrue(torch.equal(fused.isnan(), m1.isnan()))
        self.assertTrue(torch.equal(fused[keep], m1[keep]))

    def test_masked_path_on_an_uneven_shape(self):
        torch.manual_seed(9)
        m, k, n = 1000, 600, 3000  # no dimension divides its block
        self.assertFalse(fp16_mlp_even.is_even(m, n, k, fp16_mlp_even.BLOCKS))
        x = torch.randn(m, k, device="cuda").half()
        w1 = (torch.randn(n, k, device="cuda") / k**0.5).half()
        h, a = fp16_mlp_even.fc1_relu2(x, w1)
        exact = x.double() @ w1.double().t()
        reference = cublas_fp16_acc(lambda: x @ w1.t())
        keep = torch.isfinite(exact)
        self.assertLessEqual(
            mean_abs_error(h, exact, keep), 2 * mean_abs_error(reference, exact, keep)
        )
        self.assertTrue(torch.equal(a, torch.relu(h.float()).square().half()))

    def test_compiled_mlp_no_graph_break_no_elementwise_pass(self):
        sys.path.insert(0, str(ROOT / "scripts"))
        import codegen_facts
        from torch._inductor.utils import run_and_get_code

        from fp16_accum import fp16_accumulation_context

        cfg = MiniPLEConfig()
        batch, seq = 20, 2048
        x = torch.randn(batch, seq, cfg.d_model, device="cuda").half()
        grad = torch.randn_like(x)
        results, facts, sources = {}, {}, {}
        for backend in ("fused_fp16acc", BACKEND):
            torch.manual_seed(8)
            module = ReLU2MLP(MiniPLEConfig(mlp_backend=backend)).cuda()
            torch.nn.init.normal_(module.fc2.weight, std=0.02)
            torch._dynamo.reset()
            compiled = torch.compile(module, dynamic=False, fullgraph=True)
            inp = x.clone().requires_grad_(True)

            def run(compiled=compiled, inp=inp):
                with torch.autocast("cuda", dtype=torch.float16):
                    y = compiled(inp)
                y.backward(grad)
                return y

            with fp16_accumulation_context(True):
                y, codes = run_and_get_code(run)
            results[backend] = [y.float(), inp.grad.float()] + [
                p.grad.float() for p in module.parameters()
            ]
            facts[backend] = [
                codegen_facts.facts(code, batch * seq * cfg.d_ff) for code in codes
            ]
            sources[backend] = "\n".join(codes)
        torch._dynamo.reset()
        for graph in facts[BACKEND]:
            self.assertEqual(graph["large_elementwise"], [], graph)
        backward = [g for g in facts[BACKEND] if g["kind"] == "backward"]
        self.assertEqual(len(backward[0]["large_inputs"]), 2, backward[0])
        self.assertIn("_relu2_gemm_even_kernel", sources[BACKEND])
        # Both backends use 128 x 128 x 32 tiles here (M1's model choice), but
        # M1's autotuner may pick another config: compare within FP16 noise.
        for ref, got in zip(results["fused_fp16acc"], results[BACKEND]):
            scale = ref.abs().max().clamp_min(1e-6)
            self.assertLess(((got - ref).abs().max() / scale).item(), 2**-4)


if __name__ == "__main__":
    unittest.main()
