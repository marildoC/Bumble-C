"""Checks for A7a (fused_mlp.py): CPU fallback, wiring, Triton kernel and CUDA path.

CPU tests compare the fused MLP with ReLU2MLP bit for bit (same ops on CPU) and
the op against an independent FP64 composition. The Triton kernel itself runs on
CPU in the Triton interpreter (FP16: the interpreter has no BF16); BF16 and the
compiled CUDA path are checked by the CUDA tests on the GPU.
"""

import importlib.util
import json
import math
import os
import subprocess
import sys
import textwrap
import unittest
import unittest.mock
from dataclasses import asdict
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import fused_mlp
from model import MiniPLE, MiniPLEConfig, ReLU2MLP

HAS_TRITON = importlib.util.find_spec("triton") is not None
CUDA_TRITON = torch.cuda.is_available() and HAS_TRITON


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


def fp64_reference(dy, w2, h):
    """Independent FP64 dh = where(h <= 0, 0, (dy @ w2) * 2h)."""
    da = dy.double() @ w2.double()
    hd = h.double()
    return torch.where(hd <= 0, torch.zeros_like(da), da * 2 * hd)


def mlp_pair(dtype=torch.float32, seed=0):
    torch.manual_seed(seed)
    reference = ReLU2MLP(tiny_config())
    fused = ReLU2MLP(tiny_config(mlp_backend="fused"))
    fused.load_state_dict(reference.state_dict())
    for module in (reference, fused):
        torch.nn.init.normal_(module.fc2.weight, std=0.2)
    fused.load_state_dict(reference.state_dict())
    return reference, fused


def forward_backward(module, x, grad, autocast):
    module.zero_grad(set_to_none=True)
    x = x.clone().requires_grad_(True)
    with torch.autocast("cpu", dtype=torch.bfloat16, enabled=autocast):
        y = module(x)
    y.backward(grad.to(y.dtype))
    grads = {name: p.grad.clone() for name, p in module.named_parameters()}
    return y.detach(), x.grad.clone(), grads


class FallbackOpTests(unittest.TestCase):
    def test_fp32_fallback_matches_fp64_on_odd_shapes(self):
        torch.manual_seed(0)
        dy, w2, h = torch.randn(7, 5), torch.randn(5, 11), torch.randn(7, 11)
        result = fused_mlp.relu2_grad_mm(dy, w2, h)
        # An FP32 GEMM plus one FP32 multiply: compare at FP32 tolerances (casting
        # the result to FP64 first would apply FP64 tolerances to FP32 rounding).
        torch.testing.assert_close(result, fp64_reference(dy, w2, h).float())

    def test_boundary_values_follow_threshold_backward(self):
        dy = torch.ones(1, 1)
        w2 = torch.ones(1, 6)
        h = torch.tensor([[2.0, 0.0, -0.0, -1.0, float("nan"), 0.5]])
        result = fused_mlp.relu2_grad_mm(dy, w2, h)
        self.assertEqual(result[0, 0].item(), 4.0)
        for index in (1, 2, 3):  # h <= 0 (including -0.0) gives +0.0
            self.assertEqual(result[0, index].item(), 0.0)
            self.assertFalse(torch.signbit(result[0, index]).item())
        self.assertTrue(torch.isnan(result[0, 4]).item())  # NaN h is not masked
        inf_dy = torch.tensor([[float("inf")]])
        inf_result = fused_mlp.relu2_grad_mm(inf_dy, w2, h)
        self.assertEqual(inf_result[0, 0].item(), float("inf"))
        self.assertEqual(inf_result[0, 3].item(), 0.0)  # masked even for inf da

    def test_bf16_fallback_rounds_like_the_reference_backward(self):
        torch.manual_seed(1)
        dy = torch.randn(9, 6).bfloat16()
        w2 = torch.randn(6, 10).bfloat16()
        h = torch.randn(9, 10).bfloat16()
        da = dy @ w2  # BF16 GEMM output, as in the reference
        expected = torch.where(h <= 0, 0.0, da * (2 * h))
        self.assertTrue(torch.equal(fused_mlp.relu2_grad_mm(dy, w2, h), expected))


def saved_tensor_shapes(module, x, autocast):
    """Shapes autograd saves for the backward during one forward (eager)."""
    shapes = []

    def pack(tensor):
        shapes.append(tuple(tensor.shape))
        return tensor

    x = x.clone().requires_grad_(True)
    hooks = torch.autograd.graph.saved_tensors_hooks(pack, lambda t: t)
    with hooks, torch.autocast("cpu", dtype=torch.bfloat16, enabled=autocast):
        module(x)
    return shapes


class PrologueBackendTests(unittest.TestCase):
    """A7b-lite (mlp_backend="fused_prologue"): saves only h; dW2 rebuilds a."""

    def test_wgrad_fallback_is_the_reference_weight_gradient(self):
        torch.manual_seed(4)
        dy = torch.randn(9, 6).bfloat16()
        h = torch.randn(9, 10).bfloat16()
        a = torch.relu(h).square()  # the reference's stored activation (BF16)
        self.assertTrue(torch.equal(fused_mlp.relu2_wgrad_mm(dy, h), dy.t() @ a))
        dy32, h32 = dy.float(), h.float()
        expected = dy32.double().t() @ torch.relu(h32.double()).square()
        torch.testing.assert_close(
            fused_mlp.relu2_wgrad_mm(dy32, h32), expected.float()
        )

    def test_bit_identical_to_relu2mlp_fp32_and_bf16(self):
        torch.manual_seed(2)
        x = torch.randn(2, 3, 8)
        grad = torch.randn(2, 3, 8)
        for autocast in (False, True):
            with self.subTest(autocast=autocast):
                reference, _ = mlp_pair()
                prologue = ReLU2MLP(tiny_config(mlp_backend="fused_prologue"))
                prologue.load_state_dict(reference.state_dict())
                ref = forward_backward(reference, x, grad, autocast)
                out = forward_backward(prologue, x, grad, autocast)
                self.assertTrue(torch.equal(out[0], ref[0]))
                self.assertTrue(torch.equal(out[1], ref[1]))
                for name, value in ref[2].items():
                    self.assertTrue(torch.equal(out[2][name], value), name)

    def test_only_h_is_saved_among_the_wide_activations(self):
        # Independent of the implementation: count saved [.., d_ff] tensors.
        x = torch.randn(2, 3, 8)
        reference, fused = mlp_pair()
        prologue = ReLU2MLP(tiny_config(mlp_backend="fused_prologue"))
        prologue.load_state_dict(reference.state_dict())
        for autocast in (False, True):
            with self.subTest(autocast=autocast):

                def wide(module, autocast=autocast):
                    shapes = saved_tensor_shapes(module, x, autocast)
                    # Activations only: 6 tokens x d_ff (not the [8, 16] fc2 weight).
                    return [s for s in shapes if s[-1] == 16 and math.prod(s) == 96]

                self.assertGreaterEqual(len(wide(fused)), 2)  # h and a
                self.assertEqual(wide(prologue), [(6, 16)])  # h only

    def test_whole_model_eager_and_compiled_bit_identical(self):
        for compile_backend in (None, "aot_eager"):
            with self.subTest(compile_backend=compile_backend):
                reference = WiringTests.whole_model_loss_and_grads(
                    self, "reference", compile_backend
                )
                loss, grads = WiringTests.whole_model_loss_and_grads(
                    self, "fused_prologue", compile_backend
                )
                self.assertTrue(torch.equal(loss, reference[0]))
                for name, value in reference[1].items():
                    self.assertTrue(torch.equal(grads[name], value), name)

    def test_config_accepts_the_new_backend(self):
        tiny_config(mlp_backend="fused_prologue").validate()
        with self.assertRaises(ValueError):
            tiny_config(mlp_backend="prologue").validate()


class WiringTests(unittest.TestCase):
    def test_fused_mlp_is_bit_identical_to_relu2mlp_fp32_and_bf16(self):
        torch.manual_seed(2)
        x = torch.randn(2, 3, 8)
        grad = torch.randn(2, 3, 8)
        for autocast in (False, True):
            with self.subTest(autocast=autocast):
                reference, fused = mlp_pair()
                ref = forward_backward(reference, x, grad, autocast)
                out = forward_backward(fused, x, grad, autocast)
                self.assertTrue(torch.equal(out[0], ref[0]))
                self.assertTrue(torch.equal(out[1], ref[1]))
                for name, value in ref[2].items():
                    self.assertTrue(torch.equal(out[2][name], value), name)
                    self.assertEqual(out[2][name].dtype, torch.float32)

    def test_the_function_gets_a_flattened_2d_input(self):
        # With a 3-D h, Inductor recomputed relu(h)**2 in the backward (ledger
        # row 62); the Function must see [tokens, d_ff] and return the 3-D shape.
        _, fused = mlp_pair()
        seen = []
        original = fused_mlp._ReLU2Linear.apply

        def spy(h, w2):
            seen.append(tuple(h.shape))
            return original(h, w2)

        x = torch.randn(2, 3, 8, requires_grad=True)
        with unittest.mock.patch.object(fused_mlp._ReLU2Linear, "apply", spy):
            y = fused(x)
        y.sum().backward()
        self.assertEqual(seen, [(6, 16)])
        self.assertEqual(tuple(y.shape), (2, 3, 8))
        self.assertEqual(tuple(x.grad.shape), (2, 3, 8))

    def test_no_grad_uses_the_reference_ops(self):
        reference, fused = mlp_pair()
        x = torch.randn(2, 3, 8)
        with torch.no_grad():
            self.assertTrue(torch.equal(fused(x), reference(x)))

    def whole_model_loss_and_grads(self, backend, compile_backend=None):
        torch.manual_seed(3)
        model = MiniPLE(tiny_config(mlp_backend=backend))
        with torch.no_grad():
            for block in model.blocks:
                block.mlp.fc2.weight.normal_(0.0, 0.2)
                block.attn.out_proj.weight.normal_(0.0, 0.2)
        forward = model
        if compile_backend is not None:
            torch._dynamo.reset()
            forward = torch.compile(model, backend=compile_backend, dynamic=False)
        generator = torch.Generator().manual_seed(4)
        x = torch.randint(0, 32, (2, 8), generator=generator)
        y = torch.randint(0, 32, (2, 8), generator=generator)
        with torch.autocast("cpu", dtype=torch.bfloat16):
            loss = forward(x, y)
        loss.backward()
        grads = {n: p.grad.clone() for n, p in model.named_parameters()}
        torch._dynamo.reset()
        return loss.detach(), grads

    def test_whole_model_eager_and_compiled_bit_identical(self):
        # Each mode against the reference in the same mode: aot_eager's
        # decompositions alone may change the last bits of either model.
        for compile_backend in (None, "aot_eager"):
            with self.subTest(compile_backend=compile_backend):
                reference = self.whole_model_loss_and_grads(
                    "reference", compile_backend
                )
                loss, grads = self.whole_model_loss_and_grads("fused", compile_backend)
                self.assertTrue(torch.equal(loss, reference[0]))
                for name, value in reference[1].items():
                    self.assertTrue(torch.equal(grads[name], value), name)

    def test_config_validation_and_old_checkpoints(self):
        with self.assertRaises(ValueError):
            tiny_config(mlp_backend="cuda").validate()
        config = asdict(tiny_config())
        del config["mlp_backend"]
        self.assertEqual(MiniPLEConfig.from_checkpoint(config).mlp_backend, "reference")
        reference = MiniPLE(tiny_config())
        fused = MiniPLE(tiny_config(mlp_backend="fused"))
        self.assertEqual(set(reference.state_dict()), set(fused.state_dict()))


INTERPRETER_SCRIPT = textwrap.dedent(
    """
    import json, sys, torch
    sys.path.insert(0, sys.argv[1])
    import fused_mlp

    torch.manual_seed(0)
    m, k, n = 37, 29, 45  # not multiples of the blocks: exercises the masks
    dy = torch.randn(m, k).half()
    w2 = (torch.randn(k, n) / 4).half()
    h = torch.randn(m, n).half()
    h[0, :5] = torch.tensor([0.0, -0.0, float("nan"), -2.0, 1.0]).half()
    out = torch.empty(m, n, dtype=torch.half)
    fused_mlp.launch_relu2_grad_mm(
        dy, w2, h, out, kernel=fused_mlp._relu2_grad_mm_kernel,
        BLOCK_M=16, BLOCK_N=16, BLOCK_K=16, GROUP_M=2,
    )
    # Two-step reference rounding: da rounded to FP16, then one rounding of da*2h.
    da = (dy.double() @ w2.double()).half().double()
    hd = h.double()
    expected = torch.where(hd <= 0, torch.zeros_like(da), da * 2 * hd).half()
    finite = torch.isfinite(expected)
    diff = (out.double() - expected.double()).abs()[finite]
    ulp = expected.double().abs()[finite].clamp_min(2**-14) * 2**-10
    print(json.dumps({
        "max_ulps": float((diff / ulp).max()),
        "zeros_ok": bool((out[0, :2] == 0).all() and not torch.signbit(out[0, :2]).any()
                         and out[0, 3] == 0 and not torch.signbit(out[0, 3])),
        "nan_kept": bool(torch.isnan(out[0, 2])),
        "same_masked_entries": bool(torch.equal(out == 0, expected == 0)),
    }))
    """
)


WGRAD_INTERPRETER_SCRIPT = textwrap.dedent(
    """
    import json, sys, torch
    sys.path.insert(0, sys.argv[1])
    import fused_mlp

    torch.manual_seed(0)
    k, m, n = 70, 37, 45  # tokens, d_model, d_ff: odd sizes exercise the masks
    dy = (torch.randn(k, m) / 4).half()
    h = torch.randn(k, n).half()
    out = torch.empty(m, n, dtype=torch.half)
    fused_mlp.launch_relu2_wgrad_mm(
        dy, h, out, kernel=fused_mlp._relu2_wgrad_mm_kernel,
        BLOCK_M=16, BLOCK_N=16, BLOCK_K=16, GROUP_M=2,
    )
    a = torch.relu(h).square()  # rounded to FP16, as the reference stores it
    expected = (dy.double().t() @ a.double()).half()
    diff = (out.double() - expected.double()).abs()
    ulp = expected.double().abs().clamp_min(2**-14) * 2**-10
    print(json.dumps({"max_ulps": float((diff / ulp).max())}))
    """
)


@unittest.skipUnless(HAS_TRITON, "Triton is not installed")
@unittest.skipIf(
    torch.cuda.is_available(),
    "CPU substitute for the CUDA kernel tests, which run instead on a GPU machine",
)
class TritonInterpreterTests(unittest.TestCase):
    def test_wgrad_kernel_prologue_masks_and_transposed_dy(self):
        env = {**os.environ, "TRITON_INTERPRET": "1"}
        result = subprocess.run(
            [sys.executable, "-c", WGRAD_INTERPRETER_SCRIPT, str(ROOT)],
            env=env,
            capture_output=True,
            text=True,
            check=False,
        )
        self.assertEqual(result.returncode, 0, result.stderr[-3000:])
        facts = json.loads(result.stdout.strip().splitlines()[-1])
        # FP32 accumulation of FP16-rounded a: at most one FP16 ulp off FP64.
        self.assertLessEqual(facts["max_ulps"], 1.0, facts)

    def test_kernel_tiling_masks_epilogue_and_rounding(self):
        env = {**os.environ, "TRITON_INTERPRET": "1"}
        result = subprocess.run(
            [sys.executable, "-c", INTERPRETER_SCRIPT, str(ROOT)],
            env=env,
            capture_output=True,
            text=True,
            check=False,
        )
        self.assertEqual(result.returncode, 0, result.stderr[-3000:])
        facts = json.loads(result.stdout.strip().splitlines()[-1])
        # The FP32 accumulator may differ from FP64 in the last bit before the
        # FP16 rounding, which moves the result by at most one FP16 ulp per step.
        self.assertLessEqual(facts["max_ulps"], 2.0, facts)
        self.assertTrue(facts["zeros_ok"], facts)
        self.assertTrue(facts["nan_kept"], facts)
        self.assertTrue(facts["same_masked_entries"], facts)


@unittest.skipUnless(CUDA_TRITON, "needs CUDA and Triton")
class CudaTests(unittest.TestCase):
    def test_kernel_error_vs_fp64_no_worse_than_reference_composition(self):
        torch.manual_seed(5)
        m, k, n = 40960, 640, 3072  # the reference shape
        dy = (torch.randn(m, k, device="cuda") / 8).bfloat16()
        w2 = (torch.randn(k, n, device="cuda") / 8).bfloat16()
        h = torch.randn(m, n, device="cuda").bfloat16()
        h[0, :3] = torch.tensor([0.0, -0.0, float("nan")], device="cuda").bfloat16()
        fused = fused_mlp.relu2_grad_mm(dy, w2, h)
        reference = fused_mlp.relu2_grad_reference(dy, w2, h)  # cuBLAS + pointwise
        exact = fp64_reference(dy, w2, h)
        finite = torch.isfinite(exact)
        fused_error = (fused.double() - exact)[finite].abs().mean()
        reference_error = (reference.double() - exact)[finite].abs().mean()
        self.assertLessEqual(fused_error, reference_error * 1.05)
        self.assertTrue(torch.equal(fused == 0, reference == 0))
        self.assertTrue(torch.isnan(fused[0, 2]).item())

    def test_compiled_backward_saves_h_and_a_without_recomputing(self):
        # Ledger row 62: with a 3-D input Inductor saved only h and rebuilt
        # relu(h)**2 in the backward. The flattened input must keep both saved
        # tensors (as the reference does) and no full-size elementwise kernel.
        sys.path.insert(0, str(ROOT / "scripts"))
        import codegen_facts
        from torch._inductor.utils import run_and_get_code

        cfg = MiniPLEConfig()
        batch, seq = 20, 2048  # the shape where suite 05 saw the recompute
        min_numel = batch * seq * cfg.d_ff
        x = torch.randn(batch, seq, cfg.d_model, device="cuda").bfloat16()
        x.requires_grad_(True)
        grad = torch.randn_like(x)
        facts = {}
        for backend in ("reference", "fused"):
            torch.manual_seed(7)
            module = ReLU2MLP(MiniPLEConfig(mlp_backend=backend)).cuda()
            torch.nn.init.normal_(module.fc2.weight, std=0.02)
            torch._dynamo.reset()
            compiled = torch.compile(module, dynamic=False)

            def run(compiled=compiled):
                with torch.autocast("cuda", dtype=torch.bfloat16):
                    y = compiled(x)
                y.backward(grad)

            _, codes = run_and_get_code(run)
            backward = [c for c in codes if codegen_facts.is_backward(c)]
            self.assertEqual(len(backward), 1, backend)
            facts[backend] = codegen_facts.facts(backward[0], min_numel)
        torch._dynamo.reset()
        fused, reference = facts["fused"], facts["reference"]
        self.assertEqual(len(fused["large_inputs"]), 2, fused["large_inputs"])
        self.assertEqual(len(fused["large_inputs"]), len(reference["large_inputs"]))
        self.assertEqual(fused["large_elementwise"], [])

    def test_wgrad_kernel_error_vs_fp64_no_worse_than_reference(self):
        torch.manual_seed(8)
        k, m, n = 40960, 640, 3072  # the reference shape of dW2
        dy = (torch.randn(k, m, device="cuda") / 64).bfloat16()
        h = torch.randn(k, n, device="cuda").bfloat16()
        a = torch.relu(h).square()
        exact = dy.double().t() @ a.double()
        fused = fused_mlp.relu2_wgrad_mm(dy, h)
        reference = dy.t() @ a  # cuBLAS on the stored a
        fused_error = (fused.double() - exact).abs().mean()
        reference_error = (reference.double() - exact).abs().mean()
        self.assertLessEqual(fused_error, reference_error * 1.05)

    def test_compiled_prologue_backend_saves_only_h_and_no_recompute(self):
        sys.path.insert(0, str(ROOT / "scripts"))
        import codegen_facts
        from torch._inductor.utils import run_and_get_code

        cfg = MiniPLEConfig()
        batch, seq = 20, 2048
        x = torch.randn(batch, seq, cfg.d_model, device="cuda").bfloat16()
        x.requires_grad_(True)
        grad = torch.randn_like(x)
        torch.manual_seed(7)
        module = ReLU2MLP(MiniPLEConfig(mlp_backend="fused_prologue")).cuda()
        torch.nn.init.normal_(module.fc2.weight, std=0.02)
        torch._dynamo.reset()
        compiled = torch.compile(module, dynamic=False, fullgraph=True)

        def run():
            with torch.autocast("cuda", dtype=torch.bfloat16):
                y = compiled(x)
            y.backward(grad)

        _, codes = run_and_get_code(run)
        torch._dynamo.reset()
        backward = [c for c in codes if codegen_facts.is_backward(c)]
        facts = codegen_facts.facts(backward[0], batch * seq * cfg.d_ff)
        self.assertEqual(len(facts["large_inputs"]), 1, facts["large_inputs"])
        self.assertEqual(facts["large_elementwise"], [])

    def test_compiled_fused_mlp_has_no_graph_break_and_matches_reference(self):
        torch.manual_seed(6)
        cfg = MiniPLEConfig()
        reference = ReLU2MLP(cfg).cuda()
        fused = ReLU2MLP(MiniPLEConfig(mlp_backend="fused")).cuda()
        torch.nn.init.normal_(reference.fc2.weight, std=0.02)
        fused.load_state_dict(reference.state_dict())
        x = torch.randn(2, 2048, cfg.d_model, device="cuda").bfloat16()
        grad = torch.randn_like(x)

        def run(module, compiled):
            torch._dynamo.reset()
            module.zero_grad(set_to_none=True)
            fn = torch.compile(module, fullgraph=True) if compiled else module
            inp = x.clone().requires_grad_(True)
            with torch.autocast("cuda", dtype=torch.bfloat16):
                y = fn(inp)
            y.backward(grad)
            return [y.float(), inp.grad.float()] + [
                p.grad.float() for p in module.parameters()
            ]

        eager_ref = run(reference, False)
        compiled_ref = run(reference, True)
        prologue = ReLU2MLP(MiniPLEConfig(mlp_backend="fused_prologue")).cuda()
        prologue.load_state_dict(reference.state_dict())
        for module in (fused, prologue):  # fullgraph=True: fails on a graph break
            compiled_fused = run(module, True)
            for ref_eager, ref_comp, fus in zip(
                eager_ref, compiled_ref, compiled_fused
            ):
                # Tolerance from compiled-vs-eager diff, floored at 2 BF16 ULPs so an
                # exact cuBLAS match between eager and compiled does not collapse to 1e-6.
                scale = ref_comp.abs().max().clamp_min(1.0)
                allowed = (
                    torch.maximum((ref_comp - ref_eager).abs().max() * 2, scale * 2**-6)
                    + 1e-6
                )
                self.assertLessEqual((fus - ref_comp).abs().max(), allowed)


if __name__ == "__main__":
    unittest.main()
