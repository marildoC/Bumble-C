"""Checks for M1 (fp16_mlp.py): ReLU² in FP16-accumulating GEMM epilogues.

CPU tests compare the backend with the reference ReLU2MLP (the CPU fallback runs
the reference composition) and with an independent FP64 autograd. The Triton
kernels run on CPU in the Triton interpreter (FP16), against FP64 with the
standard error bound of a K-term sum; the interpreter does not reproduce the
FP16 accumulator, so the CUDA tests check the real accumulation error against
cuBLAS's FP16-accumulating GEMMs at the reference shape.
"""

import importlib.util
import json
import os
import subprocess
import sys
import textwrap
import unittest
import unittest.mock
from dataclasses import asdict
from pathlib import Path

import torch
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import fp16_mlp
from model import MiniPLE, MiniPLEConfig, ReLU2MLP
from train import parse_args

HAS_TRITON = importlib.util.find_spec("triton") is not None
CUDA_TRITON = torch.cuda.is_available() and HAS_TRITON
HAS_FP16_ACC = hasattr(torch.backends.cuda.matmul, "allow_fp16_accumulation")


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
    candidate = ReLU2MLP(tiny_config(mlp_backend="fused_fp16acc"))
    candidate.load_state_dict(reference.state_dict())
    return reference, candidate


def forward_backward(module, x, grad, autocast):
    module.zero_grad(set_to_none=True)
    x = x.clone().requires_grad_(True)
    with torch.autocast("cpu", dtype=torch.bfloat16, enabled=autocast):
        y = module(x)
    y.backward(grad.to(y.dtype))
    grads = {name: p.grad.clone() for name, p in module.named_parameters()}
    return y.detach(), x.grad.clone(), grads


def fp64_mlp_grads(x, w1, w2, grad):
    """Independent FP64 autograd of fc2(relu(fc1(x))**2) on the same inputs."""
    x, w1, w2 = (t.detach().double().requires_grad_(True) for t in (x, w1, w2))
    y = F.relu(x @ w1.t()).square() @ w2.t()
    y.backward(grad.double())
    return y.detach(), x.grad, w1.grad, w2.grad


class FallbackOpTests(unittest.TestCase):
    def test_fc1_relu2_matches_fp64(self):
        torch.manual_seed(0)
        x, w1 = torch.randn(7, 5), torch.randn(11, 5)
        h, a = fp16_mlp.fc1_relu2(x, w1)
        exact = x.double() @ w1.double().t()
        torch.testing.assert_close(h, exact.float())
        torch.testing.assert_close(a, exact.clamp_min(0).square().float())

    def test_relu2_grad_boundary_values(self):
        dy = torch.ones(1, 1)
        w2 = torch.ones(1, 6)
        h = torch.tensor([[2.0, 0.0, -0.0, -1.0, float("nan"), 0.5]])
        result = fp16_mlp.relu2_grad(dy, w2, h)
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
        y = fp16_mlp.relu2_mlp(*leaves)
        y.backward(grad)
        exact = fp64_mlp_grads(x, w1, w2, grad)
        torch.testing.assert_close(y.double(), exact[0], rtol=1e-5, atol=1e-5)
        for got, want in zip(leaves, exact[1:]):
            torch.testing.assert_close(got.grad.double(), want, rtol=1e-5, atol=1e-5)


class WiringTests(unittest.TestCase):
    def test_matches_relu2mlp_fp32_and_bf16_autocast(self):
        reference, candidate = mlp_pair()
        x = torch.randn(2, 3, 8)
        grad = torch.randn(2, 3, 8)
        for autocast in (False, True):
            with self.subTest(autocast=autocast):
                ref = forward_backward(reference, x, grad, autocast)
                out = forward_backward(candidate, x, grad, autocast)
                tol = {} if not autocast else {"rtol": 2e-2, "atol": 2e-2}
                torch.testing.assert_close(out[0], ref[0], **tol)
                torch.testing.assert_close(out[1], ref[1], **tol)
                for name, value in ref[2].items():
                    torch.testing.assert_close(out[2][name], value, **tol, msg=name)

    def test_saves_the_same_wide_activations_as_the_reference(self):
        reference, candidate = mlp_pair()
        x = torch.randn(2, 3, 8)
        counts = {}
        for name, module in (("reference", reference), ("candidate", candidate)):
            shapes = []

            def pack(tensor, shapes=shapes):
                shapes.append(tuple(tensor.shape))
                return tensor

            inp = x.clone().requires_grad_(True)
            with torch.autograd.graph.saved_tensors_hooks(pack, lambda t: t):
                module(inp)
            # Activations of [tokens, d_ff] = 6 x 16 elements: h and relu(h)**2.
            counts[name] = sum(1 for s in shapes if torch.Size(s).numel() == 6 * 16)
        self.assertEqual(counts["candidate"], 2)
        self.assertLessEqual(counts["candidate"], counts["reference"])

    def test_no_grad_uses_the_reference_ops(self):
        reference, candidate = mlp_pair()
        x = torch.randn(2, 3, 8)
        patch = unittest.mock.patch.object(
            fp16_mlp._ReLU2MLP, "apply", side_effect=AssertionError("called")
        )
        with patch, torch.no_grad():
            self.assertTrue(torch.equal(candidate(x), reference(x)))

    def test_whole_model_eager_and_compiled(self):
        results = {}
        for backend in ("reference", "fused_fp16acc"):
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

    def test_config_validation_and_old_checkpoints(self):
        tiny_config(mlp_backend="fused_fp16acc").validate()
        config = asdict(tiny_config())
        del config["mlp_backend"]
        self.assertEqual(MiniPLEConfig.from_checkpoint(config).mlp_backend, "reference")
        reference = MiniPLE(tiny_config())
        candidate = MiniPLE(tiny_config(mlp_backend="fused_fp16acc"))
        self.assertEqual(set(reference.state_dict()), set(candidate.state_dict()))

    def test_backend_requires_a11(self):
        fp16_mlp.validate_mlp_backend("reference", torch.bfloat16, False, "all")
        fp16_mlp.validate_mlp_backend("fused_fp16acc", torch.float16, True, "all")
        for dtype, accum, mode in (
            (torch.bfloat16, True, "all"),
            (torch.float16, False, "all"),
            (torch.float16, True, "forward"),
        ):
            with self.assertRaises(ValueError):
                fp16_mlp.validate_mlp_backend("fused_fp16acc", dtype, accum, mode)

    def test_train_cli_choice(self):
        argv = ["train.py", "--data-dir", "unused", "--mlp-backend", "fused_fp16acc"]
        with unittest.mock.patch.object(sys, "argv", argv):
            self.assertEqual(parse_args().mlp_backend, "fused_fp16acc")


INTERPRETER_SCRIPT = textwrap.dedent(
    """
    import json, sys, torch
    sys.path.insert(0, sys.argv[1])
    import fp16_mlp

    U = 2.0**-11  # FP16 unit roundoff

    def gamma(k):
        return k * U / (1 - k * U)

    torch.manual_seed(0)
    m, k, n = 37, 29, 45  # not multiples of the blocks: exercises wrap and masks
    meta = dict(BLOCK_M=16, BLOCK_N=16, BLOCK_K=16, GROUP_M=2)
    x = torch.randn(m, k).half()
    w1 = (torch.randn(n, k) / 4).half()
    x[0, 0] = float("nan")
    h = torch.empty(m, n, dtype=torch.half)
    a = torch.empty(m, n, dtype=torch.half)
    fp16_mlp.launch_fc1_relu2(x, w1, h, a, kernel=fp16_mlp._relu2_gemm_kernel, **meta)
    exact = x.double() @ w1.double().t()
    bound = gamma(k) * (x.double().abs() @ w1.double().abs().t())
    bound += exact.abs() * U + 2.0**-24
    finite = torch.isfinite(exact)
    h_ok = bool(((h.double() - exact).abs()[finite] <= bound[finite]).all())
    a_from_h = torch.relu(h.float()).square().half()  # relu(h)**2 of the kernel's h
    a_ok = bool(torch.equal(a[finite], a_from_h[finite]))
    nan_row = bool(torch.isnan(h[0]).all() and torch.isnan(a[0]).all())

    dy = torch.randn(m, k).half()
    w2 = (torch.randn(k, n) / 4).half()
    hh = torch.randn(m, n).half()
    hh[1, :4] = torch.tensor([0.0, -0.0, -1.0, float("nan")]).half()
    out = torch.empty(m, n, dtype=torch.half)
    fp16_mlp.launch_relu2_grad(dy, w2, hh, out, kernel=fp16_mlp._relu2_gemm_kernel, **meta)
    hd = hh.double()
    da = dy.double() @ w2.double()
    exact_dh = torch.where(hd <= 0, torch.zeros_like(da), da * 2 * hd)
    da_bound = gamma(k) * (dy.double().abs() @ w2.double().abs()) + da.abs() * U
    dh_bound = 2 * hd.abs() * da_bound + exact_dh.abs() * U + 2.0**-24
    keep = torch.isfinite(exact_dh)
    dh_ok = bool(((out.double() - exact_dh).abs()[keep] <= dh_bound[keep]).all())
    masked = out[1, :3]
    print(json.dumps({
        "h_within_bound": h_ok,
        "a_is_relu2_of_h": a_ok,
        "nan_propagates": nan_row,
        "dh_within_bound": dh_ok,
        "masked_positive_zero": bool((masked == 0).all() and not torch.signbit(masked).any()),
        "nan_h_kept": bool(torch.isnan(out[1, 3])),
        "zero_where_h_le_0": bool((out[hh <= 0] == 0).all()),
    }))
    """
)


@unittest.skipUnless(HAS_TRITON, "Triton is not installed")
@unittest.skipIf(
    torch.cuda.is_available(),
    "CPU substitute for the CUDA kernel tests, which run instead on a GPU machine",
)
class TritonInterpreterTests(unittest.TestCase):
    def test_kernels_tiling_masks_epilogues(self):
        result = subprocess.run(
            [sys.executable, "-c", INTERPRETER_SCRIPT, str(ROOT)],
            env={**os.environ, "TRITON_INTERPRET": "1"},
            capture_output=True,
            text=True,
            check=False,
        )
        self.assertEqual(result.returncode, 0, result.stderr[-3000:])
        facts = json.loads(result.stdout.strip().splitlines()[-1])
        for key, value in facts.items():
            self.assertTrue(value, (key, facts))


def cublas_fp16_acc(fn):
    """Run ``fn`` with cuBLAS FP16 accumulation (the A11 reference GEMMs)."""
    matmul = torch.backends.cuda.matmul
    previous = matmul.allow_fp16_accumulation
    matmul.allow_fp16_accumulation = True
    try:
        return fn()
    finally:
        matmul.allow_fp16_accumulation = previous


def mean_abs_error(got, exact, keep):
    return (got.double() - exact)[keep].abs().mean().item()


@unittest.skipUnless(CUDA_TRITON and HAS_FP16_ACC, "needs CUDA, Triton, FP16 acc")
class CudaTests(unittest.TestCase):
    """At the reference shape: 40,960 rows, d_model 640, d_ff 3,072."""

    def test_fc1_kernel_error_no_worse_than_cublas_fp16_accumulation(self):
        torch.manual_seed(5)
        x = torch.randn(40960, 640, device="cuda").half()
        w1 = (torch.randn(3072, 640, device="cuda") / 640**0.5).half()
        h, a = fp16_mlp.fc1_relu2(x, w1)
        reference = cublas_fp16_acc(lambda: x @ w1.t())
        exact = x.double() @ w1.double().t()
        keep = torch.isfinite(exact)
        # Both accumulate 640 terms in FP16; allow 2x cuBLAS's mean error.
        self.assertLessEqual(
            mean_abs_error(h, exact, keep), 2 * mean_abs_error(reference, exact, keep)
        )
        self.assertTrue(torch.equal(a, torch.relu(h.float()).square().half()))

    def test_relu2_grad_kernel_error_no_worse_than_cublas_composition(self):
        torch.manual_seed(6)
        dy = (torch.randn(40960, 640, device="cuda") / 8).half()
        w2 = (torch.randn(640, 3072, device="cuda") / 8).half()
        h = torch.randn(40960, 3072, device="cuda").half()
        h[0, :3] = torch.tensor([0.0, -0.0, float("nan")], device="cuda").half()
        fused = fp16_mlp.relu2_grad(dy, w2, h)
        reference = cublas_fp16_acc(lambda: fp16_mlp.relu2_grad_reference(dy, w2, h))
        hd = h.double()
        exact = torch.where(hd <= 0, 0.0, (dy.double() @ w2.double()) * 2 * hd)
        keep = torch.isfinite(exact)
        self.assertLessEqual(
            mean_abs_error(fused, exact, keep),
            2 * mean_abs_error(reference, exact, keep),
        )
        # The two FP16 summation orders may each cancel a different near-zero
        # da to 0, so only the masked entries are compared: h <= 0 gives +0.0.
        self.assertTrue((fused[h <= 0] == 0).all().item())
        self.assertFalse(torch.signbit(fused[0, :2]).any().item())
        self.assertTrue(torch.isnan(fused[0, 2]).item())

    def test_bf16_inputs_use_an_fp32_accumulator(self):
        torch.manual_seed(7)
        x = torch.randn(4096, 640, device="cuda").bfloat16()
        w1 = (torch.randn(3072, 640, device="cuda") / 640**0.5).bfloat16()
        h, _ = fp16_mlp.fc1_relu2(x, w1)
        exact = x.double() @ w1.double().t()
        keep = torch.isfinite(exact)
        reference = x @ w1.t()  # cuBLAS BF16, FP32 accumulation
        self.assertLessEqual(
            mean_abs_error(h, exact, keep),
            1.25 * mean_abs_error(reference, exact, keep),
        )

    def test_compiled_mlp_no_graph_break_no_elementwise_pass(self):
        sys.path.insert(0, str(ROOT / "scripts"))
        import codegen_facts
        from torch._inductor.utils import run_and_get_code

        from fp16_accum import fp16_accumulation_context

        cfg = MiniPLEConfig()
        batch, seq = 20, 2048
        x = torch.randn(batch, seq, cfg.d_model, device="cuda").half()
        grad = torch.randn_like(x)
        results, facts = {}, {}
        for backend in ("reference", "fused_fp16acc"):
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
        torch._dynamo.reset()
        for graph in facts["fused_fp16acc"]:
            self.assertEqual(graph["large_elementwise"], [], graph)
        backward = [g for g in facts["fused_fp16acc"] if g["kind"] == "backward"]
        self.assertEqual(len(backward[0]["large_inputs"]), 2, backward[0])
        for ref, got in zip(results["reference"], results["fused_fp16acc"]):
            scale = ref.abs().max().clamp_min(1e-6)
            self.assertLess(((got - ref).abs().max() / scale).item(), 2**-4)


if __name__ == "__main__":
    unittest.main()
