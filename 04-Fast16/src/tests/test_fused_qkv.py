"""Checks for #4 (fused_qkv.py): the qkv projection backward without the cat."""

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

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import fused_qkv
from model import GQAAttention, MiniPLE, MiniPLEConfig

HAS_TRITON = importlib.util.find_spec("triton") is not None
CUDA_TRITON = torch.cuda.is_available() and HAS_TRITON
WIDTHS = (8, 4, 4)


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


def reference_split(h, w):
    return torch.nn.functional.linear(h, w).split(WIDTHS, dim=-1)


def fused_split(h, w):
    return fused_qkv.qkv_projection(h, w, WIDTHS)


def grads_of(split, h, w, upstream, autocast=False):
    h = h.clone().requires_grad_(True)
    w = w.clone().requires_grad_(True)
    with torch.autocast("cpu", dtype=torch.bfloat16, enabled=autocast):
        q, k, v = split(h, w)
    torch.autograd.backward((q, k, v), upstream)
    return (q.detach(), k.detach(), v.detach()), h.grad, w.grad


class OpTests(unittest.TestCase):
    def test_backward_matches_an_fp64_reference(self):
        torch.manual_seed(0)
        dq, dk, dv = torch.randn(5, 8), torch.randn(5, 4), torch.randn(5, 4)
        h, w = torch.randn(5, 6), torch.randn(16, 6)
        dh, dw = fused_qkv.qkv_proj_backward(dq, dk, dv, h, w)
        dqkv = torch.cat([dq, dk, dv], -1).double()  # independent FP64 composition
        torch.testing.assert_close(dh, (dqkv @ w.double()).float())
        torch.testing.assert_close(dw, (dqkv.t() @ h.double()).float())

    def test_projection_matches_linear_split_fp32_and_bf16(self):
        torch.manual_seed(1)
        h, w = torch.randn(2, 3, 6), torch.randn(16, 6)
        upstream = (torch.randn(2, 3, 8), torch.randn(2, 3, 4), torch.randn(2, 3, 4))
        for autocast in (False, True):
            with self.subTest(autocast=autocast):
                ref = grads_of(reference_split, h, w, upstream, autocast)
                out = grads_of(fused_split, h, w, upstream, autocast)
                for a, b in zip(out[0], ref[0]):
                    self.assertTrue(torch.equal(a, b))
                self.assertTrue(torch.equal(out[1], ref[1]))
                self.assertTrue(torch.equal(out[2], ref[2]))
                self.assertEqual(out[2].dtype, torch.float32)

    def test_outputs_are_views_of_one_projection(self):
        h, w = torch.randn(2, 3, 6), torch.randn(16, 6)
        q, k, v = fused_qkv.qkv_projection(h, w, WIDTHS)
        self.assertEqual(q.data_ptr() + 8 * q.element_size(), k.data_ptr())
        self.assertEqual(q.untyped_storage().data_ptr(), v.untyped_storage().data_ptr())


class WiringTests(unittest.TestCase):
    def model_loss_and_grads(self, backend, compile_backend=None):
        torch.manual_seed(3)
        model = MiniPLE(tiny_config(qkv_backend=backend))
        with torch.no_grad():
            for block in model.blocks:
                block.mlp.fc2.weight.normal_(0.0, 0.2)
                block.attn.out_proj.weight.normal_(0.0, 0.2)
        forward = model
        if compile_backend is not None:
            torch._dynamo.reset()
            forward = torch.compile(
                model, backend=compile_backend, dynamic=False, fullgraph=True
            )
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
        for compile_backend in (None, "aot_eager"):
            with self.subTest(compile_backend=compile_backend):
                ref_loss, ref_grads = self.model_loss_and_grads(
                    "reference", compile_backend
                )
                loss, grads = self.model_loss_and_grads("fused", compile_backend)
                self.assertTrue(torch.equal(loss, ref_loss))
                for name, value in ref_grads.items():
                    self.assertTrue(torch.equal(grads[name], value), name)

    def test_no_grad_and_cache_use_the_reference_split(self):
        attn = GQAAttention(tiny_config(qkv_backend="fused"), is_local=False)
        called = []
        original = fused_qkv._QKVProjection.apply

        def spy(*args):
            called.append(True)
            return original(*args)

        x = torch.randn(2, 8, 8)
        with unittest.mock.patch.object(fused_qkv._QKVProjection, "apply", spy):
            with torch.no_grad():
                attn(x, None)
            self.assertEqual(called, [])
            attn(x, None)
        self.assertEqual(called, [True])

    def test_config_validation_and_old_checkpoints(self):
        with self.assertRaises(ValueError):
            tiny_config(qkv_backend="cat").validate()
        config = asdict(tiny_config())
        del config["qkv_backend"]
        self.assertEqual(MiniPLEConfig.from_checkpoint(config).qkv_backend, "reference")
        reference = MiniPLE(tiny_config())
        fused = MiniPLE(tiny_config(qkv_backend="fused"))
        self.assertEqual(set(reference.state_dict()), set(fused.state_dict()))


INTERPRETER_SCRIPT = textwrap.dedent(
    """
    import json, sys, torch
    sys.path.insert(0, sys.argv[1])
    import fused_qkv

    torch.manual_seed(0)
    m, n = 37, 45  # odd sizes exercise the masks; K = 32 + 16 + 16
    dq = torch.randn(m, 32).half()
    dk = torch.randn(m, 16).half()
    dv = torch.randn(16, m).half().t()  # [m, 16], transposed strides
    w = (torch.randn(64, n) / 8).half()
    out = torch.empty(m, n, dtype=torch.half)
    fused_qkv.launch_qkv_dx(
        dq, dk, dv, w, out, kernel=fused_qkv._qkv_dx_kernel,
        BLOCK_M=16, BLOCK_N=16, BLOCK_K=16, GROUP_M=2,
    )
    expected = (torch.cat([dq, dk, dv], -1).double() @ w.double()).half()
    diff = (out.double() - expected.double()).abs()
    ulp = expected.double().abs().clamp_min(2**-14) * 2**-10
    print(json.dumps({"max_ulps": float((diff / ulp).max())}))
    """
)


@unittest.skipUnless(HAS_TRITON, "Triton is not installed")
@unittest.skipIf(torch.cuda.is_available(), "the CUDA tests check the real kernel")
class TritonInterpreterTests(unittest.TestCase):
    def test_dx_kernel_reads_three_sources_along_k(self):
        result = subprocess.run(
            [sys.executable, "-c", INTERPRETER_SCRIPT, str(ROOT)],
            env={**os.environ, "TRITON_INTERPRET": "1"},
            capture_output=True,
            text=True,
            check=False,
        )
        self.assertEqual(result.returncode, 0, result.stderr[-3000:])
        facts = json.loads(result.stdout.strip().splitlines()[-1])
        self.assertLessEqual(facts["max_ulps"], 1.0, facts)


@unittest.skipUnless(CUDA_TRITON, "needs CUDA and Triton")
class CudaTests(unittest.TestCase):
    def test_backward_error_vs_fp64_no_worse_than_the_cat_path(self):
        torch.manual_seed(5)
        m, c = 40960, 640
        dq = torch.randn(m, 512, device="cuda").bfloat16()
        dk = torch.randn(m, 128, device="cuda").bfloat16()
        dv = torch.randn(m, 128, device="cuda").bfloat16()
        h = torch.randn(m, c, device="cuda").bfloat16()
        w = (torch.randn(768, c, device="cuda") / 32).bfloat16()
        dqkv = torch.cat([dq, dk, dv], -1)
        exact_dh = dqkv.double() @ w.double()
        exact_dw = dqkv.double().t() @ h.double()
        dh, dw = fused_qkv.qkv_proj_backward(dq, dk, dv, h, w)
        ref_dh, ref_dw = dqkv @ w, dqkv.t() @ h
        for out, ref, exact in ((dh, ref_dh, exact_dh), (dw, ref_dw, exact_dw)):
            error = (out.double() - exact).abs().mean()
            ref_error = (ref.double() - exact).abs().mean()
            # Skinny split-K cuBLAS GEMMs (M=128, K=40960) can round slightly more than
            # M=768; allow up to 2x ref_error while staying well below 1 BF16 ULP.
            allowed = torch.maximum(ref_error * 2.0, exact.abs().mean() * 2**-8)
            self.assertLessEqual(error, allowed)

    def test_compiled_attention_has_no_cat_and_matches_reference(self):
        sys.path.insert(0, str(ROOT / "scripts"))
        import codegen_facts
        from torch._inductor.utils import run_and_get_code

        torch.manual_seed(6)
        x = torch.randn(2, 2048, 640, device="cuda").bfloat16()
        grad = torch.randn_like(x)
        results = {}
        for backend in ("reference", "fused"):
            cfg = MiniPLEConfig(qkv_backend=backend, attn_backend="flash")
            torch.manual_seed(7)
            attn = GQAAttention(cfg, is_local=True).cuda()
            torch.nn.init.normal_(attn.out_proj.weight, std=0.02)
            torch._dynamo.reset()
            compiled = torch.compile(attn, dynamic=False)
            inp = x.clone().requires_grad_(True)

            def run(compiled=compiled, inp=inp):
                with torch.autocast("cuda", dtype=torch.bfloat16):
                    y = compiled(inp, None)
                y.backward(grad)

            _, codes = run_and_get_code(run)
            backward = [c for c in codes if codegen_facts.is_backward(c)]
            cats = [
                k["name"]
                for code in backward
                for k in codegen_facts.kernels(code)
                if "aten.cat" in k["aten"]
            ]
            results[backend] = (cats, inp.grad.float(), attn.qkv_proj.weight.grad)
        torch._dynamo.reset()
        self.assertNotEqual(results["reference"][0], [])  # the reference has the cat
        self.assertEqual(results["fused"][0], [])
        ref_dx, ref_dw = results["reference"][1], results["reference"][2]
        dx, dw = results["fused"][1], results["fused"][2]
        # GEMM summation order only: a few BF16 ulps of the gradient scale.
        self.assertLess((dx - ref_dx).abs().max(), ref_dx.abs().max() * 2**-6)
        self.assertLess((dw - ref_dw).abs().max(), ref_dw.abs().max() * 2**-6)


if __name__ == "__main__":
    unittest.main()
