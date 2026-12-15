"""Checks for N1 (fused_norm.py): residual add + RMSNorm with a one-pass backward."""

import importlib.util
import json
import os
import subprocess
import sys
import textwrap
import unittest
from dataclasses import asdict
from pathlib import Path

import torch
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import fused_norm
from model import MiniPLE, MiniPLEConfig

HAS_TRITON = importlib.util.find_spec("triton") is not None
CUDA_TRITON = torch.cuda.is_available() and HAS_TRITON
EPS = 1e-6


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


def reference_add_norm(x, delta, w):
    s = x + delta
    return s, F.rms_norm(s, (s.shape[-1],), w, EPS)


def fused_add_norm(x, delta, w):
    return fused_norm.add_rms_norm(x, delta, w, EPS)


def run(function, x, delta, w, ds_up, dy_up, dtype=torch.float32):
    x = x.detach().to(dtype).clone().requires_grad_(True)
    delta = delta.detach().to(dtype).clone().requires_grad_(True)
    w = w.clone().requires_grad_(True)
    s, y = function(x, delta, w)
    torch.autograd.backward((s, y), (ds_up.to(s.dtype), dy_up.to(y.dtype)))
    return s.detach(), y.detach(), x.grad, delta.grad, w.grad


class OpTests(unittest.TestCase):
    def inputs(self, rows=6, cols=10):
        g = torch.Generator().manual_seed(0)
        x = torch.randn(2, rows // 2, cols, generator=g)
        delta = torch.randn(2, rows // 2, cols, generator=g)
        w = 1 + 0.1 * torch.randn(cols, generator=g)
        return x, delta, w, torch.randn_like(x), torch.randn_like(x)

    def test_forward_is_the_reference_ops(self):
        x, delta, w, ds, dy = self.inputs()
        out = run(fused_add_norm, x, delta, w, ds, dy)
        ref = run(reference_add_norm, x, delta, w, ds, dy)
        self.assertTrue(torch.equal(out[0], ref[0]))
        self.assertTrue(torch.equal(out[1], ref[1]))

    def test_backward_matches_fp64_autograd(self):
        # Independent reference: autograd of the plain ops in FP64.
        x, delta, w, ds, dy = self.inputs()
        exact = run(reference_add_norm, x, delta, w.double(), ds, dy, torch.float64)
        out = run(fused_add_norm, x, delta, w, ds, dy)
        for got, want in zip(out[2:], exact[2:]):
            torch.testing.assert_close(got.double(), want, rtol=1e-5, atol=1e-6)

    def test_bf16_backward_within_bf16_rounding_of_fp64(self):
        x, delta, w, ds, dy = self.inputs(rows=64, cols=40)
        xb, db = x.bfloat16(), delta.bfloat16()
        out = run(fused_add_norm, xb, db, w, ds, dy, torch.bfloat16)
        # Independent reference: FP64 autograd of rms_norm on the same BF16-rounded
        # sum the forward produces (the forward is the reference's own ops).
        s64 = (xb.detach() + db.detach()).double().requires_grad_(True)
        w64 = w.double().requires_grad_(True)
        y64 = F.rms_norm(s64, (s64.shape[-1],), w64, EPS)
        # The same incoming gradient: run() rounds dy to y's dtype (BF16 on CPU).
        y_dtype = F.rms_norm(xb + db, (xb.shape[-1],), w, EPS).dtype
        y64.backward(dy.to(y_dtype).double())
        exact_ds = s64.grad + ds.bfloat16().double()
        scale = exact_ds.abs().max()
        # ds is stored in BF16 (8 mantissa bits); dw stays FP32.
        self.assertLess((out[2].double() - exact_ds).abs().max(), scale * 2**-7)
        self.assertTrue(torch.equal(out[2], out[3]))  # x and delta share ds
        torch.testing.assert_close(out[4].double(), w64.grad, rtol=1e-4, atol=1e-5)


class WiringTests(unittest.TestCase):
    def model_loss_and_grads(self, backend, compile_backend=None):
        torch.manual_seed(3)
        model = MiniPLE(tiny_config(norm_backend=backend))
        with torch.no_grad():
            for block in model.blocks:
                block.mlp.fc2.weight.normal_(0.0, 0.2)
                block.attn.out_proj.weight.normal_(0.0, 0.2)
                block.mlp.norm.weight.normal_(1.0, 0.1)
        forward = model
        if compile_backend is not None:
            torch._dynamo.reset()
            forward = torch.compile(
                model, backend=compile_backend, dynamic=False, fullgraph=True
            )
        generator = torch.Generator().manual_seed(4)
        x = torch.randint(0, 32, (2, 8), generator=generator)
        y = torch.randint(0, 32, (2, 8), generator=generator)
        loss = forward(x, y)  # FP32: the comparison isolates the backward formula
        loss.backward()
        grads = {n: p.grad.clone() for n, p in model.named_parameters()}
        torch._dynamo.reset()
        return loss.detach(), grads

    def test_whole_model_same_loss_and_close_gradients(self):
        for compile_backend in (None, "aot_eager"):
            with self.subTest(compile_backend=compile_backend):
                ref_loss, ref_grads = self.model_loss_and_grads(
                    "reference", compile_backend
                )
                loss, grads = self.model_loss_and_grads("fused", compile_backend)
                self.assertTrue(torch.equal(loss, ref_loss))  # forward unchanged
                for name, value in ref_grads.items():
                    torch.testing.assert_close(
                        grads[name], value, rtol=1e-4, atol=1e-6, msg=name
                    )

    def test_config_validation_and_old_checkpoints(self):
        with self.assertRaises(ValueError):
            tiny_config(norm_backend="liger").validate()
        config = asdict(tiny_config())
        del config["norm_backend"]
        cfg = MiniPLEConfig.from_checkpoint(config)
        self.assertEqual(cfg.norm_backend, "reference")
        reference = MiniPLE(tiny_config())
        fused = MiniPLE(tiny_config(norm_backend="fused"))
        self.assertEqual(set(reference.state_dict()), set(fused.state_dict()))


INTERPRETER_SCRIPT = textwrap.dedent(
    """
    import json, sys, torch
    sys.path.insert(0, sys.argv[1])
    import fused_norm

    torch.manual_seed(0)
    m, n = 37, 45  # odd sizes: masks and an uneven split of rows over programs
    s = torch.randn(m, n).half()
    dy = torch.randn(m, n).float()
    dres = torch.randn(m, n).half()
    w = 1 + 0.1 * torch.randn(n)
    ds, dw = fused_norm.launch_add_rms_norm_backward(dy, dres, s, w, 1e-6, programs=5)
    ref_ds, ref_dw = fused_norm.add_rms_norm_backward_reference(dy, dres, s, w, 1e-6)
    print(json.dumps({
        "ds_max": float((ds.float() - ref_ds.float()).abs().max()),
        "ds_scale": float(ref_ds.float().abs().max()),
        "dw_max": float((dw - ref_dw).abs().max()),
        "dw_scale": float(ref_dw.abs().max()),
    }))
    """
)


@unittest.skipUnless(HAS_TRITON, "Triton is not installed")
@unittest.skipIf(torch.cuda.is_available(), "the CUDA tests check the real kernel")
class TritonInterpreterTests(unittest.TestCase):
    def test_kernel_matches_the_torch_backward(self):
        result = subprocess.run(
            [sys.executable, "-c", INTERPRETER_SCRIPT, str(ROOT)],
            env={**os.environ, "TRITON_INTERPRET": "1"},
            capture_output=True,
            text=True,
            check=False,
        )
        self.assertEqual(result.returncode, 0, result.stderr[-3000:])
        facts = json.loads(result.stdout.strip().splitlines()[-1])
        # Same FP32 math; ds differs by at most one FP16 rounding.
        self.assertLessEqual(facts["ds_max"], facts["ds_scale"] * 2**-10, facts)
        self.assertLessEqual(facts["dw_max"], facts["dw_scale"] * 1e-5, facts)


@unittest.skipUnless(CUDA_TRITON, "needs CUDA and Triton")
class CudaTests(unittest.TestCase):
    def test_kernel_at_the_reference_shape_against_fp64(self):
        torch.manual_seed(9)
        m, n = 40960, 640
        s = torch.randn(m, n, device="cuda").bfloat16()
        dy = torch.randn(m, n, device="cuda")
        dres = torch.randn(m, n, device="cuda").bfloat16()
        w = 1 + 0.1 * torch.randn(n, device="cuda")
        ds, dw = fused_norm.add_rms_norm_backward(dy, dres, s, w, EPS)
        ref_ds, ref_dw = fused_norm.add_rms_norm_backward_reference(
            dy.double(), dres.double(), s.double(), w.double(), EPS
        )
        self.assertLess((ds.double() - ref_ds).abs().max(), ref_ds.abs().max() * 2**-7)
        torch.testing.assert_close(dw.double(), ref_dw, rtol=1e-4, atol=1e-3)

    def test_compiled_block_matches_reference_without_graph_break(self):
        torch.manual_seed(6)
        base_cfg = MiniPLEConfig(n_layers=2, attention_pattern="GL")
        ids = torch.randint(0, base_cfg.vocab_size, (2, 2048), device="cuda")
        probe = torch.randn(2, 2048, base_cfg.d_model, device="cuda")
        results = {}
        for backend in ("reference", "fused"):
            cfg = MiniPLEConfig(
                n_layers=2, attention_pattern="GL", norm_backend=backend
            )
            torch.manual_seed(7)
            model = MiniPLE(cfg).cuda().train()
            for block in model.blocks:
                torch.nn.init.normal_(block.mlp.fc2.weight, std=0.02)
                torch.nn.init.normal_(block.attn.out_proj.weight, std=0.02)
            torch._dynamo.reset()
            compiled = torch.compile(model._decoder, dynamic=False, fullgraph=True)
            with torch.autocast("cuda", dtype=torch.bfloat16):
                hidden = compiled(ids)
            (hidden.float() * probe).mean().backward()
            results[backend] = {n: p.grad.float() for n, p in model.named_parameters()}
        torch._dynamo.reset()
        for name, ref in results["reference"].items():
            got = results["fused"][name]
            scale = ref.abs().max().clamp_min(1e-12)
            self.assertLess((got - ref).abs().max() / scale, 2**-5, name)


if __name__ == "__main__":
    unittest.main()
