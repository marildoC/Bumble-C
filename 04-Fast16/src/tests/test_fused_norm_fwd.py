"""Checks for N2a (fused_norm_fwd.py): one-pass forward for N1's add + RMSNorm."""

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

import fused_norm
import fused_norm_fwd
from model import MiniPLE, MiniPLEConfig
from train import parse_args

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


def run(function, x, delta, w, ds_up, dy_up, dtype=torch.float32):
    x = x.detach().to(dtype).clone().requires_grad_(True)
    delta = delta.detach().to(dtype).clone().requires_grad_(True)
    w = w.clone().requires_grad_(True)
    s, y = function(x, delta, w, EPS)
    torch.autograd.backward((s, y), (ds_up.to(s.dtype), dy_up.to(y.dtype)))
    return s.detach(), y.detach(), x.grad, delta.grad, w.grad


def inputs(rows=6, cols=10, seed=0):
    g = torch.Generator().manual_seed(seed)
    x = torch.randn(2, rows // 2, cols, generator=g)
    delta = torch.randn(2, rows // 2, cols, generator=g)
    w = 1 + 0.1 * torch.randn(cols, generator=g)
    return x, delta, w, torch.randn_like(x), torch.randn_like(x)


class OpTests(unittest.TestCase):
    def test_same_forward_and_backward_as_n1_on_cpu(self):
        for dtype in (torch.float32, torch.bfloat16):
            with self.subTest(dtype=dtype):
                args = inputs(rows=8, cols=12)
                out = run(fused_norm_fwd.add_rms_norm_one_pass, *args, dtype=dtype)
                ref = run(fused_norm.add_rms_norm, *args, dtype=dtype)
                for got, want in zip(out, ref):
                    self.assertTrue(torch.equal(got, want))

    def test_forward_matches_fp64_of_the_rounded_sum(self):
        x, delta, w, _, _ = inputs(rows=8, cols=40)
        xb, db = x.bfloat16(), delta.bfloat16()
        s, y = fused_norm_fwd.add_rms_norm_forward(xb, db, w, EPS)
        self.assertTrue(torch.equal(s, xb + db))  # one rounding of the sum
        exact = F.rms_norm(s.double(), (40,), w.double(), EPS)
        self.assertEqual(y.dtype, torch.bfloat16)
        self.assertLessEqual(
            (y.double() - exact).abs().max(), exact.abs().max() * 2**-8
        )

    def test_backward_matches_fp64_autograd(self):
        x, delta, w, ds, dy = inputs()
        out = run(fused_norm_fwd.add_rms_norm_one_pass, x, delta, w, ds, dy)
        x64, d64, w64 = (t.double().requires_grad_(True) for t in (x, delta, w))
        s64 = x64 + d64
        y64 = F.rms_norm(s64, (s64.shape[-1],), w64, EPS)
        torch.autograd.backward((s64, y64), (ds.double(), dy.double()))
        for got, want in zip(out[2:], (x64.grad, d64.grad, w64.grad)):
            torch.testing.assert_close(got.double(), want, rtol=1e-5, atol=1e-6)

    def test_dtype_mismatch_rejected(self):
        x, delta, w, _, _ = inputs()
        with self.assertRaises(ValueError):
            fused_norm_fwd.add_rms_norm_one_pass(x, delta.double(), w, EPS)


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
        ids = torch.randint(0, 32, (2, 8), generator=generator)
        targets = torch.randint(0, 32, (2, 8), generator=generator)
        loss = forward(ids, targets)
        loss.backward()
        grads = {n: p.grad.clone() for n, p in model.named_parameters()}
        torch._dynamo.reset()
        return loss.detach(), grads

    def test_whole_model_equals_n1(self):
        for compile_backend in (None, "aot_eager"):
            with self.subTest(compile_backend=compile_backend):
                n1_loss, n1_grads = self.model_loss_and_grads("fused", compile_backend)
                loss, grads = self.model_loss_and_grads("fused_fwd", compile_backend)
                self.assertTrue(torch.equal(loss, n1_loss))
                for name, value in n1_grads.items():
                    self.assertTrue(torch.equal(grads[name], value), name)

    def test_no_grad_uses_the_reference_block(self):
        model = MiniPLE(tiny_config(norm_backend="fused_fwd")).eval()
        ids = torch.randint(0, 32, (2, 8))
        patch = unittest.mock.patch.object(
            fused_norm_fwd._AddRMSNormOnePass, "apply", side_effect=AssertionError
        )
        with patch, torch.no_grad():
            model(ids, ids)

    def test_config_validation_and_cli(self):
        tiny_config(norm_backend="fused_fwd").validate()
        config = asdict(tiny_config())
        del config["norm_backend"]
        self.assertEqual(
            MiniPLEConfig.from_checkpoint(config).norm_backend, "reference"
        )
        argv = ["train.py", "--data-dir", "unused", "--norm-backend", "fused_fwd"]
        with unittest.mock.patch.object(sys, "argv", argv):
            self.assertEqual(parse_args().norm_backend, "fused_fwd")
        reference = MiniPLE(tiny_config())
        candidate = MiniPLE(tiny_config(norm_backend="fused_fwd"))
        self.assertEqual(set(reference.state_dict()), set(candidate.state_dict()))


INTERPRETER_SCRIPT = textwrap.dedent(
    """
    import json, sys, torch
    import torch.nn.functional as F
    sys.path.insert(0, sys.argv[1])
    import fused_norm_fwd

    torch.manual_seed(0)
    m, n = 37, 45  # odd sizes: row and column masks
    x = torch.randn(m, n).half()
    d = torch.randn(m, n).half()
    w = 1 + 0.1 * torch.randn(n)
    facts = {}
    for block_m in (1, 4):
        s = torch.empty_like(x)
        y = torch.empty_like(x)
        fused_norm_fwd.launch_add_rms_norm_forward(
            x, d, w, 1e-6, s, y,
            kernel=fused_norm_fwd._add_rms_norm_forward_kernel, BLOCK_M=block_m,
        )
        exact = F.rms_norm(s.double(), (n,), w.double(), 1e-6)
        ulp = exact.abs().clamp_min(2**-14) * 2**-10
        facts[f"s_exact_{block_m}"] = bool(torch.equal(s, x + d))
        facts[f"y_max_ulps_{block_m}"] = float(((y.double() - exact).abs() / ulp).max())
    print(json.dumps(facts))
    """
)


@unittest.skipUnless(HAS_TRITON, "Triton is not installed")
@unittest.skipIf(torch.cuda.is_available(), "the CUDA tests check the real kernel")
class TritonInterpreterTests(unittest.TestCase):
    def test_kernel_matches_fp64_of_the_rounded_sum(self):
        result = subprocess.run(
            [sys.executable, "-c", INTERPRETER_SCRIPT, str(ROOT)],
            env={**os.environ, "TRITON_INTERPRET": "1"},
            capture_output=True,
            text=True,
            check=False,
        )
        self.assertEqual(result.returncode, 0, result.stderr[-3000:])
        facts = json.loads(result.stdout.strip().splitlines()[-1])
        for block_m in (1, 4):
            self.assertTrue(facts[f"s_exact_{block_m}"], facts)
            # FP32 math, one FP16 rounding: at most one ulp from FP64.
            self.assertLessEqual(facts[f"y_max_ulps_{block_m}"], 1.0, facts)


@unittest.skipUnless(CUDA_TRITON, "needs CUDA and Triton")
class CudaTests(unittest.TestCase):
    def test_kernel_at_the_reference_shape_against_fp64(self):
        torch.manual_seed(9)
        x = torch.randn(20, 2048, 640, device="cuda").half()
        d = torch.randn(20, 2048, 640, device="cuda").half()
        w = 1 + 0.1 * torch.randn(640, device="cuda")
        s, y = fused_norm_fwd.add_rms_norm_forward(x, d, w, EPS)
        self.assertTrue(torch.equal(s, x + d))
        exact = F.rms_norm(s.double(), (640,), w.double(), EPS)
        ulp = exact.abs().clamp_min(2**-14) * 2**-10
        self.assertLessEqual(((y.double() - exact).abs() / ulp).max().item(), 1.0)

    def test_compiled_decoder_matches_n1_without_graph_break(self):
        # BF16, as N1's own test: an unscaled FP16 mean loss over 2.6M outputs
        # gives gradients near the FP16 subnormal range, where two valid
        # rounding orders differ by whole subnormal steps (suite row 82).
        torch.manual_seed(6)
        base = MiniPLEConfig(n_layers=2, attention_pattern="GL")
        ids = torch.randint(0, base.vocab_size, (2, 2048), device="cuda")
        probe = torch.randn(2, 2048, base.d_model, device="cuda")
        results = {}
        for backend in ("fused", "fused_fwd"):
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
        for name, ref in results["fused"].items():
            got = results["fused_fwd"][name]
            scale = ref.abs().max().clamp_min(1e-12)
            self.assertLess(((got - ref).abs().max() / scale).item(), 2**-5, name)


if __name__ == "__main__":
    unittest.main()
