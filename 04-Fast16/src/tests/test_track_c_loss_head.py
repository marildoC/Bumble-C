"""CPU checks for the Track C A1-A3 changes (split compile, Liger chunking, FP32 rows).

The CUDA-only tests need Liger Kernel and are skipped elsewhere.
"""

import copy
import sys
import unittest
from dataclasses import asdict
from pathlib import Path
from unittest.mock import Mock, patch

import torch
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import model as model_module
from model import MiniPLE, MiniPLEConfig
from split_compile import SplitCompiledModel

VOCAB = 32
SEQ = 8
LIGER_CUDA = torch.cuda.is_available() and model_module._LIGER_AVAILABLE


def tiny_config(**overrides):
    values = {
        "vocab_size": VOCAB,
        "max_seq_len": SEQ,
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


def tiny_model(**overrides):
    torch.manual_seed(1337)
    model = MiniPLE(tiny_config(**overrides))
    # Residual projections start at zero; perturb them so every block matters.
    with torch.no_grad():
        for block in model.blocks:
            block.attn.out_proj.weight.normal_(0.0, 0.02)
            block.mlp.fc2.weight.normal_(0.0, 0.02)
    return model


def batch(seed=0):
    generator = torch.Generator().manual_seed(seed)
    x = torch.randint(0, VOCAB, (2, SEQ), generator=generator)
    y = torch.randint(0, VOCAB, (2, SEQ), generator=generator)
    return x, y


def sampled_inputs(y, width):
    """Candidates = all targets plus extra rows; targets remapped to positions."""
    extra = [t for t in range(VOCAB) if t not in set(y.flatten().tolist())]
    candidates = torch.tensor(sorted(set(y.flatten().tolist())) + extra)[:width]
    position = {int(c): i for i, c in enumerate(candidates)}
    target_pos = torch.tensor([position[int(t)] for t in y.flatten()])
    return candidates, target_pos.view_as(y)


def loss_and_grads(forward, model, x, y, **kwargs):
    model.zero_grad(set_to_none=True)
    loss = forward(x, y, **kwargs)
    loss.backward()
    grads = {n: p.grad.clone() for n, p in model.named_parameters()}
    return loss.detach(), grads


class CountingBackend:
    """Dynamo backend that counts compiled graphs and runs them unchanged."""

    def __init__(self):
        self.graphs = 0

    def __call__(self, graph_module, example_inputs):
        self.graphs += 1
        return graph_module.forward


class SplitCompileTests(unittest.TestCase):
    def setUp(self):
        torch._dynamo.reset()

    def tearDown(self):
        torch._dynamo.reset()

    def test_loss_and_gradients_are_bit_identical_to_the_reference(self):
        model = tiny_model()
        split = SplitCompiledModel(model, backend="aot_eager")
        x, y = batch()
        candidates, target_pos = sampled_inputs(y, 24)
        cases = [{}, {"sampled_candidates": candidates, "sampled_targets": target_pos}]
        for kwargs in cases:
            with self.subTest(sampled=bool(kwargs)):
                ref_loss, ref_grads = loss_and_grads(model, model, x, y, **kwargs)
                loss, grads = loss_and_grads(split, model, x, y, **kwargs)
                self.assertTrue(torch.equal(loss, ref_loss))
                for name, grad in ref_grads.items():
                    self.assertTrue(torch.equal(grads[name], grad), name)

    def test_updates_across_width_switches_are_bit_identical(self):
        reference = tiny_model()
        candidate = copy.deepcopy(reference)
        split = SplitCompiledModel(candidate, backend="aot_eager")
        runs = [(reference, reference), (candidate, split)]
        optimizers = [torch.optim.AdamW(m.parameters(), lr=1e-2) for m, _ in runs]
        for step, width in enumerate((20, 28, None)):  # P switch, then full vocab
            for (model, forward), optimizer in zip(runs, optimizers):
                for micro in range(2):
                    x, y = batch(seed=10 * step + micro)
                    kwargs = {}
                    if width is not None:
                        candidates, target_pos = sampled_inputs(y, width)
                        kwargs = {
                            "sampled_candidates": candidates,
                            "sampled_targets": target_pos,
                        }
                    (forward(x, y, **kwargs) / 2).backward()
                optimizer.step()
                optimizer.zero_grad(set_to_none=True)
        for (name, ref), (_, cand) in zip(
            reference.named_parameters(), candidate.named_parameters()
        ):
            self.assertTrue(torch.equal(cand, ref), name)

    def test_logits_match_the_reference_forward(self):
        model = tiny_model()
        split = SplitCompiledModel(model, backend="aot_eager")
        x, y = batch()
        with torch.no_grad():
            expected = model(x, y, return_logits=True)
            actual = split(x, y, return_logits=True)
        self.assertTrue(torch.equal(actual["logits"], expected["logits"]))
        self.assertTrue(torch.equal(actual["loss"], expected["loss"]))

    def test_softmax_width_change_does_not_recompile_the_decoder(self):
        x, y = batch()
        widths = (20, 28, None)  # two sampled widths, then full vocabulary

        def run(forward):
            for width in widths:
                kwargs = {}
                if width is not None:
                    candidates, target_pos = sampled_inputs(y, width)
                    kwargs = {
                        "sampled_candidates": candidates,
                        "sampled_targets": target_pos,
                    }
                forward(x, y, **kwargs).backward()

        model = tiny_model()
        split_backend = CountingBackend()
        run(SplitCompiledModel(model, backend=split_backend))
        self.assertEqual(split_backend.graphs, 1)

        # Control: compiling the whole forward recompiles on every width change.
        torch._dynamo.reset()
        whole_backend = CountingBackend()
        run(torch.compile(model, backend=whole_backend, dynamic=False))
        self.assertGreater(whole_backend.graphs, split_backend.graphs)


class ReferenceGraphStructureTests(unittest.TestCase):
    """The default (non-split) compiled path must keep the reference graphs.

    On CUDA the Liger call is excluded from Dynamo, which breaks the graph at
    ``_linear_ce``. This is mimicked on CPU, so the compiled ``forward`` holds the
    decoder *and* the candidate gather in one graph, recompiled per width, as in
    the reference source (6c423d4). A refactor that moves the graph break (as
    3b4fbb1 did) changes the compile cost of the control and fails here.
    """

    def setUp(self):
        torch._dynamo.reset()

    def tearDown(self):
        torch._dynamo.reset()

    def test_forward_graph_holds_decoder_and_gather(self):
        @torch.compiler.disable
        def fake_liger(self, weight, hidden, targets):
            logits = F.linear(hidden, weight.to(hidden.dtype)).float()
            return F.cross_entropy(logits, targets)

        def linear_ce(self, hidden, targets, weight=None):
            weight = self.token_embedding.weight if weight is None else weight
            return self._liger_linear_ce(weight, hidden, targets)

        graphs = []

        def backend(graph_module, example_inputs):
            graphs.append(graph_module.code)
            return graph_module.forward

        x, y = batch()
        with (
            patch.object(MiniPLE, "_liger_linear_ce", fake_liger),
            patch.object(MiniPLE, "_linear_ce", linear_ce),
        ):
            compiled = torch.compile(tiny_model(), backend=backend, dynamic=False)
            for width in (20, 28, None):
                kwargs = {}
                if width is not None:
                    candidates, target_pos = sampled_inputs(y, width)
                    kwargs = {
                        "sampled_candidates": candidates,
                        "sampled_targets": target_pos,
                    }
                compiled(x, y, **kwargs).backward()
        self.assertEqual(len(graphs), 3)  # one forward graph per width
        for graph in graphs[:2]:
            self.assertIn("embedding", graph)
            self.assertIn("index_select", graph)
        self.assertNotIn("index_select", graphs[2])


class LigerModuleStub(torch.nn.Module):
    """Stands in for LigerFusedLinearCrossEntropyLoss (a registered child module)."""

    def forward(self, weight, hidden, targets):
        return "module"


class LigerChunkMemConstTests(unittest.TestCase):
    def call_liger(self, chunk_mem_const, training):
        model = tiny_model(liger_chunk_mem_const=chunk_mem_const)
        # With Liger installed, _liger_ce is a child module: register one first so
        # this CPU test runs under the same nn.Module rules as on the GPU.
        model._liger_ce = torch.nn.Identity()
        model._liger_ce = LigerModuleStub()
        functional = Mock(return_value="functional")
        weight, hidden = torch.zeros(VOCAB, 8), torch.zeros(4, 8)
        targets = torch.zeros(4, dtype=torch.long)
        target = "model.liger_fused_linear_cross_entropy"
        model.train(training)
        with patch(target, functional):
            result = model._liger_linear_ce(weight, hidden, targets)
        return result, functional

    def test_default_keeps_the_reference_module(self):
        result, functional = self.call_liger(1, training=True)
        self.assertEqual(result, "module")
        functional.assert_not_called()

    def test_training_uses_the_requested_budget(self):
        result, functional = self.call_liger(4, training=True)
        self.assertEqual(result, "functional")
        self.assertEqual(functional.call_args.kwargs, {"chunk_mem_const": 4})

    def test_validation_keeps_the_default_chunking(self):
        result, functional = self.call_liger(4, training=False)
        self.assertEqual(result, "module")
        functional.assert_not_called()

    def test_config_rejects_invalid_budgets(self):
        for value in (0, -1, 2.0, True):
            with self.subTest(value=value), self.assertRaises(ValueError):
                tiny_config(liger_chunk_mem_const=value).validate()

    def test_old_checkpoint_configs_load_with_reference_defaults(self):
        config = asdict(tiny_config())
        del config["liger_chunk_mem_const"], config["sampled_fp32_weight"]
        loaded = MiniPLEConfig.from_checkpoint(config)
        self.assertEqual(loaded.liger_chunk_mem_const, 1)
        self.assertFalse(loaded.sampled_fp32_weight)


class SampledFP32GradTests(unittest.TestCase):
    def sampled_weight_dtype(self, flag):
        model = tiny_model(sampled_fp32_weight=flag)
        seen = {}

        def fake_linear_ce(hidden, targets, weight=None):
            seen["weight"] = weight.dtype
            seen["hidden"] = hidden.dtype
            return hidden.float().sum() * 0.0

        model._linear_ce = fake_linear_ce
        x, y = batch()
        candidates, target_pos = sampled_inputs(y, 24)
        with torch.autocast("cpu", dtype=torch.bfloat16):
            model(x, y, sampled_candidates=candidates, sampled_targets=target_pos)
        return seen

    def test_reference_passes_bf16_rows(self):
        seen = self.sampled_weight_dtype(False)
        self.assertEqual(seen, {"weight": torch.bfloat16, "hidden": torch.bfloat16})

    def test_flag_passes_fp32_rows_like_the_full_vocabulary_path(self):
        seen = self.sampled_weight_dtype(True)
        self.assertEqual(seen, {"weight": torch.float32, "hidden": torch.bfloat16})

    def test_config_rejects_non_boolean(self):
        with self.assertRaises(TypeError):
            tiny_config(sampled_fp32_weight=1).validate()


def head_only_row_grads(chunk_mem_const, sampled_fp32_weight, sampled):
    """Liger loss and gradient of rows that only the loss head touches (CUDA)."""
    torch.manual_seed(0)
    vocab, d_model, rows = 4096, 64, 4096
    model = MiniPLE(
        tiny_config(
            vocab_size=vocab,
            d_model=d_model,
            n_heads=2,
            head_dim=16,
            loss_backend="liger",
            liger_chunk_mem_const=chunk_mem_const,
            sampled_fp32_weight=sampled_fp32_weight,
        )
    ).cuda()
    hidden = torch.randn(rows, d_model, device="cuda").to(torch.bfloat16)
    hidden.requires_grad_(True)  # Liger skips grad_weight without an input grad
    targets = torch.randint(0, vocab, (rows,), device="cuda")
    weight = model.token_embedding.weight
    with torch.autocast("cuda", dtype=torch.bfloat16):
        if sampled:
            candidates = torch.arange(vocab, device="cuda")
            loss = model(
                None,
                targets,
                sampled_candidates=candidates,
                sampled_targets=targets,
                hidden=hidden,
            )
        else:
            loss = model._linear_ce(hidden, targets)
    loss.backward()
    return (
        loss.detach(),
        weight.grad.detach(),
        hidden.detach(),
        targets,
        weight.detach(),
    )


def reference_grad(hidden, targets, weight):
    """Unfused FP64 loss and weight gradient of the BF16-rounded matmul operands."""
    w = weight.to(torch.bfloat16).double().requires_grad_(True)
    loss = F.cross_entropy(hidden.double() @ w.t(), targets)
    loss.backward()
    return loss.detach(), w.grad


@unittest.skipUnless(LIGER_CUDA, "needs CUDA and Liger Kernel")
class LigerCudaTests(unittest.TestCase):
    def test_chunk_budget_matches_an_fp64_reference(self):
        # 64 chunks at C=1 and 16 chunks at C=4 for this shape.
        for chunk_mem_const in (1, 4):
            with self.subTest(chunk_mem_const=chunk_mem_const):
                loss, grad, hidden, targets, weight = head_only_row_grads(
                    chunk_mem_const, False, sampled=False
                )
                ref_loss, ref_grad = reference_grad(hidden, targets, weight)
                # BF16 logits and grad_logits: ~3 significant digits per element.
                torch.testing.assert_close(
                    loss.double(), ref_loss, rtol=2e-3, atol=2e-3
                )
                torch.testing.assert_close(
                    grad.double(), ref_grad, rtol=2e-2, atol=2e-5
                )

    def test_fp32_weight_keeps_the_forward_and_is_closer_to_fp64(self):
        loss_ref, rounded, hidden, targets, weight = head_only_row_grads(
            1, False, sampled=True
        )
        loss_fp32, fp32, _, _, _ = head_only_row_grads(1, True, sampled=True)
        _, ref_grad = reference_grad(hidden, targets, weight)
        # Autocast rounds the FP32 rows to BF16 for the matmul: same forward.
        self.assertTrue(torch.equal(loss_fp32, loss_ref))
        # Reference path: every row gradient is exactly representable in BF16.
        self.assertTrue(torch.equal(rounded, rounded.to(torch.bfloat16).float()))
        self.assertFalse(torch.equal(fp32, fp32.to(torch.bfloat16).float()))
        rounded_error = (rounded.double() - ref_grad).abs().mean()
        fp32_error = (fp32.double() - ref_grad).abs().mean()
        self.assertLessEqual(fp32_error, rounded_error)


if __name__ == "__main__":
    unittest.main()
