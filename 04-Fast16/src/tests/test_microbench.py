"""CPU checks for the microbenchmark harness (statistics, rotation, interleaving)."""

import importlib.util
import json
import sys
import tempfile
import unittest
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))

import microbench

LIGER_CUDA = torch.cuda.is_available() and bool(
    importlib.util.find_spec("liger_kernel")
)


class StatisticsTests(unittest.TestCase):
    def test_summary_of_known_values(self):
        # Sorted 1..9: median 5; inclusive quartiles at positions 2 and 6 -> 3, 7.
        result = microbench.summarize([9, 1, 8, 2, 7, 3, 6, 4, 5])
        self.assertEqual(result["median_ms"], 5)
        self.assertEqual((result["q1_ms"], result["q3_ms"]), (3, 7))
        self.assertEqual(result["iqr_ms"], 4)
        self.assertEqual((result["min_ms"], result["max_ms"], result["n"]), (1, 9, 9))

    def test_single_value_and_empty_input(self):
        self.assertEqual(microbench.summarize([2.5])["iqr_ms"], 0)
        with self.assertRaises(ValueError):
            microbench.summarize([])


class InterleavingTests(unittest.TestCase):
    def test_orders_rotate_so_each_arm_leads_once(self):
        orders = microbench.rotated_orders(["a", "b", "c"], 3)
        self.assertEqual(orders, [["a", "b", "c"], ["b", "c", "a"], ["c", "a", "b"]])
        self.assertEqual({order[0] for order in orders}, {"a", "b", "c"})

    def test_warmup_then_rounds_in_rotated_order(self):
        calls = []

        def arm(name, value):
            def run():
                calls.append(name)
                return value

            return run

        results = microbench.run_interleaved(
            {"a": arm("a", 1.0), "b": arm("b", 2.0)},
            warmup=2,
            rounds=2,
            iters_per_round=3,
        )
        self.assertEqual(calls[:4], ["a", "a", "b", "b"])  # warm-up, not timed
        self.assertEqual(calls[4:], ["a"] * 3 + ["b"] * 3 + ["b"] * 3 + ["a"] * 3)
        self.assertEqual(results["a"]["n"], 6)
        self.assertEqual(results["b"]["median_ms"], 2.0)
        self.assertEqual(results["a"]["round_medians_ms"], [1.0, 1.0])

    def test_output_path_must_be_fresh(self):
        with tempfile.NamedTemporaryFile() as existing, self.assertRaises(SystemExit):
            microbench.main(["--case", "loss-head", "--out", existing.name])


TEMPLATE = "triton_tem_fused_mm_0 = async_compile.triton('triton_tem_fused_mm_0', '''"
POINTWISE = (
    "triton_poi_fused__to_copy_mul_pow_relu_threshold_backward_1 = "
    "async_compile.triton('x', '''"
)
EXTERN = "        extern_kernels.mm(buf0, buf1, out=buf2)"
GENERATED_BACKWARD = f"{TEMPLATE}\n{POINTWISE}\n{EXTERN}"


class InductorFactsTests(unittest.TestCase):
    def test_separate_relu2_kernel_after_an_extern_gemm(self):
        facts = microbench.inductor_facts(["forward code", GENERATED_BACKWARD])
        self.assertEqual(facts["backward_extern_mm_calls"], 1)
        self.assertEqual(facts["backward_template_kernels"], ["triton_tem_fused_mm_0"])
        self.assertTrue(facts["relu2_backward_separate_kernel"])
        self.assertFalse(facts["relu2_backward_in_template_epilogue"])

    def test_relu2_backward_in_a_template_epilogue(self):
        code = (
            "triton_tem_fused_mm_mul_pow_relu_threshold_backward_3 = "
            "async_compile.triton('a', '''"
        )
        facts = microbench.inductor_facts([code])
        self.assertTrue(facts["relu2_backward_in_template_epilogue"])
        self.assertFalse(facts["relu2_backward_separate_kernel"])

    def test_every_case_is_selectable(self):
        cases = ("loss-head", "mlp-inductor", "mlp", "rope", "sink", "mlp-codegen")
        for case in (*cases, "qkv", "norm", "muon"):
            args = microbench.parse_args(["--case", case, "--out", "x.json"])
            self.assertEqual(args.case, case)
        args = microbench.parse_args(["--case", "mlp-codegen", "--out", "x.json"])
        self.assertEqual(args.variants, list(microbench.CODEGEN_VARIANTS))
        with self.assertRaises(SystemExit):
            microbench.parse_args(
                ["--case", "mlp-codegen", "--variants", "nope", "--out", "x.json"]
            )
        self.assertEqual(
            microbench.parse_args(["--case", "mlp", "--out", "x"]).mlp_layout, "2d"
        )
        with self.assertRaises(SystemExit):
            microbench.parse_args(["--case", "mlp", "--mlp-layout", "4d", "--out", "x"])

    def test_package_versions_come_from_metadata(self):
        # liger_kernel has no __version__; the metadata lookup still finds torch.
        self.assertEqual(
            microbench.package_version("torch").split("+")[0],
            torch.__version__.split("+")[0],
        )
        self.assertIsNone(microbench.package_version("no_such_package_xyz"))


class CodegenVariantTests(unittest.TestCase):
    """The mlp-codegen contexts on CPU, eager: shapes and the same function per backend."""

    def run_variant(self, variant, backend):
        module, step, clear = microbench.codegen_variant(
            variant, backend, rows=64, seed=3, device="cpu"
        )
        clear()
        step(module)
        return module, {n: p.grad.clone() for n, p in module.named_parameters()}

    def test_contexts_have_the_intended_structure(self):
        mlp2d, _ = self.run_variant("mlp2d", "reference")
        residual, _ = self.run_variant("residual3d", "reference")
        model, _ = self.run_variant("model", "reference")
        self.assertEqual(type(mlp2d).__name__, "ReLU2MLP")
        self.assertEqual(len(residual.mlps), 2)
        self.assertEqual(len(model.blocks), 2)
        self.assertEqual(model.cfg.attention_pattern, "GL")
        with self.assertRaises(ValueError):
            microbench.codegen_variant("nope", "reference", 64, 3, "cpu")

    def test_fused_backend_computes_the_reference_gradients(self):
        # On CPU the fused op runs its reference composition, so both backends
        # must give identical gradients for every context (same seed, same data).
        for variant in microbench.CODEGEN_VARIANTS:
            with self.subTest(variant=variant):
                _, reference = self.run_variant(variant, "reference")
                fused_module, fused = self.run_variant(variant, "fused")
                self.assertTrue(
                    any(m.fused for m in fused_module.modules() if hasattr(m, "fused"))
                )
                self.assertEqual(reference.keys(), fused.keys())
                for name, grad in reference.items():
                    self.assertTrue(torch.equal(fused[name], grad), name)


@unittest.skipUnless(LIGER_CUDA, "needs CUDA and Liger Kernel")
class LossHeadCudaTests(unittest.TestCase):
    def test_small_loss_head_benchmark_runs_and_records_every_arm(self):
        with tempfile.TemporaryDirectory() as directory:
            out = Path(directory) / "bench.json"
            argv = [
                "--case", "loss-head", "--widths", "1024", "32768",
                "--chunk-mem-consts", "1", "4", "--rows", "2048",
                "--warmup", "1", "--rounds", "2", "--iters-per-round", "2",
                "--out", str(out),
            ]  # fmt: skip
            self.assertEqual(microbench.main(argv), 0)
            record = json.loads(out.read_text())
        self.assertEqual(
            set(record["arms"]), {"P1024_C1", "P1024_C4", "P32768_C1", "P32768_C4"}
        )
        for arm in record["arms"].values():
            self.assertEqual(arm["n"], 4)
            self.assertGreater(arm["median_ms"], 0)
            self.assertGreater(arm["transient_gib"], 0)


CUDA_TRITON = torch.cuda.is_available() and bool(importlib.util.find_spec("triton"))


@unittest.skipUnless(CUDA_TRITON, "needs CUDA and Triton")
class KernelCaseCudaTests(unittest.TestCase):
    """Each A5-A7 case runs end to end at a small size (default compile mode)."""

    def run_case(self, case, *extra):
        with tempfile.TemporaryDirectory() as directory:
            out = Path(directory) / "bench.json"
            argv = [
                "--case", case, "--rows", "4096", "--warmup", "1", "--rounds", "2",
                "--iters-per-round", "1", "--compile-mode", "default",
                "--out", str(out), *extra,
            ]  # fmt: skip
            self.assertEqual(microbench.main(argv), 0)
            return json.loads(out.read_text())

    def test_mlp_case(self):
        arms = self.run_case("mlp")["arms"]
        self.assertIn("fwdbwd_fused", arms)
        self.assertIn("da_fused_kernel", arms)
        self.assertIn("fwdbwd_reference_triton_gemms", arms)
        self.assertIn("fwdbwd_fused_prologue", arms)
        self.assertNotIn("fwdbwd_fused_unflattened", arms)
        arms = self.run_case("mlp", "--mlp-layout", "3d")["arms"]
        self.assertIn("fwdbwd_fused_unflattened", arms)
        self.assertIn("fwdbwd_fused", arms)

    def test_mlp_inductor_case_records_the_generated_code(self):
        record = self.run_case("mlp-inductor", "--compiles", "1")
        self.assertEqual(len(record["compiles"]), 1)
        record = self.run_case(
            "mlp-inductor", "--compiles", "1", "--gemm-backends", "TRITON"
        )
        self.assertGreaterEqual(record["compiles"][0]["codes"], 2)  # fwd + bwd

    def test_rope_case(self):
        self.assertIn("fwdbwd_pairswap", self.run_case("rope")["arms"])

    def test_qkv_norm_and_muon_cases(self):
        self.assertEqual(
            set(self.run_case("qkv")["arms"]), {"fwdbwd_reference", "fwdbwd_fused"}
        )
        self.assertEqual(
            set(self.run_case("norm")["arms"]), {"fwdbwd_reference", "fwdbwd_fused"}
        )
        self.assertEqual(
            set(self.run_case("muon")["arms"]), {"step_shape", "step_merged"}
        )

    def test_mlp_codegen_case_writes_code_and_facts(self):
        with tempfile.TemporaryDirectory() as directory:
            out = Path(directory) / "bench.json"
            argv = [
                "--case", "mlp-codegen", "--variants", "mlp2d", "residual3d",
                "--rows", "4096", "--iters-per-round", "1",
                "--compile-mode", "default", "--out", str(out),
            ]  # fmt: skip
            self.assertEqual(microbench.main(argv), 0)
            record = json.loads(out.read_text())
            files = {p.name for p in (Path(directory) / "codegen").iterdir()}
        results = record["variants"]
        self.assertEqual(
            [(r["variant"], r["backend"]) for r in results],
            [
                ("mlp2d", "reference"),
                ("mlp2d", "fused"),
                ("residual3d", "reference"),
                ("residual3d", "fused"),
            ],
        )
        for result in results:
            kinds = [code["kind"] for code in result["codes"]]
            self.assertIn("backward", kinds)
            self.assertTrue({code["file"] for code in result["codes"]} <= files)
        self.assertIsNotNone(record["environment"]["packages"]["triton"])

    @unittest.skipUnless(importlib.util.find_spec("flash_attn"), "needs flash-attn")
    def test_sink_case(self):
        self.assertIn("local_fwdbwd_flash", self.run_case("sink")["arms"])


if __name__ == "__main__":
    unittest.main()
