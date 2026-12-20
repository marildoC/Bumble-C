"""Tests for scripts/inspect_m1_tiles.py (CPU: parsers, occupancy, offline compile)."""

import importlib.util
import sys
import tempfile
import unittest
import unittest.mock
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))

import inspect_m1_tiles as inspect

HAS_TRITON = importlib.util.find_spec("triton") is not None
SASS_LINES = (
    "        /*0000*/                   MOV R1, c[0x0][0x28] ;",
    "        /*0010*/              @!P0 LDGSTS.E.BYPASS.128 [R2], [R4.64] ;",
    "        /*0020*/                   HMMA.16816.F16 R8, R12, R16, R8 ;",
    "        /*0030*/               @P1 STG.E.128 [R2.64], R8 ;",
    "        /*0040*/                   LDG.E.128 R4, [R2.64] ;",
    "        /*0050*/                   STS [R3], R4 ;",
    "        /*0060*/                   BAR.SYNC 0x0 ;",
    "   .text._relu2_gemm_kernel: not an instruction",
)
PTX_LINES = (
    "cp.async.cg.shared.global [ %r1 + 0 ], [ %rd2 + 0 ], 0x10, %r3;",
    "cp.async.cg.shared.global [ %r1 + 0 ], [ %rd2 + 0 ], 0x10, %r3;",
    "cp.async.ca.shared.global [ %r1 + 0 ], [ %rd2 + 0 ], 4;",
    "@%p1 st.global.v4.b32 [ %rd1 + 0 ], { %r1, %r2, %r3, %r4 };",
    "st.shared.b32 [%r10+32], %r11;",
    "ld.shared.v4.b32 {%r1, %r2, %r3, %r4}, [%r5];",
    "@%p2 ld.global.v4.b32 { %r1, %r2, %r3, %r4 }, [ %rd3 + 0 ];",
    "bar.sync 0;",
    "mma.sync.aligned.m16n8k16.row.col.f16.f16.f16.f16 {%r1}, {%r2};",
    "ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%r1}, [%r2];",
)


class OccupancyTests(unittest.TestCase):
    """Against the CUDA occupancy rules for sm_86, worked out by hand."""

    def test_m1_in_the_row_83_trace(self):
        # 150 registers: 4,800 -> 4,864 per warp, 13 warps -> 3 CTAs of 4 warps;
        # 48 KiB + 1 KiB reserved: 102,400 // 50,176 = 2. Trace: 17% occupancy.
        result = inspect.sm86_occupancy(150, 4, 49152)
        self.assertEqual((result["by_registers"], result["by_shared"]), (3, 2))
        self.assertEqual(result["ctas_per_sm"], 2)
        self.assertAlmostEqual(result["occupancy"], 8 / 48)

    def test_register_limit(self):
        # 190 registers: 6,080 -> 6,144 per warp, 10 warps -> 2 CTAs;
        # 168: 5,376 per warp, 12 warps -> 3 CTAs.
        self.assertEqual(inspect.sm86_occupancy(190, 4, 32768)["ctas_per_sm"], 2)
        self.assertEqual(inspect.sm86_occupancy(168, 4, 32768)["ctas_per_sm"], 3)

    def test_cublas_tile_one_cta(self):
        self.assertEqual(inspect.sm86_occupancy(158, 8, 73728)["ctas_per_sm"], 1)

    def test_waves(self):
        result = inspect.waves(7680, 2, sms=82)
        self.assertEqual(result["concurrent_ctas"], 164)
        self.assertAlmostEqual(result["waves"], 7680 / 164)
        self.assertAlmostEqual(result["tail_efficiency"], (7680 / 164) / 47)
        self.assertEqual(inspect.waves(10, 0)["tail_efficiency"], 0.0)


class ParserTests(unittest.TestCase):
    def test_resource_usage(self):
        text = (
            " Function _relu2_gemm_kernel:\n"
            "  REG:150 STACK:0 SHARED:0 LOCAL:8 CONSTANT[0]:416 TEXTURE:0\n"
        )
        self.assertEqual(
            inspect.parse_resource_usage(text),
            {"reg": 150, "stack": 0, "local": 8, "shared": 0},
        )
        self.assertEqual(inspect.parse_resource_usage("")["reg"], None)

    def test_ptx_facts(self):
        ptx = "\n".join(PTX_LINES)
        facts = inspect.ptx_facts(ptx)
        self.assertEqual(facts["cp_async_bytes"], {"4": 1, "16": 2})
        self.assertEqual(
            facts["memory_ops"],
            {
                "ld.global.v4.b32": 1,
                "ld.shared.v4.b32": 1,
                "st.global.v4.b32": 1,
                "st.shared.b32": 1,
            },
        )
        self.assertEqual((facts["bar_sync"], facts["mma_sync"]), (1, 1))
        self.assertEqual(facts["ldmatrix"], 1)

    def test_sass_facts(self):
        sass = "\n".join(SASS_LINES)
        facts = inspect.sass_facts(sass)
        self.assertEqual(facts["instructions"], 7)
        self.assertEqual(facts["opcodes"]["LDGSTS"], 1)
        self.assertEqual(facts["opcodes"]["HMMA"], 1)
        self.assertEqual(facts["opcodes"]["STS"], 1)
        self.assertEqual((facts["wide_stores"], facts["wide_loads"]), (1, 1))

    def test_ncu_csv(self):
        text = (
            "==PROF== Connected\n"
            '"ID","Kernel Name","gpu__time_duration.sum"\n'
            '"","","msecond"\n'
            '"0","_relu2_gemm_kernel","1.55"\n'
            '"1","_relu2_gemm_kernel","1.45"\n'
        )
        rows = inspect.parse_ncu_csv(text)
        self.assertEqual(len(rows), 2)
        self.assertEqual(rows[1]["gpu__time_duration.sum"], "1.45")
        self.assertEqual(inspect.parse_ncu_csv("nothing"), [])

    def test_ncu_degrades_without_the_tool(self):
        with unittest.mock.patch.object(inspect, "find_ncu", return_value=None):
            record = inspect.ncu(Path("unused.json"))
        self.assertEqual(record, {"available": False, "reason": "ncu not on PATH"})


class VariantTests(unittest.TestCase):
    def test_names_are_unique_and_cover_the_candidate(self):
        names = [inspect.variant_name(v) for v in inspect.variants()]
        self.assertEqual(len(names), len(set(names)))
        for name in (
            "m1_fwd_BM128_BN128_BK32_s4_w4_G8",
            "even_bwd_BM128_BN128_BK32_s3_w4_G8",
            "even_masked_fwd_BM128_BN128_BK32_s4_w4_G8",
            "plain_bwd_BM128_BN128_BK32_s4_w4_G8",
        ):
            self.assertIn(name, names)

    def test_specialization_matches_the_launch_strides(self):
        names = ["a_ptr", "M", "stride_ak", "stride_bk", "stride_bn", "stride_cn", "X"]
        sig, const, attrs = inspect.specialization(names, False, {"X": 3})
        self.assertEqual(
            const, {"stride_ak": 1, "stride_cn": 1, "stride_bk": 1, "X": 3}
        )
        self.assertEqual(
            (sig["a_ptr"], sig["M"], sig["stride_bn"]), ("*fp16", "i32", "i32")
        )
        self.assertEqual(set(attrs), {(0,), (1,), (4,)})
        _, const, _ = inspect.specialization(names, True, {})
        self.assertIn("stride_bn", const)
        self.assertNotIn("stride_bk", const)


@unittest.skipUnless(HAS_TRITON, "Triton is not installed")
class OfflineCompileTests(unittest.TestCase):
    """Offline sm_86 compile (no GPU): the EVEN path keeps the vector widths."""

    def compile(self, kernel, backward, flags):
        cfg = inspect.config(128, 128, 32, 4, 4)
        variant = {"kernel": kernel, "backward": backward, "flags": flags}
        variant["config"] = cfg
        try:
            return inspect.compile_variant(variant)
        except (RuntimeError, OSError) as exc:  # e.g. no usable ptxas here
            self.skipTest(f"offline compile unavailable: {exc}")

    def test_even_path_vs_m1(self):
        for backward in (False, True):
            m1 = self.compile("m1", backward, {})
            even = self.compile("even", backward, {"EVEN": True, "PLAIN": False})
            self.assertEqual(m1["shared_bytes"], 49152)  # 3 x 16 KiB stages
            self.assertEqual(even["shared_bytes"], m1["shared_bytes"])
            self.assertEqual(even["ptx"]["cp_async_bytes"], {"16": 32})
            self.assertEqual(even["ptx"]["mma_sync"], m1["ptx"]["mma_sync"])
            stores = m1["ptx"]["memory_ops"].get("st.global.v4.b32")
            self.assertEqual(even["ptx"]["memory_ops"].get("st.global.v4.b32"), stores)
            if "sass" in m1:
                self.assertLess(
                    even["sass"]["instructions"], m1["sass"]["instructions"]
                )
                self.assertEqual(even["local"], 0)

    def test_offline_mode_refuses_an_existing_output(self):
        with tempfile.NamedTemporaryFile() as existing, self.assertRaises(SystemExit):
            inspect.main(["--offline", "--out", existing.name])


if __name__ == "__main__":
    unittest.main()
