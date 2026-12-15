"""CPU unit tests for scripts/make_track_c_report.py."""

import json
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import MagicMock, patch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))

import make_track_c_report


def _write_synthetic_run(
    run_dir: Path,
    *,
    target_reached: bool = True,
    primary_s: float = 24000.0,
    secondary_s: float = 23850.0,
    qual_ce: float = 3.0012,
) -> None:
    run_dir.mkdir(parents=True, exist_ok=True)
    t0 = 1_800_000_000.0
    tps = 163_840
    lines = [
        json.dumps(
            {
                "time_unix": t0,
                "event": "start",
                "step": 0,
                "total_steps": 18310,
                "args": {
                    "seed": 1337,
                    "seq_len": 2048,
                    "lr": 0.0012,
                    "muon_lr": 0.0016,
                    "warmup_tokens": 10_000_000,
                    "stage1_tokens": 2_100_000_000,
                    "decay_tokens": 900_000_000,
                    "sampled_softmax": "pr360",
                    "full_softmax_at_decay": True,
                    "dtype": "fp16",
                    "fp16_accum": True,
                    "liger_fp16_mode": "bf16",
                    "mlp_backend": "fused_fp16acc",
                    "eval_dtype": "bf16",
                },
                "schedule": {
                    "tokens_per_step": tps,
                    "decay_required_tokens": {"stage1_l2.bin": 1_499_955_200},
                },
            }
        ),
        json.dumps(
            {
                "time_unix": t0 + 180.0,
                "event": "train",
                "step": 1,
                "tokens": tps,
                "stage": "stable-L2",
                "loss": 9.1,
                "averaged_steps": 1,
                "lr": 1e-5,
                "grad_norm": 1.1,
                "tokens_per_second": 900.0,
                "candidate_max": 10240,
            }
        ),
        json.dumps(
            {
                "time_unix": t0 + 1000.0,
                "event": "train",
                "step": 1000,
                "tokens": 1000 * tps,
                "stage": "stable-L2",
                "loss": 3.55,
                "averaged_steps": 10,
                "lr": 0.0012,
                "grad_norm": 0.25,
                "tokens_per_second": 109000.0,
                "candidate_max": 10240,
            }
        ),
        json.dumps(
            {
                "time_unix": t0 + 12000.0,
                "event": "train",
                "step": 10000,
                "tokens": 10000 * tps,
                "stage": "stable-l3_mix_25",
                "loss": 3.15,
                "averaged_steps": 10,
                "lr": 0.0012,
                "grad_norm": 0.21,
                "tokens_per_second": 105000.0,
                "candidate_max": 14336,
            }
        ),
        json.dumps(
            {
                "time_unix": t0 + 20000.0,
                "event": "train",
                "step": 15000,
                "tokens": 15000 * tps,
                "stage": "decay-l3_mix_50",
                "loss": 2.75,
                "averaged_steps": 10,
                "lr": 0.0004,
                "grad_norm": 0.19,
                "tokens_per_second": 99500.0,
                "candidate_max": 32768,
            }
        ),
        json.dumps(
            {
                "time_unix": t0 + 23400.0,
                "event": "validation",
                "step": 16250,
                "tokens": 16250 * tps,
                "loss": 3.0145,
                "perplexity": 20.38,
                "sequences": 128,
                "full_vocabulary": True,
            }
        ),
        json.dumps(
            {
                "time_unix": t0 + secondary_s,
                "event": "validation",
                "step": 16500,
                "tokens": 16500 * tps,
                "loss": qual_ce,
                "perplexity": 20.11,
                "sequences": 128,
                "full_vocabulary": True,
            }
        ),
    ]
    (run_dir / "metrics.jsonl").write_text("\n".join(lines) + "\n")

    if target_reached:
        target_payload = {
            "target_reached": True,
            "target_ce": make_track_c_report.TARGET_CE,
            "primary_wall_s": primary_s,
            "secondary_wall_s": secondary_s,
            "checkpoint": str(run_dir / "target_reached.pt"),
            "checkpoint_sha256": "a" * 64,
            "preceding_evaluation": {
                "step": 16250,
                "tokens": 16250 * tps,
                "loss": 3.0145,
                "perplexity": 20.38,
            },
            "qualifying_evaluation": {
                "step": 16500,
                "tokens": 16500 * tps,
                "loss": qual_ce,
                "perplexity": 20.11,
            },
            "memory": {
                "peak_allocated_gib": 19.73,
                "peak_reserved_gib": 21.10,
            },
        }
    else:
        target_payload = {
            "target_reached": False,
            "target_ce": make_track_c_report.TARGET_CE,
            "best_evaluation": {
                "step": 16500,
                "tokens": 16500 * tps,
                "loss": 3.0200,
                "perplexity": 20.49,
            },
            "memory": {
                "peak_allocated_gib": 19.73,
                "peak_reserved_gib": 21.10,
            },
        }
    (run_dir / "target_result.json").write_text(json.dumps(target_payload, indent=2))
    (run_dir / "validation.json").write_text(
        json.dumps(
            {
                "checkpoint": str(run_dir / "target_reached.pt"),
                "checkpoint_sha256": "a" * 64,
                "loss": qual_ce + 0.0001,
                "tokenizer_sha256": "b" * 64,
                "validation_sha256": "c" * 64,
            },
            indent=2,
        )
    )
    (run_dir / "data_verify.json").write_text(
        json.dumps(
            {
                "prepared_fresh": True,
                "prepare_seconds": 1200.0,
                "verify_seconds": 45.0,
                "total_seconds": 1245.0,
                "files": {
                    "tokenizer.json": {"actual": "b" * 64, "match": True},
                    "val_l2.bin": {"actual": "c" * 64, "match": True},
                },
            },
            indent=2,
        )
    )
    (run_dir / "environment.json").write_text(
        json.dumps(
            {
                "arm": "candidate",
                "gpu": {
                    "name": "NVIDIA GeForce RTX 3090",
                    "uuid": "GPU-test-uuid",
                    "driver_version": "570.124",
                    "power_limit": "350.00 W",
                    "power_default_limit": "350.00 W",
                    "clocks_max_sm": "2100 MHz",
                    "clocks_max_mem": "9751 MHz",
                },
                "packages": {
                    "torch": "2.8.0+cu128",
                    "cuda": "12.8",
                    "flash_attn": "2.8.3",
                    "liger_kernel": "0.8.4",
                    "triton": "3.4.0",
                },
                "host": {
                    "cpu_count": 32,
                    "ram_gib": 128.0,
                    "disk_total_gib": 100.0,
                    "platform": "Linux-test",
                },
                "env": {
                    "DTYPE": "fp16",
                    "FP16_ACCUM": "1",
                    "MUON_LR": "1.6e-3",
                    "ADAMW_LR": "1.2e-3",
                },
            },
            indent=2,
        )
    )
    (run_dir / "vast_3b.json").write_text(
        json.dumps({"arm": "candidate", "git": {"commit": "deadbeef", "dirty": False}})
    )


class MakeTrackCReportTests(unittest.TestCase):
    def test_generates_result_json_markdown_and_all_plots_against_baselines_3b(self):
        with tempfile.TemporaryDirectory() as tmp:
            cand_dir = Path(tmp) / "rtx3090_track_c_3b_cand"
            out_dir = Path(tmp) / "report"
            _write_synthetic_run(cand_dir, target_reached=True)

            summary = make_track_c_report.generate_report(
                cand_dir,
                reference_dir=ROOT / "baselines" / "3b",
                out_dir=out_dir,
            )
            result = json.loads(Path(summary["result_json"]).read_text())
            self.assertEqual(result["track"], "C")
            self.assertEqual(result["status"], "verified_completed")
            self.assertTrue(result["evaluation"]["target_reached"])
            self.assertAlmostEqual(
                result["timing"]["process_to_target_seconds"], 24000.0
            )
            self.assertAlmostEqual(result["timing"]["peak_allocated_gib"], 19.73)
            self.assertAlmostEqual(result["timing"]["preprocessing_seconds"], 1245.0)
            self.assertAlmostEqual(
                result["evaluation"]["trainer_evaluator_ce_delta"], 0.0001, places=6
            )
            self.assertEqual(result["evaluation"]["checkpoint_sha256"], "a" * 64)
            self.assertEqual(
                result["parameters"]["unique_total_during_training"], 146496016
            )
            self.assertEqual(result["code_revision_or_patch"], "deadbeef (clean)")

            if make_track_c_report.HAS_MATPLOTLIB:
                expected_stems = (
                    "plot_val_ce_vs_time",
                    "plot_val_ce_vs_tokens",
                    "plot_train_loss_by_width",
                    "plot_throughput_and_stability",
                    "plot_track_c_progression",
                )
                for stem in expected_stems:
                    for ext in ("png", "svg"):
                        p = out_dir / f"{stem}.{ext}"
                        self.assertTrue(p.is_file(), f"Missing {p}")
                        self.assertGreater(p.stat().st_size, 1000)

            md = Path(summary["report_md"]).read_text()
            self.assertIn("**REACHED**", md)
            self.assertIn("supplied historical `baselines/3b`", md)
            self.assertIn("19.73 GiB", md)

    def test_plot_functions_exercise_all_five_figures_with_mocked_pyplot(self):
        class FakeBar:
            def __init__(self, height: float):
                self._h = height

            def get_height(self) -> float:
                return self._h

            def get_x(self) -> float:
                return 0.0

            def get_width(self) -> float:
                return 0.4

        class FakeAxis:
            def __init__(self):
                self.spines = {"top": MagicMock(), "right": MagicMock()}

            def bar(self, xs, heights, **kwargs):
                return [FakeBar(float(h)) for h in heights]

            def __getattr__(self, name):
                return MagicMock()

        class FakeFig:
            def savefig(self, dest, **kwargs):
                Path(dest).write_bytes(b"fake-plot-bytes")

            def suptitle(self, *args, **kwargs):
                return None

        class FakePlt:
            def subplots(self, nrows, ncols, **kwargs):
                axes = [FakeAxis() for _ in range(ncols)]
                return FakeFig(), (axes[0] if ncols == 1 else axes)

            def close(self, fig):
                return None

        with tempfile.TemporaryDirectory() as tmp:
            cand_dir = Path(tmp) / "cand"
            out_dir = Path(tmp) / "out"
            _write_synthetic_run(cand_dir, target_reached=True)
            with (
                patch.object(make_track_c_report, "HAS_MATPLOTLIB", True),
                patch.object(
                    make_track_c_report, "_get_pyplot", return_value=FakePlt()
                ),
            ):
                summary = make_track_c_report.generate_report(
                    cand_dir,
                    reference_dir=ROOT / "baselines" / "3b",
                    out_dir=out_dir,
                )
            self.assertEqual(len(summary["plots"]), 10)
            for name in summary["plots"]:
                self.assertTrue((out_dir / name).is_file())

    def test_handles_not_reached_and_matched_reference(self):
        with tempfile.TemporaryDirectory() as tmp:
            cand_dir = Path(tmp) / "cand_miss"
            ref_dir = Path(tmp) / "ref_matched"
            out_dir = Path(tmp) / "report_miss"
            _write_synthetic_run(
                cand_dir, target_reached=False, qual_ce=3.0200, secondary_s=26000.0
            )
            _write_synthetic_run(
                ref_dir, target_reached=True, primary_s=37000.0, secondary_s=36800.0
            )
            summary = make_track_c_report.generate_report(
                cand_dir, reference_dir=ref_dir, out_dir=out_dir
            )
            result = json.loads(Path(summary["result_json"]).read_text())
            self.assertEqual(result["status"], "completed_target_not_reached")
            self.assertFalse(result["evaluation"]["target_reached"])
            self.assertIsNone(result["timing"]["process_to_target_seconds"])
            md = Path(summary["report_md"]).read_text()
            self.assertIn("**NOT REACHED**", md)
            self.assertIn("Matched Control (`ref_matched`)", md)

    def test_detect_replayed_steps(self):
        events = [
            {"step": 10, "averaged_steps": 10, "tokens": 10 * 163840},
            {"step": 20, "averaged_steps": 10, "tokens": 20 * 163840},
            {"step": 20, "averaged_steps": 10, "tokens": 20 * 163840},
        ]
        rep_ev, rep_tok = make_track_c_report.detect_replayed_steps(events)
        self.assertEqual(rep_ev, 1)
        self.assertEqual(rep_tok, 10 * 163840)


if __name__ == "__main__":
    unittest.main()
