"""Unit tests for host CLI, profile serialization, and SSIM verification."""

import contextlib
import io
import json
from pathlib import Path
import tempfile
import unittest
from unittest import mock

import numpy as np

from turboscene.benchmarks.verify_ssim import compare_arrays
from turboscene.cli import build_parser, main as cli_main
from turboscene.config import CompileConfig, get_profile_config
from turboscene.report import CompileReport


class TestCliAndSsim(unittest.TestCase):
    def test_profile_configs_round_trip(self):
        for name in ("film", "preview", "gamedev", "eevee-rt"):
            cfg = get_profile_config(name)
            reloaded = CompileConfig.from_dict(cfg.to_dict())
            self.assertEqual(reloaded.profile, name)
            self.assertEqual(reloaded.bounces.samples, cfg.bounces.samples)
            self.assertEqual(reloaded.bounces.render_engine, cfg.bounces.render_engine)

        with self.assertRaises(ValueError):
            get_profile_config("nonexistent")

    def test_cli_parser_and_overwrite_guard(self):
        parser = build_parser()
        ns = parser.parse_args(["compile", "in.blend", "-o", "out.blend", "--profile", "film", "--geo-nodes-collapse"])
        self.assertEqual(ns.command, "compile")
        self.assertTrue(ns.geo_nodes_collapse)

        stderr = io.StringIO()
        with contextlib.redirect_stderr(stderr):
            rc = cli_main(["compile", "same.blend", "-o", "same.blend"])
        self.assertEqual(rc, 2)
        self.assertIn("--in-place", stderr.getvalue())

    def test_missing_blender_returns_clean_exit_code_2(self):
        stderr = io.StringIO()
        with mock.patch("turboscene.cli.find_blender_binary", return_value=None):
            with contextlib.redirect_stderr(stderr):
                rc = cli_main(["audit", "scene.blend"])
        self.assertEqual(rc, 2)
        self.assertIn("brew install --cask blender", stderr.getvalue())

    def test_report_json_and_summary(self):
        rep = CompileReport(profile="film", input_path="a.blend", output_path="a_turbo.blend")
        rep.finalize_scores()
        parsed = json.loads(rep.to_json())
        self.assertEqual(parsed["profile"], "film")
        self.assertIn("TurboScene Report", rep.format_terminal_summary())

    def test_ssim_identical_and_degraded_and_heatmap(self):
        rng = np.random.default_rng(42)
        ref = rng.integers(30, 220, size=(64, 64, 3), dtype=np.uint8)

        same = compare_arrays(ref, ref.copy())
        self.assertAlmostEqual(same.ssim, 1.0, places=5)
        self.assertEqual(same.mean_luminance_drift_pct, 0.0)

        degraded = np.clip(ref.astype(np.int16) - 60, 0, 255).astype(np.uint8)
        with tempfile.TemporaryDirectory() as tmp:
            hm_path = Path(tmp) / "diff.png"
            diff = compare_arrays(ref, degraded, heatmap_path=hm_path)
            self.assertLess(diff.ssim, 0.90)
            self.assertGreater(diff.mean_luminance_drift_pct, 10.0)
            self.assertTrue(hm_path.is_file())
            self.assertGreater(hm_path.stat().st_size, 100)

    def test_external_plugin_probe_fallback_to_taau(self):
        from turboscene.temporal.upscaler_base import select_upscaler_backend

        failed_probe = mock.Mock(returncode=1)
        with (
            mock.patch("platform.system", return_value="Linux"),
            mock.patch("shutil.which", return_value="/usr/local/bin/turboscene-upscaler-dlss"),
            mock.patch("subprocess.run", return_value=failed_probe) as run_mock,
        ):
            backend = select_upscaler_backend("auto")
            self.assertEqual(backend.name, "taau")
            self.assertGreaterEqual(run_mock.call_count, 1)
            self.assertIn("--probe", run_mock.call_args_list[0].args[0])

    def test_build_extension_zip_contains_required_bundle(self):
        import zipfile
        from scripts.build_extension_zip import build_extension_zip

        with tempfile.TemporaryDirectory() as tmp:
            out_zip = Path(tmp) / "turboscene-test.zip"
            file_count, size_bytes = build_extension_zip(out_zip)
            self.assertGreater(file_count, 15)
            self.assertGreater(size_bytes, 1000)
            with zipfile.ZipFile(out_zip, "r") as zf:
                names = set(zf.namelist())
                self.assertIn("blender_manifest.toml", names)
                self.assertIn("__init__.py", names)
                self.assertIn("LICENSE", names)
                self.assertIn("turboscene/__init__.py", names)
                self.assertIn("turboscene/native/metalfx_upscaler/main.swift", names)
                self.assertIn("turboscene/benchmarks/run_benchmarks.py", names)

    def test_doctor_json_and_parser_flags(self):
        parser = build_parser()
        for cmd_args in (
            ["doctor", "--json"],
            ["audit", "in.blend", "--json"],
            ["compile", "in.blend", "--json"],
            ["bench", "--alternate", "--runs", "3", "--json"],
            ["render", "in.blend", "--json"],
        ):
            ns = parser.parse_args(cmd_args)
            self.assertTrue(ns.json)
        ns_bench = parser.parse_args(["bench", "--alternate", "--runs", "3"])
        self.assertTrue(ns_bench.alternate)
        self.assertEqual(ns_bench.runs, 3)
        ns_eevee = parser.parse_args(["compile", "in.blend", "--profile", "eevee-rt"])
        self.assertEqual(ns_eevee.profile, "eevee-rt")
        ns_render = parser.parse_args(["render", "in.blend", "--samples", "40", "--geo-nodes-collapse"])
        self.assertEqual(ns_render.samples, 40)
        self.assertTrue(ns_render.geo_nodes_collapse)

        stdout = io.StringIO()
        with contextlib.redirect_stdout(stdout):
            rc = cli_main(["doctor", "--json"])
        self.assertEqual(rc, 0)
        payload = json.loads(stdout.getvalue())
        for key in ("blender", "python", "dependencies", "ffmpeg", "upscaler", "ready_for_track_a", "ready_for_track_b"):
            self.assertIn(key, payload)

    def test_audit_json_emits_pure_json_without_blender_banner(self):
        def _fake_run(cmd, capture_output=False, text=False, check=False):
            self.assertTrue(capture_output)
            rep_idx = cmd.index("--report") + 1
            Path(cmd[rep_idx]).write_text('{"profile": "audit", "before_score": 42}\n', encoding="utf-8")
            return mock.Mock(returncode=0, stdout="Blender 5.3.0\n", stderr="")

        stdout = io.StringIO()
        with (
            mock.patch("turboscene.cli.find_blender_binary", return_value="/usr/bin/blender"),
            mock.patch("subprocess.run", side_effect=_fake_run),
            contextlib.redirect_stdout(stdout),
        ):
            rc = cli_main(["audit", "scene.blend", "--json"])
        self.assertEqual(rc, 0)
        parsed = json.loads(stdout.getvalue())
        self.assertEqual(parsed["before_score"], 42)

    def test_alternated_benchmark_schedule_and_batch_remove(self):
        from turboscene.benchmarks.run_benchmarks import build_benchmark_schedule
        from turboscene.passes.deduplicate import _batch_remove_ids

        sched1 = build_benchmark_schedule(runs=1, alternate=True)
        self.assertEqual(sched1, [["raw", "film", "preview"], ["preview", "film", "raw"]])

        sched3 = build_benchmark_schedule(runs=3, alternate=True)
        self.assertEqual(
            sched3,
            [
                ["raw", "film", "preview"],
                ["preview", "film", "raw"],
                ["raw", "film", "preview"],
            ],
        )
        self.assertEqual(build_benchmark_schedule(runs=2, alternate=False), [["raw", "film", "preview"]] * 2)

        batch_mod = mock.Mock()
        a, b = object(), object()
        removed = _batch_remove_ids(batch_mod, [a, b, a])
        self.assertEqual(removed, 2)
        batch_mod.data.batch_remove.assert_called_once_with(ids=[a, b])

        legacy_mod = mock.Mock()
        del legacy_mod.data.batch_remove
        fallback_col = mock.Mock()
        removed_legacy = _batch_remove_ids(legacy_mod, [a, b], fallback_col)
        self.assertEqual(removed_legacy, 2)
        self.assertEqual(fallback_col.remove.call_count, 2)


if __name__ == "__main__":
    unittest.main()
