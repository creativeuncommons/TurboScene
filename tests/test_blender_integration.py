"""Headless Blender integration tests (auto-skipped until Blender is installed)."""

import json
from pathlib import Path
import subprocess
import tempfile
import unittest

from turboscene.cli import build_blender_subprocess_cmd, find_blender_binary

_BLENDER_BIN = find_blender_binary()


@unittest.skipUnless(_BLENDER_BIN is not None, "Blender binary not installed locally")
class TestBlenderIntegration(unittest.TestCase):
    def test_generate_and_compile_glass_palace_film_and_gamedev(self):
        repo_root = Path(__file__).resolve().parent.parent
        gen_script = repo_root / "turboscene" / "benchmarks" / "gen_glass_palace.py"

        with tempfile.TemporaryDirectory() as tmp:
            tmp_p = Path(tmp)
            raw_blend = tmp_p / "mini_palace.blend"
            film_blend = tmp_p / "mini_palace_film.blend"
            glb_out = tmp_p / "mini_palace.glb"
            report_json = tmp_p / "report.json"

            subprocess.run(
                [
                    _BLENDER_BIN,
                    "-b",
                    "--factory-startup",
                    "--python-exit-code",
                    "1",
                    "-P",
                    str(gen_script),
                    "--",
                    "--output",
                    str(raw_blend),
                    "--bays-x",
                    "4",
                    "--bays-y",
                    "4",
                ],
                check=True,
            )
            self.assertTrue(raw_blend.is_file())

            cmd_film = build_blender_subprocess_cmd(
                _BLENDER_BIN,
                str(raw_blend),
                [
                    "--mode",
                    "compile",
                    "--input",
                    str(raw_blend),
                    "--output",
                    str(film_blend),
                    "--profile",
                    "film",
                    "--report",
                    str(report_json),
                ],
            )
            subprocess.run(cmd_film, check=True)
            self.assertTrue(film_blend.is_file())
            self.assertTrue(report_json.is_file())

            cmd_game = build_blender_subprocess_cmd(
                _BLENDER_BIN,
                str(raw_blend),
                [
                    "--mode",
                    "compile",
                    "--input",
                    str(raw_blend),
                    "--output",
                    str(tmp_p / "mini_palace_game.blend"),
                    "--profile",
                    "gamedev",
                    "--export-glb",
                    str(glb_out),
                ],
            )
            subprocess.run(cmd_game, check=True)
            self.assertTrue(glb_out.is_file())

    def test_addon_register_and_gn_collapse_with_clean_mesh(self):
        repo_root = Path(__file__).resolve().parent.parent
        gen_script = repo_root / "turboscene" / "benchmarks" / "gen_glass_palace.py"

        with tempfile.TemporaryDirectory() as tmp:
            tmp_p = Path(tmp)
            raw_blend = tmp_p / "gn_palace.blend"
            gn_blend = tmp_p / "gn_palace_film.blend"
            gn_report = tmp_p / "gn_report.json"

            subprocess.run(
                [
                    _BLENDER_BIN,
                    "-b",
                    "--factory-startup",
                    "--python-exit-code",
                    "1",
                    "-P",
                    str(gen_script),
                    "--",
                    "--output",
                    str(raw_blend),
                    "--bays-x",
                    "8",
                    "--bays-y",
                    "6",
                ],
                check=True,
            )

            cmd_gn = build_blender_subprocess_cmd(
                _BLENDER_BIN,
                str(raw_blend),
                [
                    "--mode",
                    "compile",
                    "--input",
                    str(raw_blend),
                    "--output",
                    str(gn_blend),
                    "--profile",
                    "film",
                    "--geo-nodes-collapse",
                    "--clean-mesh",
                    "--report",
                    str(gn_report),
                ],
            )
            subprocess.run(cmd_gn, check=True)
            self.assertTrue(gn_blend.is_file())
            self.assertTrue(gn_report.is_file())
            rep_data = json.loads(gn_report.read_text(encoding="utf-8"))
            self.assertEqual(rep_data["after"]["unoptimized_glass_materials"], 0)
            self.assertEqual(rep_data["after"]["unoptimized_water_materials"], 0)

            # Verify addon register/unregister cleanly inside Blender 5.3
            probe = (
                "import sys; "
                f"sys.path.insert(0, {str(repo_root)!r}); "
                "import addon; "
                "addon.register(); "
                "import bpy; assert hasattr(bpy.types.Scene, 'turboscene_props'); "
                "addon.unregister()"
            )
            subprocess.run(
                [_BLENDER_BIN, "-b", "--factory-startup", "--python-exit-code", "1", "--python-expr", probe],
                check=True,
            )

    def test_foliage_and_homogeneous_volume_passes_in_blender(self):
        repo_root = Path(__file__).resolve().parent.parent
        gen_script = repo_root / "turboscene" / "benchmarks" / "gen_glass_palace.py"

        with tempfile.TemporaryDirectory() as tmp:
            tmp_p = Path(tmp)
            raw_blend = tmp_p / "conservatory.blend"
            film_blend = tmp_p / "conservatory_film.blend"
            rep_json = tmp_p / "conservatory_report.json"

            subprocess.run(
                [
                    _BLENDER_BIN,
                    "-b",
                    "--factory-startup",
                    "--python-exit-code",
                    "1",
                    "-P",
                    str(gen_script),
                    "--",
                    "--output",
                    str(raw_blend),
                    "--bays-x",
                    "4",
                    "--bays-y",
                    "4",
                    "--with-haze-and-foliage",
                ],
                check=True,
            )

            cmd = build_blender_subprocess_cmd(
                _BLENDER_BIN,
                str(raw_blend),
                [
                    "--mode",
                    "compile",
                    "--input",
                    str(raw_blend),
                    "--output",
                    str(film_blend),
                    "--profile",
                    "film",
                    "--report",
                    str(rep_json),
                ],
            )
            subprocess.run(cmd, check=True)
            rep_data = json.loads(rep_json.read_text(encoding="utf-8"))
            self.assertEqual(rep_data["after"]["unoptimized_glass_materials"], 0)
            self.assertEqual(rep_data["after"]["unoptimized_water_materials"], 0)
            self.assertEqual(rep_data["after"]["unoptimized_foliage_materials"], 0)
            self.assertGreaterEqual(rep_data["before"]["unoptimized_foliage_materials"], 1)

            verify_expr = (
                "import bpy; "
                "assert 'BT_Foliage_Opt' in bpy.data.node_groups; "
                "palm = bpy.data.materials['Palm_Foliage_Mat']; "
                "assert any(n.type == 'GROUP' and n.node_tree.name == 'BT_Foliage_Opt' for n in palm.node_tree.nodes); "
                "haze = bpy.data.materials['Conservatory_Haze']; "
                "assert haze.cycles.volume_sampling == 'EQUIANGULAR'; "
                "assert haze.cycles.volume_step_rate >= 4.0"
            )
            subprocess.run(
                [_BLENDER_BIN, "-b", str(film_blend), "--python-exit-code", "1", "--python-expr", verify_expr],
                check=True,
            )


if __name__ == "__main__":
    unittest.main()
