"""Check the launch commands and the two reproducible sets of example inputs."""

import contextlib
import hashlib
import io
import runpy
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np

from elementti import AppState, FileReadSettings, ProcessingEngine, __version__, build, cli, demo
from elementti.calibration import detect_pixel_size_um_from_file

ROOT = Path(__file__).resolve().parents[1]


class EntryPointTests(unittest.TestCase):
    def test_versions_and_help_without_running_builder(self):
        for path, option, expected in [
            (ROOT / "src/elementti.py", "--version", "Elementti 1.1.1"),
            (ROOT / "tools/build_windows.py", "--help", "build_windows.py"),
            (None, "--version", "Elementti 1.1.1"),
        ]:
            with (
                self.subTest(path=path),
                patch.object(sys, "argv", ["elementti", option]),
                patch.object(sys, "path", sys.path.copy()),
            ):
                with (
                    contextlib.redirect_stdout(io.StringIO()) as out,
                    self.assertRaises(SystemExit) as stopped,
                ):
                    if path is None:
                        runpy.run_module("elementti", run_name="__main__")
                    else:
                        runpy.run_path(str(path), run_name="__main__")
                self.assertEqual(stopped.exception.code, 0)
                self.assertIn(expected, out.getvalue())
        self.assertEqual(__version__, "1.1.1")

    def test_builder_command_is_delegated(self):
        with (
            patch.object(sys, "argv", ["elementti", "--make-exe"]),
            patch.object(build, "make_exe_cli", return_value=9) as call,
        ):
            self.assertEqual(cli.main(), 9)
            call.assert_called_once_with()

    def test_demo_outputs(self):
        with (
            patch.object(sys, "argv", ["elementti", "--check-demo"]),
            contextlib.redirect_stdout(io.StringIO()) as out,
        ):
            self.assertEqual(cli.main(), 0)
        names = [s.strip() for s in out.getvalue().splitlines()[1:]]
        self.assertEqual(len(names), 8)
        self.assertIn("Project.elementti.json", names)
        self.assertIn("Element1_over_Element2.csv", names)

    def test_repeatable_demo(self):
        def hashes(folder, seed):
            paths, _ = demo.create_sample_data_files(str(folder), seed=seed)
            return [hashlib.sha256(Path(p).read_bytes()).digest() for p in paths]

        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            first = hashes(root / "first", 42)
            self.assertEqual(first, hashes(root / "repeat", 42))
            self.assertNotEqual(first, hashes(root / "other", 43))

    def test_published_sample_without_numerical_replacements(self):
        state = AppState()
        for filename, name in [
            ("Chlorine 500x.csv", "Cl"),
            ("Iron 500x.csv", "Fe"),
            ("Gray 500x.csv", "Grey"),
        ]:
            path = str(ROOT / "sample_data" / filename)
            state.selected_file_paths.append(path)
            state.renamed_names_by_path[path] = name
            state.file_processing_settings[path] = FileReadSettings(
                scale_factor="1" if name == "Grey" else "0.01",
                pixel_size_um=detect_pixel_size_um_from_file(path),
            )
        engine = ProcessingEngine(state)
        inputs = engine.load_raw_arrays()
        self.assertEqual(inputs["Cl"].shape, (384, 512))
        self.assertAlmostEqual(engine.get_pixel_size_um_for_input_name("Fe"), 0.487387717)
        ratio = engine.calculate_ratio_array(inputs, "Cl", "Fe")
        share = engine.calculate_formula_array(inputs, "Share", "100*Cl/(Cl+Fe)")
        self.assertEqual(np.isnan(ratio).sum(), 124)
        self.assertEqual(np.isnan(share).sum(), 60)
        self.assertEqual((inputs["Grey"] == 40).sum(), 306)
        self.assertEqual((inputs["Grey"] <= 40).sum(), 31029)
