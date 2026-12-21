"""Exercise the shared calculation and export routines on small synthetic maps."""

import tempfile
import unittest
from pathlib import Path

import numpy as np

from elementti import (
    AppState,
    ConditionalReplacementRule,
    FileReadSettings,
    FormulaOutput,
    GrayscaleMaskRule,
    LowValueRule,
    OutputDisplaySettings,
    ProcessingEngine,
)
from elementti.calibration import parse_pixel_size_text_to_um
from elementti.figures import align_map_chart
from elementti.grids import area_spatial_grid
from elementti.inspection import inspect_import_file
from elementti.masking import threshold_mask
from elementti.readers import padded_csv_rows
from elementti.reports.word import run_record
from elementti.sources import declared_source_type
from elementti.units import area_data_type


class NumericalTests(unittest.TestCase):
    def test_inclusive_and_exclusive_bounds(self):
        values = np.array([np.nan, -np.inf, -1, 0, 1, 2, 3, np.inf])
        for condition, expected in {
            "below": [2, 3],
            "above": [3, 4, 5, 6],
            "between": [3, 4, 5],
            "outside": [2, 6],
        }.items():
            with self.subTest(condition=condition):
                limits = (2, 0) if condition in ("between", "outside") else (0,)
                mask = threshold_mask(values, condition, *limits)
                self.assertEqual(np.flatnonzero(mask).tolist(), expected)

    def test_inactive_and_targeted_masks(self):
        state = AppState()
        engine = ProcessingEngine(state)
        raw = {"Grey": np.array([[0, 1, 2, 3]])}
        rules = state.masking_and_noise_settings
        rules.grayscale_rules = [
            GrayscaleMaskRule(source_name="Grey", value_a="1", color="red"),
            GrayscaleMaskRule(
                source_name="Grey",
                target_output_name="A",
                condition="above",
                value_a="2",
                color="blue",
            ),
        ]
        self.assertIsNone(engine.build_combined_grayscale_mask(raw, "A"))
        self.assertEqual(engine.build_grayscale_mask_layers(raw, "A"), [])
        rules.enabled = rules.grayscale_enabled = True
        layers = engine.build_grayscale_mask_layers(raw, "A")
        self.assertEqual([colour for mask, colour in layers], ["red", "blue"])
        np.testing.assert_array_equal(
            engine.build_combined_grayscale_mask(raw, "A"), [[1, 1, 1, 1]]
        )
        np.testing.assert_array_equal(
            engine.build_combined_grayscale_mask(raw, "B"), [[1, 1, 0, 0]]
        )

    def test_zero_denominators_and_shape_errors(self):
        engine = ProcessingEngine(AppState())
        data = {"A": np.array([[0.0, 2.0, 4.0, np.nan]]), "B": np.array([[0.0, 0.0, 2.0, 4.0]])}
        np.testing.assert_array_equal(
            engine.calculate_ratio_array(data, "A", "B"), [[np.nan, np.nan, 2.0, np.nan]]
        )
        with self.assertRaisesRegex(ValueError, "denominator 'C' was not loaded"):
            engine.calculate_ratio_array(data, "A", "C")
        data["B"] = np.ones((2, 2))
        with self.assertRaisesRegex(ValueError, "different shapes"):
            engine.calculate_ratio_array(data, "A", "B")

    def test_plain_and_calibrated_numbers(self):
        for text in ("0.5", "0,5", "500 nm", "0.5 µm/pixel", "0.0005 mm"):
            with self.subTest(text=text):
                self.assertAlmostEqual(parse_pixel_size_text_to_um(text), 0.5)
        with self.assertRaisesRegex(ValueError, "positive number"):
            parse_pixel_size_text_to_um("unknown")

    def test_combined_panel_preserves_the_requested_width(self):
        from matplotlib.figure import Figure

        for keep in (False, True):
            fig = Figure()
            image = fig.add_axes([0.1, 0.2, 0.3, 0.5])
            chart = fig.add_axes([0.55, 0.1, 0.4, 0.7])
            chart._elementti_right_axis = chart.twinx()
            colour = fig.add_axes([0.03, 0.1, 0.025, 0.5])
            align_map_chart(fig, image, chart, colour, keep_chart_width=keep)
            expected = [0.55, 0.2, 0.4 if keep else 0.3, 0.5]
            np.testing.assert_allclose(chart.get_position().bounds, expected)
            np.testing.assert_allclose(chart._elementti_right_axis.get_position().bounds, expected)


class SyntheticProject(unittest.TestCase):
    def setUp(self):
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.root = Path(directory.name)
        state = AppState()
        for name, matrix in [("A", "1,2\n3,4"), ("B", "0,1\n2,3"), ("Grey", "40,100\n200,30")]:
            file = self.root / (name + ".csv")
            file.write_text("Data Type,AT%\n" + matrix + "\n", encoding="utf-8")
            key = str(file)
            state.selected_file_paths.append(key)
            state.renamed_names_by_path[key] = name
            state.file_processing_settings[key] = FileReadSettings(
                manual_rows="1", scale_factor="1", pixel_size_um="1"
            )
        state.selected_maps = ["A", "B"]
        state.selected_ratios = [("A", "B")]
        state.selected_formulas = [FormulaOutput("share", "100*A/(A+B)")]
        state.display_settings = {n: OutputDisplaySettings() for n in state.get_output_names()}
        self.folder = self.root / "output"
        state.output_folder = str(self.folder)
        state.save_png = state.save_word = False
        self.state = state
        self.engine = ProcessingEngine(state)

    def test_import_identity_and_rectangular_grid(self):
        key = self.state.selected_file_paths[0]
        self.assertEqual(area_data_type(key), declared_source_type(Path(key).read_bytes()))
        self.assertEqual(area_data_type(key), "AT%")
        settings = self.state.file_processing_settings[key]
        cells = self.engine.read_csv_cells(key)
        self.assertEqual(
            area_spatial_grid(key, settings, (2, 2)),
            area_spatial_grid(key, settings, (2, 2), cells),
        )
        self.assertEqual(padded_csv_rows(b"1,2\n3\n"), ([["1", "2"], ["3", ""]], 2))
        self.assertEqual(padded_csv_rows(b""), ([], 0))

    def test_dimension_issues_are_retained(self):
        file = self.root / "dimensions.csv"
        file.write_text("Columns,unknown\nRows,0\n1,2\n3,4\n", encoding="utf-8")
        info = inspect_import_file(str(file), self.state)
        self.assertIn("Invalid declared dimension: columns", info["issues"])
        self.assertIn("Invalid declared dimension: rows", info["issues"])

    def test_report_and_processing_use_sequential_rules(self):
        rules = self.state.masking_and_noise_settings
        rules.enabled = rules.conditional_enabled = rules.low_value_enabled = True
        rules.low_value_by_name = {"B": LowValueRule(True, "1")}
        rules.conditional_rules = [
            ConditionalReplacementRule(
                condition_source_name="B",
                condition_operator="between",
                value_a="2",
                value_b="1",
                target_name="A",
                replacement_value="5",
            ),
            ConditionalReplacementRule(
                condition_source_name="A",
                condition_operator="above",
                value_a="5",
                target_name="B",
                replacement_value="6",
            ),
        ]
        report = run_record(self.engine)
        self.assertEqual(report["low"]["B"], (2, 1.0, 4))
        self.assertEqual([count for rule, count, total in report["conditional"]], [3, 3])
        np.testing.assert_array_equal(report["working"]["A"], [[5, 5], [5, 4]])
        np.testing.assert_array_equal(report["working"]["B"], [[6, 6], [6, 3]])
        np.testing.assert_array_equal(report["raw"]["B"], [[0, 1], [2, 3]])

    def test_export_order_names_counts_and_collisions(self):
        self.folder.mkdir()
        original = self.folder / "A.csv"
        original.write_bytes(b"existing")
        events = []
        self.engine.generate_outputs(progress=lambda *args: events.append(args))
        self.assertEqual(
            [e[2] for e in events],
            [
                "Map A",
                "Map B",
                "Ratio A / B",
                "Formula share",
                "Project file",
                "Finished",
            ],
        )
        self.assertEqual([(a, b) for a, b, _ in events], [(n, 5) for n in range(6)])
        self.assertEqual(original.read_bytes(), b"existing")
        self.assertEqual((self.folder / "A_2.csv").read_text(), "1,2\n3,4\n")
        self.assertEqual((self.folder / "A_over_B.csv").read_text(), "nan,2\n1.5,1.33333333\n")
        self.assertEqual((self.folder / "share.csv").read_text(), "100,66.6666667\n60,57.1428571\n")

    def test_fully_masked_values_and_csv_precision(self):
        rules = self.state.masking_and_noise_settings
        rules.enabled = rules.grayscale_enabled = True
        rules.grayscale_rules = [GrayscaleMaskRule(source_name="Grey", value_a="200")]
        results = self.engine.compute_output_stats()
        self.assertTrue(all(v == (None, None) for v in results.values()))
        self.engine.generate_outputs()
        self.assertEqual((self.folder / "A.csv").read_text(), "1,2\n3,4\n")
        raw = self.engine.load_raw_arrays()
        path = self.root / "display.csv"
        self.engine.save_display_csv(
            raw["A"], "A", path, self.engine.build_grayscale_mask_layers(raw, "A"), 1
        )
        self.assertTrue(np.isnan(np.loadtxt(path, skiprows=6, delimiter=",")).all())


if __name__ == "__main__":
    unittest.main()
