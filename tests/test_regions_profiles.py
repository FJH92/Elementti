"""Verify geometry and regional statistics with known pixel counts."""

import math
import unittest

import numpy as np
from map_fixtures import MapCase

from elementti import AreaRegion, GrayscaleMaskRule, LowValueRule
from elementti.geometry import (
    area_region_is_complete,
    area_region_mask,
    area_region_outline,
    clamp_area_points,
    ensure_unique_region_colors,
    format_area_points,
    parse_area_points,
    polygon_mask,
    simplify_area_path,
    square_second_corner,
)


class GeometryTests(unittest.TestCase):
    def test_pixel_centres_and_box_boundaries(self):
        for shape, count in (("Square", 9), ("Rectangle", 9), ("Circle", 5), ("Ellipse", 5)):
            with self.subTest(shape=shape):
                region = AreaRegion(shape=shape, points=[[2, 2], [0, 0]])
                self.assertEqual(area_region_mask(region, (4, 4)).sum(), count)
                self.assertGreaterEqual(len(area_region_outline(region)), 4)
        self.assertFalse(
            area_region_is_complete(AreaRegion(shape="Circle", points=[[0, 0], [1, 2]]))
        )
        self.assertFalse(
            area_region_is_complete(AreaRegion(shape="Polygon", points=[[0, 0], [1, 1], [2, 2]]))
        )

    def test_triangle_and_nonzero_winding(self):
        triangle = [[0, 0], [2, 0], [0, 2]]
        expected = [[1, 1, 1], [1, 1, 0], [1, 0, 0]]
        for order in (triangle, triangle[::-1]):
            np.testing.assert_array_equal(polygon_mask(order, (3, 3)), expected)
        loop = [[0, 0], [2, 0], [2, 2], [0, 2]]
        self.assertTrue(polygon_mask(loop * 2, (3, 3)).all())

    def test_simplifying_a_shallow_indent_changes_membership(self):
        points = [[0, 0], [2, 0.2], [4, 0], [4, 4], [0, 4]]
        small = simplify_area_path(points, tolerance=0.1)
        normal = simplify_area_path(points)
        self.assertEqual(small, points)
        self.assertEqual(normal, [[0, 0], [4, 0], [4, 4], [0, 4]])
        self.assertEqual(int(polygon_mask(small, (5, 5)).sum()), 22)
        self.assertEqual(int(polygon_mask(normal, (5, 5)).sum()), 25)
        self.assertEqual(simplify_area_path(points, tolerance=0.1, max_points=4), normal)

    def test_point_entry_rounding_and_constraints(self):
        self.assertEqual(parse_area_points("0,5 1; 2 3"), [[0.5, 1], [2, 3]])
        self.assertEqual(parse_area_points(format_area_points([[0, 1], [2, 3]])), [[0, 1], [2, 3]])
        with self.assertRaises(ValueError):
            parse_area_points("1 2 3")
        self.assertEqual(square_second_corner(1, 1, 6, 3, (4, 5)), (3, 3))
        np.testing.assert_array_equal(
            clamp_area_points([[-1, 0], [9, 9]], (3, 4)), [[0, 0], [3, 2]]
        )
        self.assertEqual(
            simplify_area_path([[0, 0], [0, 0], [2.146, 4], [0, 0]]), [[0, 0], [2.15, 4]]
        )

    def test_distinct_region_colours_are_stable(self):
        regions = [AreaRegion(color="red"), AreaRegion(color="red"), AreaRegion(color="unknown")]
        self.assertTrue(ensure_unique_region_colors(regions))
        self.assertEqual(len({r.color for r in regions}), 3)
        self.assertFalse(ensure_unique_region_colors(regions))


class RegionalTests(MapCase):
    def test_pixel_and_pair_statistics(self):
        r = self.regional_result()["regions"][0]
        self.assertEqual((r["pixels"], r["area_um2"]), (9, 2.25))
        a = r["stats"]["A"]
        self.assertEqual((a["mean"], a["median"], a["min"], a["max"]), (5, 5, 1, 9))
        self.assertAlmostEqual(a["sd"], math.sqrt(7.5))
        ratio = r["stats"]["A / B"]
        self.assertEqual(
            (ratio["pixels_used"], ratio["ratio_pixels_used"], ratio["pixels_undefined"]), (8, 9, 1)
        )
        self.assertEqual(ratio["value"], 45 / 18)
        self.assertAlmostEqual(ratio["mean"], (2 + 3 + 2 + 2.5 + 3 + 7 / 3 + 8 / 3 + 9 / 4) / 8)
        self.assertEqual((ratio["used_area_um2"], ratio["display_area_um2"]), (2, 2.25))
        self.assertIsNone(ratio["value_sd"])

    def test_relative_means_use_the_selected_elements(self):
        self.area.normalize_to_100 = True
        self.area.common_pixels = False
        result = self.regional_result()
        self.assertTrue(result["common_pixels"])
        stats = result["regions"][0]["stats"]
        self.assertAlmostEqual(stats["A"]["value"], 500 / 7)
        self.assertAlmostEqual(stats["A"]["value_sd"], 100 * math.sqrt(7.5) / 7)
        self.assertAlmostEqual(stats["A"]["value"] + stats["B"]["value"], 100)
        self.assertIsNone(stats["Sum"]["normalized"])
        self.assertEqual(stats["Sum"]["value"], 7)
        self.area.selected_output_names = ["A", "Grey"]
        with self.assertRaisesRegex(ValueError, "two selected"):
            self.regional_result()

    def test_common_and_independent_masks(self):
        ms = self.state.masking_and_noise_settings
        ms.enabled = ms.grayscale_enabled = True
        ms.grayscale_rules = [
            GrayscaleMaskRule(source_name="Grey", target_output_name="A", value_a="40")
        ]
        stats = self.regional_result()["regions"][0]["stats"]
        self.assertEqual(stats["B"]["pixels_masked"], 6)
        self.assertEqual(stats["A"]["mean"], 6)
        self.area.common_pixels = False
        stats = self.regional_result()["regions"][0]["stats"]
        self.assertEqual(stats["B"]["pixels_masked"], 0)
        self.assertEqual(stats["A / B"]["pixels_masked"], 6)
        self.assertEqual(stats["Sum"]["pixels_masked"], 6)
        ms.grayscale_rules[0].value_a = "80"
        stats = self.regional_result()["regions"][0]["stats"]
        self.assertIsNone(stats["A"]["mean"])
        self.assertIsNone(stats["A / B"]["ratio_of_means"])
        self.area.exclude_masked = False
        self.assertEqual(self.regional_result()["regions"][0]["stats"]["A"]["mean"], 5)

    def test_single_centre_has_no_sample_deviation(self):
        self.area.regions[0].points = [[0.6, 0.6], [1.4, 1.4]]
        stats = self.regional_result()["regions"][0]["stats"]
        self.assertEqual(stats["A"]["mean"], 5)
        self.assertIsNone(stats["A"]["sd"])

    def test_missing_and_zero_are_distinct(self):
        raw = self.engine.load_raw_arrays()
        raw["A"][1, 1] = np.nan
        result = self.engine.compute_area_analysis(self.engine.prepare_area_arrays(raw), raw)
        entry = result["regions"][0]["stats"]["A / B"]
        self.assertEqual(
            (entry["pixels_empty"], entry["pixels_undefined"], entry["pixels_used"]), (1, 1, 7)
        )
        self.assertEqual(entry["ratio_pixels_used"], 8)

    def test_default_and_modified_basis(self):
        ms = self.state.masking_and_noise_settings
        ms.enabled = ms.low_value_enabled = True
        ms.low_value_by_name = {"B": LowValueRule(True, "1")}
        self.assertEqual(self.regional_result()["regions"][0]["stats"]["B"]["min"], 0)
        self.area.use_processed_values = True
        self.assertEqual(self.regional_result()["regions"][0]["stats"]["B"]["min"], 1)

    def test_detail_keeps_whole_regions(self):
        self.area.regions.append(AreaRegion(name="Corner", points=[[1.6, 1.6], [2, 2]]))
        self.area.detail_bounds = [-0.4, 0.4, -0.4, 0.4]
        result = self.regional_result()
        detail = self.engine.detail_area_result(result)
        self.assertEqual(detail["viewport_bounds"], [-0.5, 1.5, -0.5, 1.5])
        self.assertEqual([r["pixels"] for r in detail["regions"]], [9])
        self.area.detail_region_mode = "Checked regions"
        self.area.detail_region_ids = [self.area.regions[1].region_id]
        checked = self.engine.detail_area_result(result)
        self.assertEqual([r["pixels"] for r in checked["regions"]], [1])
        self.assertEqual(len(result["regions"]), 2)

    def test_invalid_regions(self):
        for region in [
            AreaRegion(name="all", points=[[0, 0], [1, 1]]),
            AreaRegion(name="Invalid", points=[[0, 0], [4, 4]]),
            AreaRegion(name="Tiny", points=[[0.1, 0.1], [0.2, 0.2]]),
            AreaRegion(name="Flat", points=[[0, 0], [2, 0]]),
        ]:
            with self.subTest(region=region.name), self.assertRaises(ValueError):
                self.area.regions = self.area.regions[:1] + [region]
                self.regional_result()


class ProfileTests(MapCase):
    def test_nearest_samples_and_unrounded_distance(self):
        raw = self.engine.load_raw_arrays()
        r = self.engine.extract_line_profile_data(raw, "A", ["A"], 0, 0, 1, 1)
        np.testing.assert_array_equal(r["values_by_name"]["A"], [1, 1, 5])
        np.testing.assert_array_equal(r["x_pixels"], [0, 0.5, 1])
        np.testing.assert_allclose(r["distance_axis"], [0, 250 * math.sqrt(2), 500 * math.sqrt(2)])
        self.assertEqual(r["distance_axis_unit"], "nm")
        clipped = self.engine.extract_line_profile_data(raw, "A", ["A"], -1, 0, 3, 0)
        np.testing.assert_array_equal(clipped["values_by_name"]["A"], [1, 1, 2, 3, 3])
        self.assertEqual(clipped["distance_pixels"][-1], 4)

    def test_axis_units_and_scale_limits(self):
        for calibration, unit, end in [
            (None, "pixels", 2),
            (0.1, "nm", 200),
            (0.5, "µm", 1),
            (500, "mm", 1),
        ]:
            axis, label, _, _ = self.engine.choose_line_profile_distance_axis(
                np.array([0, 2]), calibration
            )
            self.assertEqual((label, axis[-1]), (unit, end))
        bar = self.state.scale_bar_settings
        self.assertIsNone(self.engine.get_scale_bar_draw_info((100, 100), 0.5))
        bar.enabled = True
        for length in (5, 25):
            bar.length_um = str(length)
            self.assertEqual(
                self.engine.get_scale_bar_draw_info((100, 100), 0.5)["length_px"], 2 * length
            )
        for length in ("4.99", "25.01", "0"):
            bar.length_um = length
            with self.assertRaises(ValueError):
                self.engine.get_scale_bar_draw_info((100, 100), 0.5)
        bar.length_um = ""
        self.assertEqual(self.engine.get_scale_bar_draw_info((100, 100), 0.5)["length_px"], 20)

    def test_conflicting_calibrations(self):
        self.state.file_processing_settings[str(self.files["B"])].pixel_size_um = "1"
        for name in ("Sum", "A / B"):
            with self.assertRaises(ValueError):
                self.engine.get_pixel_size_um_for_output(name)
        with self.assertRaises(ValueError):
            self.regional_result()
        raw = self.engine.load_raw_arrays()
        line = self.engine.extract_line_profile_data(raw, "A", ["A", "B"], 0, 0, 2, 0)
        self.assertEqual(line["pixel_size_um_per_pixel"], 0.5)

    def test_normalisation_and_invalid_endpoints(self):
        norm = self.engine.normalize_line_profile_values
        np.testing.assert_array_equal(norm([1, 2, 3, np.nan], "Normalize 0-1"), [0, 0.5, 1, np.nan])
        np.testing.assert_array_equal(norm([4, 4], "Normalize 0-1"), [0, 0])
        np.testing.assert_array_equal(norm([-1, 0], "Normalize by maximum"), [-1, 0])
        np.testing.assert_array_equal(norm([2, 4], "Normalize by maximum"), [0.5, 1])
        np.testing.assert_array_equal(norm([np.nan], "Normalize 0-1"), [np.nan])
        for names, end in (([], 1), (["missing"], 1), (["A"], 0)):
            with self.assertRaises(ValueError):
                self.engine.extract_line_profile_data(
                    self.engine.load_raw_arrays(), "A", names, 0, 0, end, 0
                )
