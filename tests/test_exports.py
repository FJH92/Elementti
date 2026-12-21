"""Inspect the values, image layers and internal files written by the exporters."""

import csv
from pathlib import Path
from xml.etree import ElementTree
from zipfile import ZipFile

import numpy as np
from map_fixtures import MapCase
from matplotlib.figure import Figure
from openpyxl import load_workbook
from PIL import Image

from elementti import OutputDisplaySettings
from elementti.colours import get_continuous_colormap
from elementti.legends import add_inside_top_legend_only, add_outside_right_legend
from elementti.metadata import APP_CITATION_TEXT, APP_VERSION
from elementti.reports.csv import area_csv_cell
from elementti.ticks import build_endpoint_aware_tick_labels, dedupe_sorted_floats


class MapFigureTests(MapCase):
    def test_bin_edges_and_clipping(self):
        values = np.array([[-1.0, 0.0, 0.99], [1.0, 1.5, 2.0], [2.5, 3.0, 4.0]])
        settings = OutputDisplaySettings(
            mode="Manual bins", bins="0,1,2,3", bin_colors="red,green,blue"
        )
        ax = Figure().subplots()
        self.engine.plot_output_map_axis(ax, values, "A", settings, show_colorbar=False)
        image = ax.images[0]
        np.testing.assert_array_equal(image.norm(values), [[0, 0, 0], [1, 1, 2], [2, 2, 2]])
        self.assertEqual(image.get_interpolation(), "nearest")

    def test_display_mask_is_separate_from_the_source_array(self):
        ax = Figure().subplots()
        values = np.arange(9, dtype=float).reshape((3, 3))
        mask = values < 2
        settings = OutputDisplaySettings(display_min="3", display_max="7")
        self.engine.plot_output_map_axis(ax, values, "A", settings, mask_layers=[(mask, "red")])
        self.assertEqual(ax.images[0].get_clim(), (3, 7))
        np.testing.assert_array_equal(np.ma.getmaskarray(ax.images[0].get_array()), mask)
        np.testing.assert_array_equal(values, np.arange(9).reshape(3, 3))
        self.assertEqual(len(ax.figure.axes), 2)

    def test_ticks_and_legend_entries(self):
        self.assertEqual(dedupe_sorted_floats([0, 1, 1, 2]), [0, 1, 2])
        ticks, labels = build_endpoint_aware_tick_labels(
            [-1, 1, 2, 3, 5], 0, 4, lower_label="low", upper_label="high"
        )
        self.assertEqual((ticks[0], ticks[-1], labels[0], labels[-1]), (0, 4, "low", "high"))
        self.assertEqual(build_endpoint_aware_tick_labels([0], 1, 1), ([], []))
        ax = Figure().subplots()
        (line,) = ax.plot([0, 1], [0, 2])
        for legend in (add_inside_top_legend_only, add_outside_right_legend):
            legend(ax, [line, line, line], ["A", "", "_private"])
            self.assertEqual([x.get_text() for x in ax.get_legend().get_texts()], ["A"])
        self.assertEqual(get_continuous_colormap("viridis").name, "viridis")
        self.assertGreater(
            get_continuous_colormap("red")(1.0)[0], get_continuous_colormap("red")(0.0)[0]
        )

    def test_raster_formats(self):
        data = self.engine.load_raw_arrays()["A"]
        for extension, kind in [("png", "PNG"), ("jpg", "JPEG"), ("tif", "TIFF")]:
            path = self.root / ("image." + extension)
            self.engine.save_map_figure(data, "A", OutputDisplaySettings(), str(path), dpi=45)
            with Image.open(path) as image:
                self.assertEqual(image.format, kind)
                self.assertGreater(min(image.size), 30)
                image.verify()


class ReportTests(MapCase):
    def test_display_precision_and_unit_rows(self):
        report = self.root / "map.csv"
        self.engine.save_display_csv(np.array([[1 / 3, 1 / 7]]), "A", report, pixel_size=0.5)
        with report.open(encoding="utf-8-sig", newline="") as stream:
            rows = list(csv.reader(stream))
        self.assertEqual(
            rows[1:5],
            [
                ["Number X Pixels", "2"],
                ["Number Y Pixels", "1"],
                ["Pixel Size", "0.5 um"],
                ["Data Type", "AT%"],
            ],
        )
        self.assertEqual(rows[6], ["0.333333333333", "0.142857142857"])

    def test_line_csv_keeps_original_samples_alongside_normalised_values(self):
        line = self.engine.extract_line_profile_data(
            self.engine.load_raw_arrays(), "A", ["A"], 0, 0, 2, 0, "Normalize 0-1"
        )
        path = self.root / "line.csv"
        self.engine.save_line_profile_csv(line, path)
        with path.open(encoding="utf-8", newline="") as stream:
            rows = list(csv.reader(stream))
        self.assertEqual(
            rows[-4],
            ["distance_pixels", "distance_um", "x_pixels", "y_pixels", "A_plotted", "A_raw"],
        )
        self.assertEqual(list(map(float, rows[-2])), [1, 0.5, 1, 0, 0.5, 2])

    def test_region_csv_and_worksheet_contents(self):
        result = self.regional_result()
        path = self.root / "areas.csv"
        self.engine.save_area_analysis_csv(result, path)
        with path.open(encoding="utf-8-sig", newline="") as stream:
            rows = list(csv.DictReader(stream))
        self.assertEqual([r["output"] for r in rows], self.area.selected_output_names)
        self.assertEqual(float(rows[2]["display_value"]), 2.5)
        self.assertEqual(rows[2]["display_kind"], "ratio of means")
        self.assertEqual(area_csv_cell("=123"), "'=123")
        self.assertEqual(area_csv_cell(None), "")
        self.assertEqual(area_csv_cell(-1), -1)
        path = self.root / "regions.xlsx"
        self.engine.save_area_analysis_excel(result, str(path))
        workbook = load_workbook(path, read_only=True, data_only=True)
        try:
            self.assertEqual(
                workbook.sheetnames[:3],
                ["Region comparison", "Detailed statistics", "Analysis settings"],
            )
            cells = [
                v for row in workbook["Detailed statistics"].values for v in row if v is not None
            ]
            self.assertIn("A / B", cells)
            self.assertIn(2.5, cells)
        finally:
            workbook.close()

    def test_word_document_and_embedded_images(self):
        self.state.save_png = False
        self.area.enabled = True
        lp = self.state.line_profile_settings
        lp.enabled = True
        lp.base_output_name = "A"
        lp.selected_output_names = ["A", "A / B"]
        lp.start_x, lp.start_y, lp.end_x, lp.end_y = 0, 0, 2, 2
        self.engine.compute_output_stats()
        project, report = self.engine.generate_outputs()
        self.assertTrue(Path(project).is_file())
        with ZipFile(report) as doc:
            self.assertIsNone(doc.testzip())
            xml = ElementTree.fromstring(doc.read("word/document.xml"))
            text = "".join(xml.itertext())
            self.assertIn("10.1016/j.softx.2026.102826", text)
            self.assertIn("A / B", text)
            self.assertIn("All", text)
            self.assertTrue(any(f.startswith("word/media/") for f in doc.namelist()))
        summary = self.engine.build_summary_dict()
        self.assertEqual(summary["app_version"], APP_VERSION)
        self.assertEqual(summary["citation"], APP_CITATION_TEXT)
        self.assertIn("A", self.engine.build_methods_text())
