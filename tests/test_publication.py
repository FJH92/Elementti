"""Check the optional publication copies independently of the original exports."""

import sys
from contextlib import redirect_stderr, redirect_stdout
from hashlib import sha256
from io import BytesIO, StringIO
from pathlib import Path
from unittest.mock import patch
from xml.etree import ElementTree as ET
from zipfile import ZipFile

from map_fixtures import MapCase
from openpyxl import load_workbook
from PIL import Image

with patch.object(sys, "path", [str(Path(__file__).resolve().parents[1] / "tools"), *sys.path]):
    from prepare_publication import Credits, main, prepare

DOI = "10.1016/j.softx.2026.102826"
CREDIT = Credits("Example Author", "Å & B")


class TestPublication(MapCase):
    def setUp(self):
        super().setUp()
        self.output = self.root / "review"

    def test_csv_companion_and_check_mode(self):
        source = self.root / "line.csv"
        data = b"\xef\xbb\xbfX,Y\r\n1,0.250\r\n2,\r\n"
        source.write_bytes(data)
        args = ["--author", CREDIT.author, "--organisation", CREDIT.organisation, str(source)]
        before = set(self.root.iterdir())
        console = StringIO()
        with redirect_stdout(console):
            self.assertEqual(main(["--check", *args]), 0)
            self.assertEqual(set(self.root.iterdir()), before)
            self.assertEqual(main(["--output", str(self.output), *args]), 0)
        self.assertIn("No files written", console.getvalue())
        self.assertEqual(source.read_bytes(), data)
        self.assertEqual((self.output / source.name).read_bytes(), data)
        text = (self.output / "line.csv.citation.txt").read_text(encoding="utf-8")
        for value in (
            source.name,
            sha256(data).hexdigest(),
            "Elementti 1.1.1",
            CREDIT.author,
            CREDIT.organisation,
            DOI,
        ):
            self.assertIn(value, text)
        self.assertNotIn(str(self.root), text)
        self.assertEqual(len(list(self.output.iterdir())), 2)

    def test_project_rejected_even_in_a_mixed_selection(self):
        project = self.save_small_project()
        data = project.read_bytes()
        before = set(self.root.iterdir())
        with redirect_stderr(StringIO()) as errors:
            code = main(
                [
                    "--output",
                    str(self.output),
                    "--author",
                    "A",
                    "--organisation",
                    "B",
                    str(self.files["A"]),
                    str(project),
                ]
            )
        self.assertEqual(code, 2)
        self.assertIn("private", errors.getvalue())
        self.assertEqual(project.read_bytes(), data)
        self.assertEqual(set(self.root.iterdir()), before)

    def test_no_folder_import_duplicate_names_or_overwrite(self):
        a = self.files["A"]
        other = self.root / "other"
        other.mkdir()
        b = other / a.name
        b.write_bytes(b"keep")
        for files, dest in (
            ([], self.output),
            ([other], self.output),
            ([a, b], self.output),
            ([a], other),
            ([a], self.output / "missing"),
        ):
            with self.subTest(files=files, dest=dest), self.assertRaises(ValueError):
                prepare(files, dest, CREDIT)
        self.assertEqual(b.read_bytes(), b"keep")
        self.assertFalse(self.output.exists())

    def test_sensitive_text_stops_preparation(self):
        for text in (
            "name@example.org",
            r"C:\local\test.csv",
            "/home/name/x.csv",
            r"\\host\data\file.csv",
        ):
            with self.subTest(text=text):
                self.files["B"].write_text('Sample,"' + text + '"\n', encoding="utf-8")
                with self.assertRaises(ValueError):
                    prepare([self.files["B"]], self.output, CREDIT)
                with self.assertRaises(ValueError):
                    Credits("A", text)
        self.assertFalse(self.output.exists())

    def check_picture(self, original, copy):
        with Image.open(BytesIO(original)) as a, Image.open(BytesIO(copy)) as b:
            self.assertEqual((a.format, a.size, a.mode), (b.format, b.size, b.mode))
            self.assertEqual(a.tobytes(), b.tobytes())
            self.assertEqual(a.info.get("dpi"), b.info.get("dpi"))
            if b.format == "PNG":
                self.assertEqual(b.info["Author"], CREDIT.author)
                xmp = b.info["XML:com.adobe.xmp"]
            elif b.format == "TIFF":
                xmp = b.tag_v2[700]
            else:
                xmp = b.info["xmp"]
                self.assertEqual(
                    original[original.index(b"\xff\xda") :], copy[copy.index(b"\xff\xda") :]
                )
            text = "".join(ET.fromstring(xmp).itertext())
            for value in ("Elementti 1.1.1", CREDIT.author, CREDIT.organisation, DOI):
                self.assertIn(value, text)

    def test_map_pixels_resolution_and_unicode_credits(self):
        for ext, mode in ((".png", "RGBA"), (".jpg", "RGB"), (".tiff", "L")):
            with self.subTest(ext=ext):
                path = self.root / ("map" + ext)
                image = Image.new(mode, (5, 7), 128)
                image.putpixel((2, 3), 245)
                image.save(path, dpi=(200, 300))
                original = path.read_bytes()
                dest = self.root / ext[1:]
                prepare([path], dest, CREDIT)
                self.assertEqual(path.read_bytes(), original)
                self.check_picture(original, (dest / path.name).read_bytes())

    def test_reject_multiframe_and_rotated_images(self):
        image = Image.new("RGB", (2, 3))
        path = self.root / "map.tif"
        image.save(path, save_all=True, append_images=[image])
        with self.assertRaises(ValueError):
            prepare([path], self.output, CREDIT)
        path = self.root / "map.jpg"
        tags = Image.Exif()
        tags[274] = 6
        image.save(path, exif=tags)
        with self.assertRaises(ValueError):
            prepare([path], self.output, CREDIT)
        self.assertFalse(self.output.exists())

    def check_report(self, path):
        original = path.read_bytes()
        notes = prepare([path], self.output, CREDIT)
        self.assertEqual(original, path.read_bytes())
        dest = self.output / path.name
        with ZipFile(path) as a, ZipFile(dest) as b:
            self.assertEqual(a.namelist(), b.namelist())
            self.assertIsNone(b.testzip())
            self.assertTrue(any(name.endswith(".png") for name in b.namelist()))
            for name in b.namelist():
                part = b.read(name)
                if name.endswith(".png"):
                    self.check_picture(a.read(name), part)
                elif name == "docProps/core.xml":
                    text = "".join(ET.fromstring(part).itertext())
                    for value in (CREDIT.author, CREDIT.organisation, DOI):
                        self.assertIn(value, text)
                elif name == "docProps/app.xml":
                    text = "".join(ET.fromstring(part).itertext())
                    self.assertIn("Elementti", text)
                    self.assertIn(CREDIT.organisation, text)
                elif name != "xl/worksheets/sheet3.xml":
                    self.assertEqual(a.read(name), part)
        return dest, " ".join(notes)

    def test_only_the_three_source_locations_change_in_the_workbook(self):
        path = self.root / "areas.xlsx"
        self.engine.save_area_analysis_excel(self.regional_result(), str(path))
        dest, review = self.check_report(path)

        def values(file):
            book = load_workbook(file, read_only=True)
            try:
                return {sheet.title: [list(row) for row in sheet.values] for sheet in book}
            finally:
                book.close()

        expected = values(path)
        count = 0
        for row in expected["Analysis settings"]:
            if str(row[0]).startswith("Source: ") and row[1] == "File":
                self.assertEqual(Path(row[3]).name, row[2])
                self.assertIn(row[2], review)
                row[3] = row[2]
                count += 1
        self.assertEqual(count, 3)
        self.assertEqual(expected, values(dest))

    def test_unexpected_path_in_a_region_stops_the_workbook_copy(self):
        self.area.regions[0].name = r"C:\private\region"
        path = self.root / "areas.xlsx"
        self.engine.save_area_analysis_excel(self.regional_result(), str(path))
        with self.assertRaisesRegex(ValueError, "local path"):
            prepare([path], self.output, CREDIT)
        self.assertFalse(self.output.exists())

    def test_word_body_equations_tables_and_figures(self):
        self.state.save_png = False
        self.area.enabled = True
        self.engine.compute_output_stats()
        project, report = self.engine.generate_outputs()
        self.check_report(Path(report))
        self.assertFalse((self.output / Path(project).name).exists())
