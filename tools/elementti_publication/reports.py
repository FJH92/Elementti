"""Prepare copies of original Elementti reports without re-creating tables or charts."""

import re
from io import BytesIO
from pathlib import PureWindowsPath
from xml.etree import ElementTree as ET
from zipfile import ZIP_DEFLATED, ZipFile

from .credits import CITATION, DOI, FINGERPRINT, SOFTWARE, Credits, check_text
from .images import credited_image

CORE = "docProps/core.xml"
APP = "docProps/app.xml"
SETTINGS = "xl/worksheets/sheet3.xml"
DC = "{http://purl.org/dc/elements/1.1/}"
EXT = "{http://schemas.openxmlformats.org/officeDocument/2006/extended-properties}"
SHEET = "{http://schemas.openxmlformats.org/spreadsheetml/2006/main}"
COMMON = {"[Content_Types].xml", "_rels/.rels", CORE, APP}
WORD = re.compile(
    r"word/(?:document\.xml|_rels/document\.xml\.rels|styles\.xml|settings\.xml|footer1\.xml|media/figure\d+\.png)"
)
EXCEL = re.compile(
    r"xl/(?:workbook\.xml|_rels/workbook\.xml\.rels|styles\.xml|theme/theme1\.xml|worksheets/(?:_rels/)?sheet[1-4]\.xml(?:\.rels)?|drawings/(?:_rels/)?drawing\d+\.xml(?:\.rels)?|media/image\d+\.png)"
)


def _xml(root):
    return ET.tostring(root, encoding="utf-8", xml_declaration=True)


def _properties(name, root, credits):
    if name == APP:
        app = ET.Element(EXT + "Properties")
        ET.SubElement(app, EXT + "Application").text = "Elementti"
        ET.SubElement(app, EXT + "Company").text = credits.organisation
        return _xml(app)
    if root.findtext(DC + "creator") != "Elementti":
        raise ValueError("Choose an original report created by Elementti.")
    # Keep the original creation and modification times and the original report title.
    for prefix, uri in (
        ("cp", "http://schemas.openxmlformats.org/package/2006/metadata/core-properties"),
        ("dc", DC[1:-1]),
        ("dcterms", "http://purl.org/dc/terms/"),
    ):
        ET.register_namespace(prefix, uri)
    for child in list(root):
        if child.tag.rsplit("}", 1)[-1] not in ("title", "created", "modified", "description"):
            root.remove(child)
    ET.SubElement(root, DC + "creator").text = credits.author
    description = root.find(DC + "description")
    if description is None:
        description = ET.SubElement(root, DC + "description")
    description.text = "\n".join(
        filter(None, [description.text, SOFTWARE, credits.organisation, CITATION])
    )
    return _xml(root)


def _source_cells(root):
    """Replace only the path cell of each recognised source-file row."""
    changes = {}
    for row in root.iter(SHEET + "row"):
        cells = {c.get("r", "").rstrip("0123456789"): c for c in row.findall(SHEET + "c")}
        values = {key: "".join(cell.itertext()) for key, cell in cells.items()}
        if not values.get("A", "").startswith("Source: ") or values.get("B") != "File":
            continue
        name = values.get("C", "")
        location = values.get("D", "")
        if not location:
            continue
        if not name or PureWindowsPath(location).name != name or PureWindowsPath(name).name != name:
            raise ValueError("A workbook source filename does not match its stored path.")
        field = cells["D"].find(f"{SHEET}is/{SHEET}t")
        if field is None or field.text != location:
            raise ValueError("The workbook source path has an unfamiliar layout.")
        field.text = name
        changes[cells["D"].get("r")] = name
    return changes


def _cells(root):
    return {
        cell.get("r"): ("".join(cell.itertext()), cell.get("t"), cell.get("s"))
        for cell in root.iter(SHEET + "c")
    }


def _settings(root, notes):
    expected = _cells(root)
    changes = _source_cells(root)
    for key, value in changes.items():
        expected[key] = (value, *expected[key][1:])
    result = _xml(root)
    if expected != _cells(ET.fromstring(result)):
        raise ValueError("An unexpected workbook cell changed.")
    if changes:
        names = ", ".join(sorted(set(changes.values())))
        notes.append(
            f"Replaced {len(changes)} source paths. Review the retained filenames ({names})."
        )
    else:
        notes.append("No source paths were recognised. Check all file references.")
    return result


def _check_xml(name, root):
    for node in root.iter():
        kind = node.tag.rsplit("}", 1)[-1]
        if kind == "Relationship":
            if node.get("TargetMode") == "External" or ":" in node.get("Target", ""):
                raise ValueError("An Office relationship points outside the report.")
            continue
        if kind == "sheet" and node.get("state", "visible") != "visible":
            raise ValueError("Review hidden worksheets before copying.")
        if kind in ("col", "row") and node.get("hidden") in ("1", "true"):
            raise ValueError("Review hidden rows or columns before copying.")
        # A Word equation uses m:f for a fraction. Only a spreadsheet f holds a formula.
        if node.tag == SHEET + "f" or kind in ("instrText", "delText", "vanish", "webHidden"):
            raise ValueError(
                "Choose the original report without formulas, revisions or hidden text."
            )
        if kind in ("p", "c"):
            check_text("".join(node.itertext()), name)
        if node.text:
            check_text(node.text, name)
        for key, value in node.attrib.items():
            if key not in ("PartName", "Type", "Target", "ContentType"):
                check_text(value, name)


def credited_report(data: bytes, extension: str, credits: Credits, notes: list[str]) -> bytes:
    """Credit a Word report or an explicitly selected workbook and inspect its contents."""
    workbook = extension == ".xlsx"
    allowed = EXCEL if workbook else WORD
    expected = SETTINGS if workbook else "word/document.xml"
    output = BytesIO()
    with ZipFile(BytesIO(data)) as original, ZipFile(output, "w", ZIP_DEFLATED) as result:
        names = original.namelist()
        if len(set(names)) != len(names) or not COMMON.union({expected}).issubset(names):
            raise ValueError("The report does not have the expected Elementti package layout.")
        for name in names:
            if name not in COMMON and not allowed.fullmatch(name):
                raise ValueError(
                    "Additional Office parts require manual review. Use the original export."
                )
            part = original.read(name)
            if name.endswith(".png"):
                part = credited_image(part, ".png", credits)
            else:
                root = ET.fromstring(part)
                if name == expected and DOI not in "".join(root.itertext()):
                    raise ValueError("The report is missing the Elementti citation.")
                if name in (APP, CORE):
                    part = _properties(name, root, credits)
                    root = ET.fromstring(part)
                elif name == SETTINGS:
                    part = _settings(root, notes)
                _check_xml(name, root)
                if FINGERPRINT.search(" ".join(root.itertext())):
                    notes.append(
                        "Source fingerprints remain in the report. Review the source history."
                    )
            result.writestr(name, part)
    notes.append("Review sample and region names, notes, dates and text inside figures.")
    return output.getvalue()
