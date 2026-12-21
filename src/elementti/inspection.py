"""Inspect file headers, input grids and possible acquisition groups."""

import copy
import csv
import hashlib
import io
import os
import re
import unicodedata

import numpy as np

from elementti.calibration import parse_pixel_size_text_to_um
from elementti.numbers import format_detected_float
from elementti.settings import is_grayscale_name
from elementti.sources import bind_source_bytes, fingerprint_source_file, read_stable_bytes


def inspect_import_file(path, state):
    """Inspect one input and record proposed settings and any detected issues."""
    raw = read_stable_bytes(
        path,
        ValueError("The file changed during inspection. Inspect it again after writing finishes."),
    )
    # Checking a proposal must not accept a new baseline or alter cached analysis values.
    checked = copy.deepcopy(state)
    bind_source_bytes(checked, path, raw)
    text = raw.decode("utf-8-sig", errors="replace").replace("\ufffd", " ").replace("\xa0", " ")
    rows = [[cell.strip() for cell in row] for row in csv.reader(io.StringIO(text))]
    metadata = {}

    def numeric(cell):
        try:
            float(cell)
            return bool(cell.strip())
        except (ValueError, TypeError):
            return False

    start = None
    offset = 0
    for index, row in enumerate(rows):
        if row and all(numeric(cell) for cell in row):
            start = index
            break
        if len(row) >= 3 and not numeric(row[0]) and all(numeric(cell) for cell in row[1:]):
            # A label column is only accepted later if every data row has it.
            start, offset = index, 1
            break
        if len(row) >= 2:
            metadata[re.sub(r"\s+", " ", row[0].lower().strip())] = " ".join(row[1:]).strip()
    info = dict(
        path=path,
        metadata=metadata,
        shape=None,
        header=None,
        columns=None,
        scale=None,
        pixel=None,
        issues=[],
        sha256=hashlib.sha256(raw).hexdigest(),
        size_bytes=len(raw),
    )

    def dimension(keys):
        for key in keys:
            if key not in metadata:
                continue
            try:
                value = int(metadata[key])
            except ValueError:
                value = None
            if value is not None and value > 0:
                return value
            info["issues"].append("Invalid declared dimension: " + key)
        return None

    nx = dimension(("number x pixels", "columns", "width"))
    ny = dimension(("number y pixels", "rows", "height"))
    if start is not None:
        data = rows[start:]
        width = len(data[0])
        if not offset and nx is not None and width == nx + 1:
            # A numeric index column is accepted only with declared dimensions and a full sequence.
            indices = [row[0] for row in data if len(row) == width]
            if len(indices) == len(data) and all(numeric(v) for v in indices):
                values = [float(v) for v in indices]
                if values == list(range(len(data))) or values == list(range(1, len(data) + 1)):
                    offset = 1
        valid = all(
            len(row) == width and all(numeric(cell) for cell in row[offset:]) for row in data
        )
        if offset and nx is None:
            valid = valid and all(not numeric(row[0]) for row in data)
        shape = (len(data), width - offset)
        if (
            valid
            and shape[1] > 0
            and (nx is None or shape[1] == nx)
            and (ny is None or shape[0] == ny)
        ):
            info.update(shape=shape, header=start, columns=offset)
        else:
            info["issues"].append(
                "No verified rectangular grid: check dimensions, blank cells, labels, or footer rows manually."
            )
    else:
        info["issues"].append("No numeric map grid recognized; retain manual row/column settings.")
    declared = metadata.get("data type", "")
    kind = re.sub(r"\s+", "", declared.lower()).replace("×", "x").replace("*", "x")
    match = re.fullmatch(
        r"(?:at%|wt%|atomic%|weight%|atomicpercent|weightpercent)(?:x([0-9]+(?:\.[0-9]+)?))?", kind
    )
    if match:
        multiplier = float(match.group(1) or "1")
        if multiplier > 0:
            info["scale"] = format_detected_float(1.0 / multiplier)
    elif kind in ("video", "counts", "count", "intensity", "rawcounts", "netcounts"):
        info["scale"] = "1"
    if info["scale"] is None:
        info["issues"].append(
            "Scale factor unknown: data type does not explicitly state a supported unit/multiplier."
        )
    pixel_values = []
    for key, value in metadata.items():
        if re.fullmatch(r"pixel\s*(?:size|width|height)(?:\s*\([^)]*\)|\s*\[[^]]*\])?", key):
            # Units must be explicit; a bare number is not sufficient for a suggestion.
            combined = key + " " + value
            unit = re.search(r"(?<![A-Za-z])(nm|um|µm|μm|mm|cm|m)(?![A-Za-z])", combined, re.I)
            number = re.search(r"[-+]?\d+(?:\.\d+)?(?:[eE][-+]?\d+)?", value)
            if unit and number:
                try:
                    pixel = parse_pixel_size_text_to_um(
                        number.group() + " " + unit.group(), "Detected pixel size"
                    )
                    if np.isfinite(pixel) and pixel > 0:
                        pixel_values.append(pixel)
                except ValueError:
                    pass
    if pixel_values and all(
        np.isclose(pixel_values[0], p, rtol=1e-6, atol=0) for p in pixel_values
    ):
        info["pixel"] = format_detected_float(pixel_values[0])
    else:
        info["issues"].append(
            "Pixel size needs review: missing units, missing value, or conflicting X/Y calibration."
        )
    return info


def inspect_import_files(paths, state):
    """Inspect each path and keep an issue record for files that cannot be read."""
    result = []
    for path in paths:
        try:
            result.append(inspect_import_file(path, state))
        except (OSError, ValueError, csv.Error) as error:
            result.append(
                dict(
                    path=path,
                    error=str(error),
                    issues=[str(error)],
                    metadata={},
                    shape=None,
                    header=None,
                    columns=None,
                    scale=None,
                    pixel=None,
                )
            )
    return result


def verify_suggestion_sources(infos):
    """Reject suggestions if the inspected input bytes have changed."""
    for info in infos:
        current = fingerprint_source_file(info["path"])
        if current["sha256"] != info.get("sha256") or current["size_bytes"] != info.get(
            "size_bytes"
        ):
            raise ValueError(
                "A source changed while suggestions were open. Close this window and review the source files."
            )


def propose_acquisition_groups(infos):
    """Group possible acquisitions using the available file and grid information."""
    groups = {}
    for info in infos:
        meta = info["metadata"]
        path = info["path"]
        stem = unicodedata.normalize("NFKC", os.path.splitext(os.path.basename(path))[0])
        label = unicodedata.normalize("NFKC", meta.get("image name", "")).strip()
        if meta.get("data type", "").strip().lower() == "video":
            reference_suffix = re.search(
                r"(?:^|[_ -])(Grey|Gray|Greyscale|Grayscale|BSE|SE)$", stem, re.I
            )
            if reference_suffix:
                label = reference_suffix.group(1)
        acquisition = next(
            (meta[k] for k in ("acquisition id", "scan id", "map id") if meta.get(k)), ""
        )
        basis = "Acquisition identifier in metadata"
        if not acquisition:
            # Remove only the exact channel label supplied by the file itself.
            prefix = stem
            if label and stem.lower().endswith(label.lower()):
                prefix = stem[: -len(label)].rstrip(" _-")
                prefix = re.sub(
                    r"(?:[_ -](?:AtomicPct|WeightPct|Counts|Intensity|Video))+$",
                    "",
                    prefix,
                    flags=re.I,
                )
            if label and prefix != stem and prefix:
                acquisition = prefix
                basis = "Shared filename prefix; verify acquisition"
            else:
                acquisition = stem
                basis = "Uncertain: no shared acquisition identifier recognized"
        group_key = (
            os.path.normcase(os.path.abspath(os.path.dirname(path))),
            acquisition.casefold(),
        )
        group = groups.setdefault(
            group_key, dict(name=acquisition, infos=[], basis=basis, issues=[])
        )
        group["infos"].append(info)
    for group in groups.values():
        members = group["infos"]
        shapes = {info["shape"] for info in members if info["shape"] is not None}
        pixels = [float(info["pixel"]) for info in members if info.get("pixel")]
        refs = [
            info
            for info in members
            if info["metadata"].get("data type", "").strip().lower() == "video"
            or is_grayscale_name(info["metadata"].get("image name", ""))
        ]
        group["references"] = [info["path"] for info in refs]
        if len(shapes) > 1:
            group["issues"].append("Conflicting map dimensions")
        if any(info["shape"] is None for info in members):
            group["issues"].append("Unverified map dimensions")
        if pixels and any(not np.isclose(pixels[0], p, rtol=1e-6, atol=0) for p in pixels):
            group["issues"].append("Conflicting pixel sizes")
        if any(not info.get("pixel") for info in members):
            group["issues"].append("Missing or uncertain pixel size")
        if len(refs) != 1:
            group["issues"].append(
                "No reference image found" if not refs else "Multiple possible reference images"
            )
        if len(members) == 1:
            group["issues"].append("Only one file matched")
    return list(groups.values())
