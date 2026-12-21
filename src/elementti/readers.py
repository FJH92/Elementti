"""Read, crop and scale CSV maps."""

import csv
import io
import os
import re
from typing import Dict, List

import numpy as np

from elementti.numbers import parse_float_user_text
from elementti.settings import FileReadSettings
from elementti.sources import SourceVerificationError, bind_source_bytes, read_stable_bytes


def padded_csv_rows(raw: bytes) -> tuple[list[list[str]], int]:
    """Read the same rectangular grid for cropping and numerical import."""
    text = raw.replace(b"\xa0", b" ").decode("utf-8-sig", errors="ignore")
    rows = [[cell.strip() for cell in row] for row in csv.reader(io.StringIO(text))]
    width = max((len(row) for row in rows), default=0)
    return [row + [""] * (width - len(row)) for row in rows], width


def parse_manual_index_list(text: str, what: str) -> List[int]:
    """Convert one-based positions and inclusive ranges into sorted unique zero-based indices."""
    cleaned = str(text).strip()
    if cleaned == "":
        return []

    # Accept both compact ranges and individual indices, for example:
    # [1-5], 17, 28, [94-102], 140, 143
    # Brackets are optional, so 1-5 is also accepted.
    items = [x.strip() for x in re.split(r"[,;]+", cleaned) if x.strip()]
    result: List[int] = []

    for item in items:
        item = item.strip()
        item_no_brackets = item
        if item_no_brackets.startswith("[") and item_no_brackets.endswith("]"):
            item_no_brackets = item_no_brackets[1:-1].strip()

        range_match = re.fullmatch(r"(\d+)\s*-\s*(\d+)", item_no_brackets)
        if range_match:
            start_value = int(range_match.group(1))
            end_value = int(range_match.group(2))
            if start_value <= 0 or end_value <= 0:
                raise ValueError(f"{what} ranges must use 1-based positive numbers, like [1-5].")
            if start_value > end_value:
                raise ValueError(
                    f"{what} range '{item}' is invalid. The first number must be smaller than the second."
                )
            result.extend(value - 1 for value in range(start_value, end_value + 1))
            continue

        try:
            value = int(item_no_brackets)
        except ValueError:
            raise ValueError(f"{what} must use whole numbers or ranges like [1-5], 17, [94-102].")

        if value <= 0:
            raise ValueError(f"{what} must use 1-based positive numbers, like 1, 2, or [1-5].")

        result.append(value - 1)

    return sorted(set(result))


class MapReader:
    """Read, crop and scale input maps before applying numerical rules."""

    def read_csv_cells(self, file_path: str) -> List[List[str]]:
        """Verify the source bytes and return a rectangular grid of trimmed cells."""
        raw = read_stable_bytes(
            file_path,
            SourceVerificationError(
                "A source file changed during reading. Wait for writing to finish and reload the maps."
            ),
        )
        bind_source_bytes(self.state, file_path, raw)
        rows, width = padded_csv_rows(raw)
        if not rows:
            raise ValueError(f"File '{os.path.basename(file_path)}' is empty.")
        if width == 0:
            raise ValueError(f"File '{os.path.basename(file_path)}' has no readable columns.")
        return rows

    def apply_manual_row_removal(
        self, rows: List[List[str]], manual_rows: List[int]
    ) -> List[List[str]]:
        """Drop the rows selected by their original one-based positions."""
        if not manual_rows:
            return rows

        manual_set = set(manual_rows)
        new_rows = [row for i, row in enumerate(rows) if i not in manual_set]

        if not new_rows:
            raise ValueError("All rows were removed. Please revise the rows to remove.")

        return new_rows

    def apply_manual_column_removal(
        self, rows: List[List[str]], manual_columns: List[int]
    ) -> List[List[str]]:
        """Drop the columns selected by their original one-based positions."""
        if not rows:
            return rows

        ncols = max(len(row) for row in rows)
        if not manual_columns:
            return rows

        manual_set = set(manual_columns)
        keep_indices = [j for j in range(ncols) if j not in manual_set]

        if not keep_indices:
            raise ValueError("All columns were removed. Please revise the columns to remove.")

        new_rows = []
        for row in rows:
            padded = row + [""] * (ncols - len(row))
            new_rows.append([padded[j] for j in keep_indices])

        return new_rows

    def convert_cells_to_numeric_array(self, rows: List[List[str]], file_label: str) -> np.ndarray:
        """Convert retained cells to numbers and identify invalid text."""
        if not rows:
            raise ValueError(f"No rows remain in '{file_label}' after row removal.")

        ncols = max(len(row) for row in rows)
        if ncols == 0:
            raise ValueError(f"No columns remain in '{file_label}' after column removal.")

        numeric_rows = []
        for r, row in enumerate(rows, start=1):
            padded = row + [""] * (ncols - len(row))
            numeric_row = []
            for c, cell in enumerate(padded, start=1):
                text = cell.strip()
                if text == "":
                    numeric_row.append(np.nan)
                    continue
                try:
                    numeric_row.append(float(text))
                except ValueError:
                    raise ValueError(
                        f"After removing the chosen rows/columns, '{file_label}' still contains a non-numeric value "
                        f"at processed row {r}, column {c}: '{text}'.\n\n"
                        f"Please revise the rows or columns to remove."
                    )
            numeric_rows.append(numeric_row)

        arr = np.array(numeric_rows, dtype=float)
        if arr.size == 0:
            raise ValueError(f"No numeric data remain in '{file_label}'.")
        return arr

    def load_processed_array(self, file_path: str, settings: FileReadSettings) -> np.ndarray:
        """Read and scale one map with its own preprocessing settings."""
        file_label = os.path.basename(file_path)
        rows = self.read_csv_cells(file_path)

        manual_rows = parse_manual_index_list(settings.manual_rows, "Rows to remove")
        manual_columns = parse_manual_index_list(settings.manual_columns, "Columns to remove")

        rows = self.apply_manual_row_removal(rows, manual_rows)
        rows = self.apply_manual_column_removal(rows, manual_columns)

        arr = self.convert_cells_to_numeric_array(rows, file_label)
        arr = arr * parse_float_user_text(settings.scale_factor, "Scale factor")
        return arr

    def load_raw_arrays(self) -> Dict[str, np.ndarray]:
        """Load scaled and cropped maps keyed by their assigned names."""
        arrays = {}
        for name, path in self.state.get_named_files().items():
            settings = self.state.file_processing_settings[path]
            arrays[name] = self.load_processed_array(path, settings)
        return arrays
