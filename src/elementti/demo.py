"""Create deterministic demonstration maps."""

import csv
import os
from typing import List, Optional, Tuple

import numpy as np

from elementti.metadata import DEFAULT_SAMPLE_SEED


def create_sample_data_files(
    folder: str, seed: Optional[int] = DEFAULT_SAMPLE_SEED
) -> Tuple[List[str], int]:
    """Create deterministic built-in demo CSV files.

    The demo is intentionally fixed: each click creates the same dataset. This
    keeps the demo simple and predictable. The generated CSV files include five
    metadata rows, matching the default preprocessing setting that removes rows
    [1-5].
    """
    rows = 384
    cols = 512
    used_seed = DEFAULT_SAMPLE_SEED if seed is None else int(seed)
    pixel_size_um = 0.1

    y = np.linspace(-1.0, 1.0, rows)
    x = np.linspace(-1.0, 1.0, cols)
    X, Y = np.meshgrid(x, y)

    rng = np.random.default_rng(used_seed)

    grayscale = (
        110
        + 30 * (X + 1.0)
        + 20 * (Y + 1.0)
        + 55 * np.exp(-((X + 0.45) ** 2 + (Y - 0.25) ** 2) / 0.030)
        + 75 * np.exp(-((X - 0.40) ** 2 + (Y + 0.10) ** 2) / 0.025)
        + 45 * np.exp(-((X + 0.05) ** 2 + (Y + 0.55) ** 2) / 0.018)
        + rng.normal(0, 4, (rows, cols))
    )

    dark_mask = (
        (((X + 0.65) ** 2 + (Y + 0.55) ** 2) < 0.06**2)
        | (((X - 0.55) ** 2 + (Y - 0.50) ** 2) < 0.08**2)
        | (((X - 0.05) ** 2 + (Y + 0.05) ** 2) < 0.07**2)
    )
    grayscale[dark_mask] -= 95
    grayscale = np.clip(grayscale, 0, 255)

    element1 = (
        2.0
        + 0.55 * np.sin(2.4 * np.pi * (X + 1.0) / 2.0)
        + 0.35 * np.cos(1.8 * np.pi * (Y + 1.0) / 2.0)
        + 1.25 * np.exp(-((X + 0.30) ** 2 + (Y - 0.20) ** 2) / 0.045)
        + 0.90 * np.exp(-((X - 0.35) ** 2 + (Y + 0.35) ** 2) / 0.030)
        + rng.normal(0, 0.05, (rows, cols))
    )
    element1 = np.clip(element1 * 100.0, 0.05, None)

    element2 = (
        1.6
        + 0.45 * np.cos(2.0 * np.pi * (X + 1.0) / 2.0)
        + 0.40 * np.sin(2.2 * np.pi * (Y + 1.0) / 2.0)
        + 1.10 * np.exp(-((X - 0.10) ** 2 + (Y - 0.35) ** 2) / 0.050)
        + 0.75 * np.exp(-((X + 0.45) ** 2 + (Y + 0.10) ** 2) / 0.028)
        + rng.normal(0, 0.05, (rows, cols))
    )
    element2 = np.clip(element2 * 100.0, 0.05, None)

    os.makedirs(folder, exist_ok=True)

    grayscale_path = os.path.join(folder, "grayscale_demo.csv")
    element1_path = os.path.join(folder, "element1_demo.csv")
    element2_path = os.path.join(folder, "element2_demo.csv")

    def save_demo_csv(file_path: str, map_label: str, array: np.ndarray) -> None:
        metadata_rows = [
            ["Elementti demo data"],
            ["Map", map_label],
            ["Pixel size", f"{pixel_size_um:g} um/pixel"],
            ["Rows", str(rows)],
            ["Columns", str(cols)],
        ]
        with open(file_path, "w", newline="", encoding="utf-8") as f:
            writer = csv.writer(f)
            writer.writerows(metadata_rows)
            np.savetxt(f, array, delimiter=",", fmt="%.6f")

    save_demo_csv(grayscale_path, "Grey", grayscale)
    save_demo_csv(element1_path, "Element 1", element1)
    save_demo_csv(element2_path, "Element 2", element2)

    return [grayscale_path, element1_path, element2_path], used_seed
