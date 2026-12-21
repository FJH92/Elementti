"""Construct, edit and rasterise region outlines."""

import colorsys
import unicodedata
from typing import List, Optional, Tuple

import numpy as np
from matplotlib.colors import to_rgba

from elementti.numbers import parse_float_user_text
from elementti.settings import (
    AREA_SHAPES,
    AREA_TWO_POINT_SHAPES,
    DEFAULT_AREA_REGION_COLORS,
    AreaRegion,
)


def normalize_area_shape(shape) -> str:
    """Resolve a shape name to the stored shape type."""
    text = str(shape or "").strip().lower()
    for name in AREA_SHAPES:
        if name.lower() == text:
            return name
    return "Rectangle"


def area_points_array(points) -> np.ndarray:
    """Return finite coordinate pairs as an array with two columns, skipping unreadable points."""
    clean = []
    for point in [] if points is None else points:
        try:
            x, y = float(point[0]), float(point[1])
        except (TypeError, ValueError, IndexError):
            continue
        if np.isfinite(x) and np.isfinite(y):
            clean.append((x, y))
    return np.array(clean, dtype=float).reshape(-1, 2)


def clamp_area_points(points, array_shape: Tuple[int, int]) -> List[List[float]]:
    """Keep every point on the map: x in 0 .. columns - 1 and y in 0 .. rows - 1."""
    rows, cols = array_shape
    pts = area_points_array(points)
    if pts.size == 0:
        return []
    pts[:, 0] = np.clip(pts[:, 0], 0, cols - 1)
    pts[:, 1] = np.clip(pts[:, 1], 0, rows - 1)
    return [[round(float(x), 2), round(float(y), 2)] for x, y in pts]


def square_second_corner(
    x0: float, y0: float, x1: float, y1: float, array_shape: Optional[Tuple[int, int]] = None
) -> Tuple[float, float]:
    """The corner opposite (x0, y0) of the square drawn towards (x1, y1), kept on the map."""
    dx, dy = float(x1) - float(x0), float(y1) - float(y0)
    side = max(abs(dx), abs(dy))
    sign_x = -1.0 if dx < 0 else 1.0
    sign_y = -1.0 if dy < 0 else 1.0
    if array_shape is not None:
        rows, cols = array_shape
        room_x = (cols - 1 - float(x0)) if sign_x > 0 else float(x0)
        room_y = (rows - 1 - float(y0)) if sign_y > 0 else float(y0)
        side = max(0.0, min(side, room_x, room_y))
    return float(x0) + sign_x * side, float(y0) + sign_y * side


def simplify_area_path(
    points, tolerance: float = 0.35, max_points: int = 1500
) -> List[List[float]]:
    """Simplify a freehand outline with the Ramer–Douglas–Peucker method.

    The starting tolerance is in pixels. It increases by a factor of 1.5 until
    the path fits the point limit. Coordinates are rounded to two decimals.
    """
    pts = area_points_array(points)
    if len(pts) > 1:  # drop points drawn twice in a row
        keep = np.ones(len(pts), dtype=bool)
        keep[1:] = np.any(np.abs(np.diff(pts, axis=0)) > 1e-9, axis=1)
        pts = pts[keep]
    if len(pts) > 2 and np.allclose(pts[0], pts[-1]):
        pts = pts[:-1]
    if len(pts) <= 3:
        return [[round(float(x), 2), round(float(y), 2)] for x, y in pts]

    def simplify(tol: float) -> np.ndarray:
        keep = np.zeros(len(pts), dtype=bool)
        keep[0] = keep[-1] = True
        stack = [(0, len(pts) - 1)]
        while stack:
            first, last = stack.pop()
            if last <= first + 1:
                continue
            a, b = pts[first], pts[last]
            seg = b - a
            seg_len = float(np.hypot(seg[0], seg[1]))
            mid = pts[first + 1 : last]
            if seg_len < 1e-12:
                dist = np.hypot(mid[:, 0] - a[0], mid[:, 1] - a[1])
            else:
                projection = np.clip(np.sum((mid - a) * seg, axis=1) / (seg_len * seg_len), 0, 1)
                dist = np.linalg.norm(mid - (a + projection[:, None] * seg), axis=1)
            idx = int(np.argmax(dist))
            if float(dist[idx]) > tol:
                split = first + 1 + idx
                keep[split] = True
                stack.append((first, split))
                stack.append((split, last))
        return pts[keep]

    tol = float(tolerance)
    out = simplify(tol)
    while len(out) > max_points:
        tol *= 1.5
        out = simplify(tol)
    return [[round(float(x), 2), round(float(y), 2)] for x, y in out]


def area_region_is_complete(region: AreaRegion) -> bool:
    """Check that an outline encloses a non-degenerate region."""
    return polygon_area_mask_complete(region)


def area_region_outline(region: AreaRegion, ellipse_points: int = 180) -> np.ndarray:
    """The closed outline of a region as an (N, 2) array, for drawing."""
    pts = area_points_array(region.points)
    shape = normalize_area_shape(region.shape)
    if shape in AREA_TWO_POINT_SHAPES:
        if len(pts) < 2:
            return np.zeros((0, 2))
        (x0, y0), (x1, y1) = pts[0], pts[1]
        if shape in ("Ellipse", "Circle"):
            angle = np.linspace(0.0, 2.0 * np.pi, int(ellipse_points) + 1)
            cx, cy = (x0 + x1) / 2.0, (y0 + y1) / 2.0
            rx, ry = abs(x1 - x0) / 2.0, abs(y1 - y0) / 2.0
            return np.column_stack([cx + rx * np.cos(angle), cy + ry * np.sin(angle)])
        return np.array([[x0, y0], [x1, y0], [x1, y1], [x0, y1], [x0, y0]], dtype=float)
    if len(pts) < 2:
        return pts
    return np.vstack([pts, pts[:1]])


def polygon_mask(points, array_shape: Tuple[int, int]) -> np.ndarray:
    """Pixel centres inside/on the outline, using non-zero winding, including all edges.

    Work one scanline at a time so freehand outlines do not allocate an image-sized
    temporary array for every segment. Horizontal and upper/lower endpoints are
    explicitly included, making a rectangular polygon identical to a rectangle.
    """
    rows, cols = array_shape
    mask = np.zeros((rows, cols), dtype=bool)
    pts = area_points_array(points)
    if not polygon_encloses_area(pts):
        return mask
    x, y = pts[:, 0], pts[:, 1]
    xn, yn = np.roll(x, -1), np.roll(y, -1)
    first, last = max(0, int(np.ceil(y.min() - 1e-9))), min(rows - 1, int(np.floor(y.max() + 1e-9)))
    for i in range(first, last + 1):
        up, down = (y <= i) & (yn > i), (yn <= i) & (y > i)
        cross = up | down
        if np.any(cross):
            xc = x[cross] + (i - y[cross]) * (xn[cross] - x[cross]) / (yn[cross] - y[cross])
            order = np.argsort(xc, kind="stable")
            winding = np.cumsum(np.where(up[cross], 1, -1)[order])
            xc = xc[order]
            for k in range(len(xc) - 1):
                if winding[k]:
                    a, b = (
                        max(0, int(np.ceil(xc[k] - 1e-9))),
                        min(cols - 1, int(np.floor(xc[k + 1] + 1e-9))),
                    )
                    if a <= b:
                        mask[i, a : b + 1] = True
        horizontal = (np.abs(y - i) <= 1e-9) & (np.abs(yn - i) <= 1e-9)
        for a, b in zip(x[horizontal], xn[horizontal]):
            lo, hi = (
                max(0, int(np.ceil(min(a, b) - 1e-9))),
                min(cols - 1, int(np.floor(max(a, b) + 1e-9))),
            )
            if lo <= hi:
                mask[i, lo : hi + 1] = True
        non_horizontal = (
            (np.abs(yn - y) > 1e-12)
            & (i >= np.minimum(y, yn) - 1e-9)
            & (i <= np.maximum(y, yn) + 1e-9)
        )
        if np.any(non_horizontal):
            xc = x[non_horizontal] + (i - y[non_horizontal]) * (
                xn[non_horizontal] - x[non_horizontal]
            ) / (yn[non_horizontal] - y[non_horizontal])
            nearest = np.rint(xc).astype(int)
            good = (np.abs(nearest - xc) <= 1e-8) & (nearest >= 0) & (nearest < cols)
            mask[i, nearest[good]] = True
    return mask


def area_region_mask(region: AreaRegion, array_shape: Tuple[int, int]) -> np.ndarray:
    """Include pixel centres on the boundary consistently for every shape."""
    rows, cols = array_shape
    mask = np.zeros((rows, cols), dtype=bool)
    if not area_region_is_complete(region):
        return mask
    pts = area_points_array(region.points)
    shape = normalize_area_shape(region.shape)
    if shape not in AREA_TWO_POINT_SHAPES:
        return polygon_mask(pts, array_shape)
    xlo, ylo = np.minimum(pts[0], pts[1])
    xhi, yhi = np.maximum(pts[0], pts[1])
    a, b = max(0, int(np.ceil(xlo - 1e-9))), min(cols - 1, int(np.floor(xhi + 1e-9)))
    c, d = max(0, int(np.ceil(ylo - 1e-9))), min(rows - 1, int(np.floor(yhi + 1e-9)))
    if a > b or c > d:
        return mask
    if shape in ("Ellipse", "Circle"):
        xx, yy = np.arange(a, b + 1)[None, :], np.arange(c, d + 1)[:, None]
        mask[c : d + 1, a : b + 1] = ((xx - (xlo + xhi) / 2) / ((xhi - xlo) / 2)) ** 2 + (
            (yy - (ylo + yhi) / 2) / ((yhi - ylo) / 2)
        ) ** 2 <= 1 + 1e-9
    else:
        mask[c : d + 1, a : b + 1] = True
    return mask


def format_area_points(points) -> str:
    """Format each coordinate pair for editing and separate successive points with semicolons."""
    return "; ".join(f"{x:.6g} {y:.6g}" for x, y in area_points_array(points))


def parse_area_points(text: str) -> List[List[float]]:
    """Read space-separated x and y values, allowing decimal commas and semicolons between points."""
    cleaned = unicodedata.normalize("NFKC", str(text)).replace("(", " ").replace(")", " ")
    points = []
    for index, chunk in enumerate(cleaned.split(";"), start=1):
        parts = chunk.split()
        if not parts:
            continue
        if len(parts) != 2:
            raise ValueError(
                f"Point {index} must be two numbers, x and y, separated by a space (points are separated by ';')."
            )
        points.append(
            [
                parse_float_user_text(parts[0], f"Point {index} x"),
                parse_float_user_text(parts[1], f"Point {index} y"),
            ]
        )
    return points


def describe_area_region_outline(region: AreaRegion, max_points: int = 6) -> str:
    """The outline in words, for the report."""
    pts = area_points_array(region.points)
    shape = normalize_area_shape(region.shape)
    if len(pts) == 0:
        return "no outline"
    if shape in AREA_TWO_POINT_SHAPES:
        if len(pts) < 2:
            return "incomplete"
        (x0, y0), (x1, y1) = pts[0], pts[1]
        box = f"x {min(x0, x1):.1f} to {max(x0, x1):.1f}, y {min(y0, y1):.1f} to {max(y0, y1):.1f}"
        return ("inside the box " if shape == "Ellipse" else "") + box
    if len(pts) <= max_points:
        return "corners " + "; ".join(f"({x:.1f}, {y:.1f})" for x, y in pts)
    return (
        f"{len(pts)} points within x {float(np.min(pts[:, 0])):.1f} to {float(np.max(pts[:, 0])):.1f}, "
        f"y {float(np.min(pts[:, 1])):.1f} to {float(np.max(pts[:, 1])):.1f}"
    )


def format_area_um2(area_um2: Optional[float]) -> str:
    """Format a calibrated area for display."""
    if area_um2 is None or not np.isfinite(area_um2):
        return ""

    def four_digits(value: float) -> str:  # four significant digits, never as 1.2e+05
        return np.format_float_positional(float(f"{value:.4g}"), trim="-")

    if area_um2 >= 1.0e6:
        return f"{four_digits(area_um2 / 1.0e6)} mm²"
    return f"{four_digits(area_um2)} µm²"


def unique_area_region_name(existing_names, base: str = "Region") -> str:
    """Choose a region name that is distinct from the existing names."""
    used = {str(name).strip().lower() for name in existing_names}
    number = 1
    while f"{base} {number}".lower() in used:
        number += 1
    return f"{base} {number}"


def canonical_region_color(color):
    """Convert an outline colour to its standard spelling."""
    rgba = to_rgba(color)
    if rgba[3] < 1:
        raise ValueError("Choose an opaque outline colour; fill opacity is controlled separately.")
    return "#" + "".join(f"{int(round(v * 255)):02x}" for v in rgba[:3])


def ensure_unique_region_colors(regions):
    """Replace invalid or repeated colours and report whether any changed."""
    used = []
    changed = False
    for region in regions:
        try:
            color = canonical_region_color(region.color)
        except ValueError:
            color = None
        if color is None or color in used:
            color = next_area_region_color(used)
            changed = True
        region.color = color
        used.append(color)
    return changed


def polygon_encloses_area(points):
    """Reject retraced outlines whose non-zero winding interior is empty.

    Testing two distinct scanlines in each vertical interval also admits
    self-intersecting outlines such as a bow tie, whose signed areas cancel.
    """
    pts = area_points_array(points)
    if len(pts) < 3 or np.linalg.matrix_rank(pts - pts[0]) < 2:
        return False
    x, y = pts[:, 0], pts[:, 1]
    xn, yn = np.roll(x, -1), np.roll(y, -1)
    levels = np.unique(y)
    for low, high in zip(levels[:-1], levels[1:]):
        if high - low <= 1e-10:
            continue
        for fraction in (0.211324865405187, 0.788675134594813):
            row = low + (high - low) * fraction
            up, down = (y <= row) & (yn > row), (yn <= row) & (y > row)
            cross = up | down
            if not cross.any():
                continue
            xc = x[cross] + (row - y[cross]) * (xn[cross] - x[cross]) / (yn[cross] - y[cross])
            order = np.argsort(xc, kind="stable")
            winding = np.cumsum(np.where(up[cross], 1, -1)[order])
            if np.any((winding[:-1] != 0) & (np.diff(xc[order]) > 1e-9)):
                return True
    return False


def polygon_area_mask_complete(region):
    """Check opposite corners for box shapes or test whether polygon vertices enclose an area."""
    pts = area_points_array(region.points)
    shape = normalize_area_shape(region.shape)
    if shape in AREA_TWO_POINT_SHAPES:
        if len(pts) != 2 or np.any(np.abs(pts[1] - pts[0]) <= 1e-9):
            return False
        return shape not in ("Square", "Circle") or bool(
            np.isclose(abs(pts[1, 0] - pts[0, 0]), abs(pts[1, 1] - pts[0, 1]), atol=0.021)
        )
    return polygon_encloses_area(pts)


def next_area_region_color(used_colors):
    """Choose an outline colour outside the set already in use."""
    used = set()
    for color in used_colors:
        try:
            used.add(canonical_region_color(color))
        except ValueError:
            pass
    for color in DEFAULT_AREA_REGION_COLORS:
        value = canonical_region_color(color)
        if value not in used:
            return value
    # New hues continue beyond the initial palette; equivalent names/hex codes
    # are compared in one canonical representation rather than as raw strings.
    for index in range(1, 100000):
        rgb = colorsys.hsv_to_rgb(
            (index * 0.618033988749895) % 1, 0.65 + 0.1 * (index % 3), 0.65 + 0.14 * (index % 3)
        )
        value = canonical_region_color(rgb)
        if value not in used:
            return value
    raise ValueError("No unused region colour is available.")
