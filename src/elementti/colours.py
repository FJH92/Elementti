"""Build the colour maps available for continuous data."""

import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap, to_rgb

SINGLE_HUE_COLORMAP_NAMES = {
    "green",
    "red",
    "blue",
    "yellow",
    "orange",
    "purple",
    "cyan",
    "brown",
}


def build_single_hue_colormap(color_name: str):
    """Build a continuous scale for a single hue."""
    r, g, b = to_rgb(color_name)
    dark = (r * 0.15, g * 0.15, b * 0.15)
    bright = (r, g, b)
    return LinearSegmentedColormap.from_list(
        f"single_hue_{color_name}",
        [dark, bright],
        N=256,
    )


def get_continuous_colormap(colormap_name: str):
    """Look up a named or single-hue colour map."""
    name = colormap_name.strip().lower()
    if name in SINGLE_HUE_COLORMAP_NAMES:
        return build_single_hue_colormap(name)
    return plt.get_cmap(colormap_name)
