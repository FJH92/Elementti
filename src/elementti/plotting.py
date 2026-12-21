"""Select the original plotting font for Elementti figures."""

import matplotlib
from matplotlib import font_manager


def choose_default_font_name() -> str:
    """Choose a default font from those available to Matplotlib."""
    try:
        available = {font.name for font in font_manager.fontManager.ttflist}
        if "Arial" in available:
            return "Arial"
    except Exception:
        pass
    return "DejaVu Sans"


DEFAULT_FONT_NAME = choose_default_font_name()


matplotlib.rcParams["font.family"] = [DEFAULT_FONT_NAME, "sans-serif"]
