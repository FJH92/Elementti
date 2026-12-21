"""Read the Elementti image assets."""

import os
import sys
from importlib.resources import files

from elementti.metadata import APP_VERSION


def resource_path(filename: str) -> str:
    """Resolve a resource path for the current application layout."""
    if getattr(sys, "frozen", False):
        base_path = getattr(sys, "_MEIPASS", os.path.dirname(sys.executable))
    else:
        base_path = os.path.dirname(os.path.abspath(__file__))
    return os.path.join(base_path, filename)


def find_app_icon_path() -> str:
    """Look for an application icon and return an empty path if unavailable."""
    base_dir = os.path.dirname(resource_path("__elementti_resource_probe__"))
    preferred_names = [
        "icoElementti.ico",
        f"icoElementti_{APP_VERSION.replace('.', '_')}.ico",
    ]

    for name in preferred_names:
        path = os.path.join(base_dir, name)
        if os.path.exists(path):
            return path

    try:
        for name in sorted(os.listdir(base_dir)):
            lower = name.lower()
            if lower.startswith("icoelementti") and lower.endswith(".ico"):
                path = os.path.join(base_dir, name)
                if os.path.exists(path):
                    return path
    except Exception:
        pass

    return ""


def logo_bytes() -> bytes:
    """Read the original logo from the installed package."""
    return files("elementti").joinpath("assets", "logo.png").read_bytes()


def icon_bytes() -> bytes:
    """Read the original icon from the installed package."""
    return files("elementti").joinpath("assets", "elementti.ico").read_bytes()
