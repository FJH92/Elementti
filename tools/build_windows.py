"""Launch the same Windows builder used by the desktop wizard."""

import sys
from pathlib import Path

if __name__ == "__main__":
    root = Path(__file__).resolve().parents[1]
    sys.path.insert(0, str(root / "src"))
    from elementti.build import build_exe

    if len(sys.argv) > 2 or sys.argv[1:] in (["-h"], ["--help"]):
        print("Usage: python tools/build_windows.py [output_folder]")
        raise SystemExit(0 if len(sys.argv) == 2 else 2)
    folder = sys.argv[1] if len(sys.argv) == 2 else None
    build_exe(root / "src" / "elementti.py", out_dir=folder, log=print)
