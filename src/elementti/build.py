"""Build the Windows application with the version 1.1.1 workflow."""

import glob as _glob
import importlib.util as _importlib_util
import os
import shutil
import subprocess as _subprocess
import sys
import tempfile
from pathlib import Path
from typing import Optional

from elementti.resources import icon_bytes

EXE_BASENAME = "Elementti"


TIMESTAMP_URL = "http://timestamp.digicert.com"


SIGN_CERT_ENV = "ELEMENTTI_SIGN_CERT"  # optional: SHA-1 thumbprint of the certificate to use


def is_windows() -> bool:
    """Check whether the current platform is Windows."""
    return sys.platform.startswith("win")


def is_frozen() -> bool:
    """True inside the built program (there is nothing to build from)."""
    return bool(getattr(sys, "frozen", False))


def main_script() -> Optional[Path]:
    """The .py file that was started, or None inside the built program."""
    main = sys.modules.get("__main__")
    path = getattr(main, "__file__", None)
    if not path or is_frozen():
        return None
    path = Path(path).resolve()
    return path if path.suffix.lower() == ".py" and path.is_file() else None


def exe_path(script, out_dir=None) -> Path:
    """Resolve the destination for the Windows executable."""
    folder = Path(out_dir).resolve() if out_dir else Path(script).resolve().parent
    return folder / (EXE_BASENAME + (".exe" if is_windows() else ""))


def needs_internet() -> bool:
    """True when PyInstaller still has to be downloaded (only the first time)."""
    return _importlib_util.find_spec("PyInstaller") is None


def _build_run(cmd, log, cwd=None):
    flags = getattr(_subprocess, "CREATE_NO_WINDOW", 0) if is_windows() else 0
    log(" ".join(f'"{c}"' if " " in str(c) else str(c) for c in cmd))
    proc = _subprocess.run(
        [str(c) for c in cmd], cwd=cwd, capture_output=True, text=True, creationflags=flags
    )
    out = (proc.stdout or "") + (proc.stderr or "")
    for line in out.splitlines():
        log(line)
    return proc.returncode, out


def ensure_pyinstaller(log):
    """Check for PyInstaller and run its installer if required."""
    if not needs_internet():
        return
    log("Installing PyInstaller (once)")
    code, out = _build_run(
        [sys.executable, "-m", "pip", "install", "--disable-pip-version-check", "pyinstaller"], log
    )
    import importlib

    importlib.invalidate_caches()
    if code != 0 or needs_internet():
        tail = "\n".join(out.strip().splitlines()[-8:])
        raise RuntimeError(
            "PyInstaller could not be installed (an internet connection is needed once).\n\n" + tail
        )


def find_signtool():
    """Look for the Windows code signing tool."""
    tool = shutil.which("signtool")
    if tool:
        return tool
    roots = [
        os.environ.get("ProgramFiles(x86)", r"C:\Program Files (x86)"),
        os.environ.get("ProgramFiles", r"C:\Program Files"),
    ]
    found = []
    for root in roots:
        found += _glob.glob(
            os.path.join(root, "Windows Kits", "10", "bin", "*", "x64", "signtool.exe")
        )
    return sorted(found)[-1] if found else None


def has_code_signing_certificate(log) -> bool:
    """Check for an available code signing certificate."""
    if os.environ.get(SIGN_CERT_ENV):
        return True
    code, out = _build_run(
        [
            "powershell",
            "-NoProfile",
            "-NonInteractive",
            "-Command",
            "(Get-ChildItem Cert:\\CurrentUser\\My -CodeSigningCert | Measure-Object).Count",
        ],
        log,
    )
    try:
        return code == 0 and int(out.strip().splitlines()[-1]) > 0
    except (ValueError, IndexError):
        return False


def sign_exe(exe, log) -> str:
    """Sign with an installed code-signing certificate. Returns a sentence for the user."""
    if not is_windows():
        return "Not signed (signing is done on Windows only)."
    tool = find_signtool()
    if not tool or not has_code_signing_certificate(log):
        return (
            "Not signed: no code-signing certificate is installed on this computer. Windows will show "
            '"Windows protected your PC" the first time; click "More info" and "Run anyway".'
        )
    cert = os.environ.get(SIGN_CERT_ENV)
    cmd = [tool, "sign", "/fd", "SHA256", "/tr", TIMESTAMP_URL, "/td", "SHA256"]
    cmd += ["/sha1", cert] if cert else ["/a"]
    code, out = _build_run(cmd + [str(exe)], log)
    if code != 0:
        return (
            "Not signed: signing failed ("
            + (out.strip().splitlines() or ["unknown error"])[-1]
            + ")."
        )
    return "Signed with the code-signing certificate of this computer."


def build_exe(script=None, log=None, icon=None, out_dir=None):
    """Build the self-contained program in `out_dir` (default: next to `script`). Returns (path, signing sentence)."""
    lines = []

    def say(text):
        lines.append(str(text))
        if log:
            log(str(text))

    if is_frozen():
        raise RuntimeError("This is already the built program; build it from the Python file.")
    script = Path(script).resolve() if script else main_script()
    if script is None or not script.is_file():
        raise RuntimeError("The Python file of Elementti was not found.")
    target = exe_path(script, out_dir)
    target.parent.mkdir(parents=True, exist_ok=True)
    if _importlib_util.find_spec("openpyxl") is None:
        raise RuntimeError(
            "Building Elementti with Excel reports requires openpyxl.\n\npython -m pip install openpyxl"
        )
    ensure_pyinstaller(say)
    with tempfile.TemporaryDirectory(prefix="elementti_build_") as tmp:
        tmp = Path(tmp)
        cmd = [
            sys.executable,
            "-m",
            "PyInstaller",
            "--noconfirm",
            "--clean",
            "--onefile",
            "--windowed",
            "--name",
            EXE_BASENAME,
            "--distpath",
            tmp / "dist",
            "--workpath",
            tmp / "work",
            "--specpath",
            tmp,
            "--hidden-import",
            "openpyxl",
            "--collect-data",
            "elementti",
            "--paths",
            str(Path(__file__).resolve().parents[1]),
        ]
        ico = icon if icon is not None else icon_bytes()
        if ico:
            (tmp / "elementti.ico").write_bytes(ico)
            cmd += ["--icon", tmp / "elementti.ico"]
        for unused in (
            "tkinter",
            "PyQt5",
            "PyQt6",
            "PySide2",
            "PySide6.QtWebEngineCore",
            "PySide6.QtWebEngineWidgets",
            "PySide6.Qt3DCore",
            "PySide6.QtMultimedia",
            "PySide6.QtQuick",
            "PySide6.QtQml",
        ):
            cmd += ["--exclude-module", unused]
        code, out = _build_run(cmd + [script], say, cwd=tmp)
        built = tmp / "dist" / target.name
        if code != 0 or not built.is_file():
            tail = "\n".join(out.strip().splitlines()[-12:])
            raise RuntimeError("The program could not be built.\n\n" + tail)
        note = sign_exe(built, say)
        if target.exists():
            target.unlink()
        shutil.move(str(built), str(target))
    say(f"Created {target} ({target.stat().st_size / 1e6:.0f} MB). {note}")
    return target, note


def make_exe_cli() -> int:
    """`python -m elementti --make-exe [folder]`: build with progress printed to the console."""
    args = [a for a in sys.argv[1:] if a != "--make-exe"]
    path, note = build_exe(
        log=lambda text: print(text, flush=True), out_dir=args[0] if args else None
    )
    print(f"\nDone: {path}\n{note}")
    return 0
