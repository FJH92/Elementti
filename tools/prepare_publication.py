"""Create local review copies of explicitly chosen Elementti files."""

import argparse
import sys
from pathlib import Path
from tempfile import TemporaryDirectory
from xml.etree import ElementTree as ET
from zipfile import BadZipFile

if __name__ == "__main__":
    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from elementti_publication.credits import Credits, check_text
from elementti_publication.images import FORMATS, credited_image
from elementti_publication.reports import credited_report


def _prepare(path, credits, notes):
    extension = path.suffix.lower()
    if extension == ".json":
        raise ValueError("Keep the original project private. Select individual exports instead.")
    if extension not in {".docx", ".xlsx", ".csv", *FORMATS}:
        raise ValueError("Select CSV, PNG, JPEG, TIFF, DOCX or XLSX exports.")
    data = path.read_bytes()
    if extension == ".csv":
        text = data.decode("utf-8-sig")
        if text.lstrip().startswith("{") or "\0" in text:
            raise ValueError("Choose a UTF-8 CSV export. Keep project files private.")
        check_text(text, "the CSV")
        notes.append(
            "Keep the citation companion with the unchanged CSV. Check headings and labels."
        )
        return {path.name: data, path.name + ".citation.txt": credits.companion(path.name, data)}
    if extension in FORMATS:
        notes.append("Check labels, annotations and any identifying details in the pixels.")
        return {path.name: credited_image(data, extension, credits)}
    return {path.name: credited_report(data, extension, credits, notes)}


def prepare(files: list[Path], destination: Path | None, credits: Credits) -> list[str]:
    """Check selected exports and optionally stage copies in a new directory."""
    if not files:
        raise ValueError("Select at least one export.")
    names = set()
    for path in files:
        if path.is_symlink() or not path.is_file():
            raise ValueError(
                "Select individual regular files, without shortcuts or symbolic links."
            )
        check_text(path.name, "a filename")
        key = path.name.casefold()
        if key in names:
            raise ValueError("Two selected files have the same name. Prepare them separately.")
        names.add(key)
    if destination is not None:
        if destination.exists() or destination.is_symlink() or not destination.parent.is_dir():
            raise ValueError("Choose a new output directory inside an existing folder.")
    messages = []

    def convert(stage):
        for path in files:
            notes = []
            items = _prepare(path, credits, notes)
            messages.append(f"Review {path.name}. " + " ".join(dict.fromkeys(notes)))
            if stage is not None:
                for name, content in items.items():
                    target = stage / name
                    with target.open("xb") as stream:
                        stream.write(content)
                    if target.read_bytes() != content:
                        raise OSError("A copy could not be verified.")

    if destination is None:
        convert(None)
    else:
        with TemporaryDirectory(dir=destination.parent, prefix=".elementti-review-") as work:
            stage = Path(work) / "copies"
            stage.mkdir()
            convert(stage)
            if destination.exists() or destination.is_symlink():
                raise FileExistsError(destination)
            stage.rename(destination)
    return messages


def main(argv=None) -> int:
    """Check publication metadata or prepare new local copies without uploading files."""
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--check", action="store_true", help="Check the proposed copies in memory.")
    mode.add_argument(
        "--output", type=Path, help="Create this new directory after all checks pass."
    )
    parser.add_argument(
        "--author", required=True, help="Name of the person responsible for these files."
    )
    parser.add_argument(
        "--organisation", required=True, help="Organisation to credit on these files."
    )
    parser.add_argument(
        "files", type=Path, nargs="+", help="Select the individual exports to review."
    )
    args = parser.parse_args(argv)
    try:
        credits = Credits(args.author.strip(), args.organisation.strip())
        messages = prepare(args.files, args.output, credits)
    except (OSError, ValueError, ET.ParseError, BadZipFile) as exc:
        print(f"Cannot prepare copies. {exc}", file=sys.stderr)
        return 2
    for message in messages:
        print(message)
    if args.check:
        print("Check complete. No files written.")
    else:
        print(f"Local copies are in {args.output}. Inspect them before sharing.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
