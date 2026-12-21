"""Record input identities and verify the data used in a project."""

import copy
import csv
import hashlib
import os
import re
import uuid
from datetime import datetime, timezone

from elementti.units import area_data_type, header_data_type


def read_stable_bytes(path, error):
    """Read one snapshot and reject a size or modification time change during the read."""
    with open(path, "rb") as stream:
        before = os.fstat(stream.fileno())
        raw = stream.read()
        after = os.fstat(stream.fileno())
    if (before.st_size, before.st_mtime_ns) != (after.st_size, after.st_mtime_ns) or len(
        raw
    ) != after.st_size:
        raise error
    return raw


class SourceVerificationError(ValueError):
    """An input no longer matches the source accepted for this analysis."""


def source_key(path):
    """Normalise an absolute path for local identity comparisons."""
    return os.path.normcase(os.path.abspath(os.fspath(path)))


def source_time():
    """Return the timestamp used in a source record."""
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def declared_source_type(raw):
    """Read a declared data type from the beginning of a byte snapshot."""
    try:
        return header_data_type(raw[:65536])
    except csv.Error:
        pass
    return ""


def source_type_for_display(state, path):
    """Resolve the source type used to label a displayed map."""
    loaded = state.loaded_source_fingerprints.get(source_key(path), {})
    return loaded["data_type"] if "data_type" in loaded else area_data_type(path)


def valid_source_identity(identity):
    """Check that an identity has the required digest and size information."""
    return (
        isinstance(identity, dict)
        and isinstance(identity.get("sha256"), str)
        and re.fullmatch(r"[0-9a-fA-F]{64}", identity["sha256"]) is not None
        and isinstance(identity.get("size_bytes"), int)
        and not isinstance(identity["size_bytes"], bool)
        and identity["size_bytes"] >= 0
    )


def fingerprint_source_file(path):
    """Read file contents rather than trusting names, size or modification time."""
    digest = hashlib.sha256()
    length = 0
    with open(path, "rb") as stream:
        before = os.fstat(stream.fileno())
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
            length += len(chunk)
        after = os.fstat(stream.fileno())
    if (before.st_size, before.st_mtime_ns) != (
        after.st_size,
        after.st_mtime_ns,
    ) or length != after.st_size:
        raise SourceVerificationError(
            "The file changed while it was being checked. Wait for writing to finish and check it again."
        )
    return dict(sha256=digest.hexdigest(), size_bytes=length, checked_utc=source_time())


def inspect_source_files(entries, paths=None):
    """Compare the recorded identities with current bytes without adopting changed files."""
    if paths is None:
        paths = [entry.get("path", "") for entry in entries]
    if len(paths) != len(entries):
        raise ValueError("Every saved map needs one current file.")
    rows = []
    for entry, path in zip(entries, paths):
        expected = entry.get("source_identity")
        row = dict(
            name=entry.get("name", ""),
            path=os.fspath(path),
            saved_path=entry.get("path", ""),
            saved_file=entry.get("file_name", ""),
            expected=copy.deepcopy(expected),
            current=None,
            message="",
        )
        try:
            current = fingerprint_source_file(path)
            row["current"] = current
            row["status"] = (
                "Unverified"
                if not valid_source_identity(expected)
                else "Unchanged"
                if current["sha256"] == expected["sha256"].lower()
                and current["size_bytes"] == expected["size_bytes"]
                else "Changed"
            )
            if row["status"] == "Unverified":
                row["message"] = (
                    "No saved fingerprint; the original file contents cannot be verified."
                )
            elif row["status"] == "Changed":
                row["message"] = "The file contents differ from the accepted fingerprint."
        except FileNotFoundError:
            row.update(status="Missing", message="The current file could not be found.")
        except (OSError, SourceVerificationError) as exc:
            row.update(status="Unreadable", message=str(exc))
        rows.append(row)
    return rows


def source_entries(state):
    """Collect the selected inputs and their recorded identities."""
    return [
        dict(
            name=state.renamed_names_by_path.get(path, ""),
            file_name=os.path.basename(path),
            path=path,
            source_identity=copy.deepcopy(state.source_fingerprints.get(source_key(path))),
        )
        for path in state.selected_file_paths
    ]


def accept_reviewed_sources(state, rows, reason, template=False, project_name=""):
    """Record an explicit review, ensuring files still match what was displayed."""
    if not rows or any(row["status"] in ("Missing", "Unreadable") for row in rows):
        raise SourceVerificationError(
            "Locate all missing or unreadable files before accepting this source selection."
        )
    current_rows = inspect_source_files(
        [
            dict(name=row["name"], path=row["path"], file_name=os.path.basename(row["path"]))
            for row in rows
        ]
    )
    if any(
        a["current"] is None or a["current"]["sha256"] != b["current"]["sha256"]
        for a, b in zip(current_rows, rows)
    ):
        raise SourceVerificationError(
            "A file changed while the review was open. Review the source files again."
        )
    fingerprints = copy.deepcopy(state.source_fingerprints)
    decisions = [] if template else copy.deepcopy(state.source_decisions)
    stamp = source_time()
    for row in rows:
        key = source_key(row["path"])
        expected = row["expected"]
        current = copy.deepcopy(row["current"])
        changed = row["status"] in ("Changed", "Unverified")
        if template or changed:
            legacy = row["status"] == "Unverified" and state.source_mode == "legacy"
            kind = (
                "New dataset"
                if template
                else ("Legacy baseline" if legacy else "Initial import")
                if row["status"] == "Unverified"
                else "Accepted replacement"
            )
            current.update(recorded_utc=stamp, baseline_kind=kind)
            fingerprints[key] = current
            decisions.append(
                dict(
                    action="template_source_selected"
                    if template
                    else ("legacy_baseline_created" if legacy else "source_baseline_created")
                    if row["status"] == "Unverified"
                    else "source_replacement_accepted",
                    time_utc=stamp,
                    map=row["name"],
                    file=os.path.basename(row["path"]),
                    previous_file=row["saved_file"],
                    previous_sha256=expected.get("sha256") if isinstance(expected, dict) else None,
                    current_sha256=current["sha256"],
                    reason=reason,
                    project=project_name,
                )
            )
        elif source_key(row["path"]) != source_key(row["saved_path"] or row["path"]):
            decisions.append(
                dict(
                    action="source_relocated",
                    time_utc=stamp,
                    map=row["name"],
                    file=os.path.basename(row["path"]),
                    previous_file=row["saved_file"],
                    previous_sha256=expected["sha256"],
                    current_sha256=current["sha256"],
                    reason="File location changed; the content fingerprint is unchanged.",
                    project=project_name,
                )
            )
    state.source_fingerprints = fingerprints
    state.source_decisions = decisions
    state.loaded_source_fingerprints = {}
    if template:
        state.source_mode = "template"
        state.source_dataset_id = uuid.uuid4().hex
    elif any(row["status"] == "Changed" for row in rows):
        state.source_mode = "reviewed"
    elif state.source_mode == "legacy" and any(row["status"] == "Unverified" for row in rows):
        state.source_mode = "legacy"


def bind_source_bytes(state, path, raw):
    """The digest is computed from the exact bytes passed to the CSV parser."""
    key = source_key(path)
    identity = dict(
        sha256=hashlib.sha256(raw).hexdigest(),
        size_bytes=len(raw),
        data_type=declared_source_type(raw),
    )
    expected = state.source_fingerprints.get(key)
    if expected is not None:
        if not valid_source_identity(expected):
            raise SourceVerificationError(
                "This input has an invalid saved fingerprint. Open Files and choose Review source files."
            )
        if (
            identity["sha256"] != expected["sha256"].lower()
            or identity["size_bytes"] != expected["size_bytes"]
        ):
            raise SourceVerificationError(
                f"The contents of '{os.path.basename(path)}' have changed since they were accepted for this analysis.\n\n"
                "Open step 1 (Files), choose Review source files, and review the change before continuing."
            )
    stamp = source_time()
    if expected is None:
        expected = dict(identity, recorded_utc=stamp, baseline_kind="Initial import")
        state.source_fingerprints[key] = expected
        verification = "First read"
    else:
        verification = {
            "original": "Matched saved fingerprint",
            "template": "New dataset baseline",
            "reviewed": "Matched reviewed baseline",
            "legacy": "Legacy baseline; original unverified",
        }.get(state.source_mode, "Matched current-session baseline")
    state.loaded_source_fingerprints[key] = dict(
        identity,
        loaded_utc=stamp,
        verification=verification,
        baseline_kind=expected.get("baseline_kind", "Saved fingerprint"),
    )


def source_manifest(state):
    """Build the ordered source records for project and report output."""
    records = []
    for path in state.selected_file_paths:
        key = source_key(path)
        loaded = state.loaded_source_fingerprints.get(key)
        baseline = state.source_fingerprints.get(key, {})
        record = dict(loaded or baseline)
        record.update(
            name=state.renamed_names_by_path.get(path, ""),
            file_name=os.path.basename(path),
            path=os.path.abspath(path),
        )
        if loaded is None:
            record["verification"] = "Not read in this session"
        records.append(record)
    return records


def source_mode_label(mode):
    """Translate a stored source mode into a readable label."""
    return {
        "new": "New analysis",
        "original": "Reopened saved analysis",
        "template": "New dataset using saved settings",
        "reviewed": "Changed sources explicitly reviewed",
        "legacy": "Legacy project; original file identity unverified",
    }.get(mode, mode)
