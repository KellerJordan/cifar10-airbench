"""Durable, content-addressed storage. Standard library only; no training imports."""
from __future__ import annotations

import contextlib
import fcntl
import hashlib
import json
import os
from pathlib import Path
import re
import shutil
import tempfile
from typing import Any, Iterator

BASELINE_SHA256 = "704e29251a5207d8aed8a35adf13f772ff386b90a712aaddc2a28854385b536e"
IDENTIFIER = re.compile(r"[A-Za-z0-9][A-Za-z0-9_.-]{0,95}\Z")


def identifier(value: str) -> str:
    if not isinstance(value, str) or not IDENTIFIER.fullmatch(value) or value in {".", ".."}:
        raise ValueError(f"Unsafe identifier: {value!r}")
    return value


def canonical_json(value: Any) -> bytes:
    """Hash exactly the same UTF-8 JSON representation on every machine."""
    return json.dumps(value, sort_keys=True, separators=(",", ":"), ensure_ascii=False,
                      allow_nan=False).encode("utf-8")


def object_hash(value: Any) -> str:
    return hashlib.sha256(canonical_json(value)).hexdigest()


def file_hash(path: Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _unique_pairs(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
    result: dict[str, Any] = {}
    for key, value in pairs:
        if key in result:
            raise ValueError(f"Duplicate JSON key: {key}")
        result[key] = value
    return result


def _invalid_constant(value: str) -> None:
    raise ValueError(f"Non-finite JSON constant: {value}")


def loads_json(text: str) -> Any:
    return json.loads(text, object_pairs_hook=_unique_pairs, parse_constant=_invalid_constant)


def read_json(path: Path) -> Any:
    return loads_json(Path(path).read_text(encoding="utf-8"))


def beneath(root: Path, relative: str) -> Path:
    """Reject absolute paths, traversal, and symlink escapes from artifact roots."""
    root = Path(root).resolve()
    path = Path(relative)
    if path.is_absolute() or not path.parts or any(p in {".", ".."} for p in path.parts):
        raise ValueError(f"Expected a safe relative path: {relative!r}")
    resolved = (root / path).resolve()
    if not resolved.is_relative_to(root) or resolved == root:
        raise ValueError(f"Path escapes root: {relative!r}")
    return resolved


def validate_results_root(root: Path, results: Path) -> Path:
    root, results = Path(root).resolve(), Path(results).resolve()
    if root.is_relative_to(results):
        raise ValueError("Results must not equal or contain the source root")
    for name in ("harmonic_swarm", "tests", "experiments", "schemas", "Target", "docs", "Corpus", ".pi", ".git", ".venv"):
        if results.is_relative_to(root / name):
            raise ValueError(f"Results cannot overlap reserved source/research/environment subtree: {name}")
    return results


def _sync_directory(path: Path) -> None:
    descriptor = os.open(path, os.O_RDONLY | os.O_DIRECTORY)
    try:
        os.fsync(descriptor)
    finally:
        os.close(descriptor)


def atomic_bytes(path: Path, payload: bytes) -> None:
    """Write + fsync + replace + fsync parent. Previous file survives a partial write."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    descriptor, temporary = tempfile.mkstemp(prefix="." + path.name + ".", dir=path.parent)
    try:
        with os.fdopen(descriptor, "wb") as handle:
            handle.write(payload)
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(temporary, path)
        _sync_directory(path.parent)
    finally:
        if os.path.exists(temporary):
            os.unlink(temporary)


def atomic_json(path: Path, value: Any) -> None:
    atomic_bytes(path, canonical_json(value) + b"\n")


def atomic_text(path: Path, text: str) -> None:
    atomic_bytes(path, text.encode("utf-8"))


@contextlib.contextmanager
def exclusive_lock(path: Path, *, blocking: bool = False) -> Iterator[None]:
    """An OS-owned advisory lock, automatically released if its process exits."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a+b") as handle:
        flags = fcntl.LOCK_EX | (0 if blocking else fcntl.LOCK_NB)
        try:
            fcntl.flock(handle.fileno(), flags)
        except BlockingIOError as exc:
            raise RuntimeError(f"Another controller owns lock {path}") from exc
        try:
            yield
        finally:
            fcntl.flock(handle.fileno(), fcntl.LOCK_UN)


def append_jsonl(path: Path, value: Any) -> None:
    """Append one fsynced record. A corrupt/torn journal is never silently skipped."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = canonical_json(value) + b"\n"
    if path.with_name(path.name + ".repair_pending.json").exists():
        raise RuntimeError(f"Journal repair is incomplete: {path}; finish explicit recovery first")
    with exclusive_lock(path.with_name(path.name + ".lock"), blocking=True):
        if path.exists() and path.stat().st_size:
            with path.open("rb") as check:
                check.seek(-1, os.SEEK_END)
                if check.read(1) != b"\n":
                    raise RuntimeError(f"Torn journal tail: {path}; preserve and repair explicitly")
        with path.open("ab", buffering=0) as handle:
            remaining = memoryview(payload)
            while remaining:
                written = handle.write(remaining)
                if not written:
                    raise OSError(f"Short write appending {path}")
                remaining = remaining[written:]
            os.fsync(handle.fileno())
        _sync_directory(path.parent)


def read_jsonl(path: Path) -> list[dict[str, Any]]:
    path = Path(path)
    if path.with_name(path.name + ".repair_pending.json").exists():
        raise RuntimeError(f"Journal repair is incomplete: {path}; finish explicit recovery first")
    if not path.exists():
        return []
    rows: list[dict[str, Any]] = []
    with path.open("rb") as handle:
        for number, line in enumerate(handle, 1):
            if not line.endswith(b"\n"):
                raise RuntimeError(f"Torn journal {path}:{number}; explicit repair required")
            try:
                row = loads_json(line.decode("utf-8"))
            except (ValueError, UnicodeError) as exc:
                raise RuntimeError(f"Invalid journal {path}:{number}; preserve original bytes") from exc
            if not isinstance(row, dict):
                raise RuntimeError(f"Journal row is not an object: {path}:{number}")
            rows.append(row)
    return rows


def verify_baseline(root: Path) -> None:
    path = beneath(root, "Target/airbench94_muon.py")
    if file_hash(path) != BASELINE_SHA256:
        raise ValueError("Immutable Airbench baseline hash mismatch; launch is forbidden")


def source_identity(root: Path) -> dict[str, Any]:
    """Content revision works without Git and detects dirty/untracked preparation edits.

    Source, registry, schemas, dependency pins and experiment manifests are included.
    Results, data, caches, docs and agent runtime state are deliberately excluded.
    """
    root = Path(root).resolve()
    verify_baseline(root)
    relative_paths = {"Target/airbench94_muon.py"}
    for pattern in ("harmonic_swarm/**/*.py", "tests/**/*.py", "experiments/**/*.json", "schemas/*.json",
                    "requirements*.txt", "pyproject.toml", "baseline_config.json", "hypothesis_registry.json",
                    "reference_equations.md", "docs/sources/provenance.json", "Dockerfile.gpu", ".dockerignore", "budget.example.json"):
        for path in root.glob(pattern):
            if path.is_file():
                relative_paths.add(path.relative_to(root).as_posix())
    entries = {}
    for relative in sorted(relative_paths):
        path = beneath(root, relative)
        if (root / relative).is_symlink():
            raise ValueError(f"Source symlinks are forbidden: {relative}")
        entries[relative] = file_hash(path)
    return {"algorithm": "sha256-canonical-file-map-v1", "source_hash": object_hash(entries),
            "files": entries}


def verify_snapshot(snapshot: Path, identity: dict[str, Any]) -> dict[str, Any]:
    """Reject extra entries as well as altered bytes (not just source glob matches)."""
    snapshot = Path(snapshot)
    if snapshot.is_symlink():
        raise ValueError("Source snapshot root cannot be a symlink")
    expected_files = set(identity["files"]) | {"source_identity.json"}
    expected_dirs = {parent.as_posix() for relative in expected_files for parent in Path(relative).parents
                     if parent != Path(".")}
    files, directories = set(), set()
    for path in snapshot.rglob("*"):
        if path.is_symlink():
            raise ValueError("Source snapshot cannot contain symlinks")
        relative = path.relative_to(snapshot).as_posix()
        if path.is_file():
            files.add(relative)
        elif path.is_dir():
            directories.add(relative)
        else:
            raise ValueError("Source snapshot contains a non-regular entry")
    if files != expected_files or directories != expected_dirs:
        raise ValueError("Source snapshot namespace differs: extra or missing files/directories")
    if read_json(snapshot / "source_identity.json") != identity or source_identity(snapshot) != identity:
        raise ValueError("Source snapshot identity/content differs")
    return identity


def snapshot_sources(root: Path, destination: Path, identity: dict[str, Any]) -> None:
    """Freeze the exact execution inputs, detecting concurrent source changes."""
    root = Path(root).resolve()
    destination = validate_results_root(root, destination)
    destination.mkdir(parents=True, exist_ok=True)
    for relative, expected in identity["files"].items():
        source = beneath(root, relative)
        target = beneath(destination, relative)
        target.parent.mkdir(parents=True, exist_ok=True)
        if target.exists():
            if file_hash(target) != expected:
                raise ValueError(f"Existing source snapshot differs: {relative}")
        else:
            shutil.copyfile(source, target)
            with target.open("rb") as handle:
                os.fsync(handle.fileno())
            _sync_directory(target.parent)
        if file_hash(source) != expected or file_hash(target) != expected:
            raise ValueError(f"Source changed while snapshotting: {relative}")
    metadata = destination / "source_identity.json"
    if not metadata.exists():
        atomic_json(metadata, identity)
    elif read_json(metadata) != identity:
        raise ValueError("Existing snapshot identity differs")
    verify_snapshot(destination, identity)
    # Permissions deter accidental edits. Linux validation additionally monitors
    # mutation events, so a write+restore cannot evade the before/after hashes.
    for path in sorted(destination.rglob("*"), key=lambda item: len(item.parts), reverse=True):
        if path.is_symlink():
            raise ValueError("Source snapshot cannot contain symlinks")
        os.chmod(path, 0o555 if path.is_dir() else 0o444)
        if path.is_dir():
            _sync_directory(path)
        else:
            with path.open("rb") as handle:
                os.fsync(handle.fileno())
    os.chmod(destination, 0o555)
    _sync_directory(destination)
