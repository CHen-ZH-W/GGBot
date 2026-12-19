"""Strict UTF-8 workspace edits. Validate the entire change set before writing."""

from __future__ import annotations

import os
import re
import stat
import tempfile
from collections import deque
from contextlib import ExitStack
from dataclasses import dataclass
from pathlib import Path
from typing import Any

_HUNK = re.compile(r"@@ -(\d+)(?:,(\d+))? \+(\d+)(?:,(\d+))? @@(?: .*)?")
_NO_EOL = r"\ No newline at end of file"


def _target(root: Path, name: str) -> Path:
    rel = Path(name)
    if not rel.parts or rel.anchor or ".." in rel.parts or "\x00" in name:
        raise ValueError(f"Invalid workspace-relative file path: {name!r}")
    path = root
    for part in rel.parts:
        path = path / part
        if path.is_symlink():
            raise ValueError(f"Refusing to edit through a symbolic link: {name}")
    if not path.resolve().is_relative_to(root):
        raise ValueError("Path escapes workspace.")
    return path


def _read(path: Path) -> str | None:
    if path.is_symlink():
        raise ValueError(f"Refusing to edit a symbolic link: {path.name}")
    if not path.exists():
        return None
    if not path.is_file():
        raise ValueError(f"Expected a regular file: {path.name}")
    data = path.read_bytes()
    if b"\x00" in data:
        raise ValueError(f"Expected UTF-8 text: {path.name}")
    return data.decode("utf-8")


def _headers(lines: deque[str]) -> tuple[str, bool, bool]:
    old = lines.popleft()[4:].split("\t", 1)[0]
    if not lines or not lines[0].startswith("+++ "):
        raise ValueError("Missing +++ file header.")
    new = lines.popleft()[4:].split("\t", 1)[0]
    create, delete = old == "/dev/null", new == "/dev/null"
    if (create or old.startswith("a/")) and (delete or new.startswith("b/")):
        old = old.removeprefix("a/")
        new = new.removeprefix("b/")
    if not old or not new or (create and delete) or (not create and not delete and old != new):
        raise ValueError("A patch must create, edit or delete one path per header pair.")
    return (old if delete else new), create, delete


def _hunk(lines: deque[str], source: list[str], cursor: int, output: list[str]) -> tuple[int, bool, bool]:
    """Match both context and deletions. Only a headerless hunk uses text search."""
    match = _HUNK.fullmatch(lines[0])
    old: list[str] = []
    new: list[str] = []
    old_eof = new_eof = False
    if match:
        lines.popleft()
        old_start, old_count, new_start, new_count = (int(x or 1) for x in match.groups())
        # An empty range names the preceding line. Nonempty ranges are one-based.
        start = old_start - 1 if old_count else old_start
        destination = new_start - 1 if new_count else new_start
        if start < cursor or start > len(source) or destination != len(output) + start - cursor:
            raise ValueError("Invalid or overlapping hunk range.")
    while lines:
        if match and len(old) == old_count and len(new) == new_count:
            break
        line = lines.popleft()
        if not line or line[0] not in " +-":
            raise ValueError("Invalid patch line or hunk length.")
        no_eol = bool(lines and lines[0] == _NO_EOL)
        if no_eol:
            lines.popleft()
        if line[0] != "+":
            if old_eof:
                raise ValueError("Unexpected text after the old end of file.")
            old.append(line[1:])
            old_eof = no_eol
        if line[0] != "-":
            if new_eof:
                raise ValueError("Unexpected text after the new end of file.")
            new.append(line[1:])
            new_eof = no_eol
        if match and (len(old) > old_count or len(new) > new_count):
            raise ValueError("Hunk line counts do not match the header.")
    if match:
        if len(old) != old_count or len(new) != new_count:
            raise ValueError("Incomplete patch hunk.")
    else:
        if not old:
            raise ValueError("Insertion without context requires an @@ range.")
        positions = [i for i, line in enumerate(source)
                     if line == old[0] and source[i:i + len(old)] == old]
        if len(positions) != 1:
            raise ValueError("Patch context missing or ambiguous. Read the file and specify an @@ range.")
        start = positions[0]
    end = start + len(old)
    if source[start:end] != old:
        raise ValueError(f"Patch context mismatch at line {start + 1}. Re-read the file.")
    if (old_eof or new_eof) and end != len(source):
        raise ValueError("End-of-file marker before the last line.")
    output.extend(source[cursor:start])
    output.extend(new)
    return end, old_eof, new_eof


def _apply(text: str, lines: deque[str], *, headers: bool, delete: bool) -> str:
    newline = "\r\n" if "\r\n" in text else "\n"
    normalized = text.replace("\r\n", "\n")
    if newline == "\r\n" and "\n" in text.replace("\r\n", ""):
        raise ValueError("Mixed line endings. Use exact old_text and new_text.")
    source = normalized.split("\n") if normalized else []
    trailing = normalized.endswith("\n")
    if trailing:
        source.pop()
    output: list[str] = []
    cursor = 0
    if not lines or (headers and not _HUNK.fullmatch(lines[0])):
        raise ValueError("Missing unified diff hunk.")
    while True:
        cursor, old_eof, new_eof = _hunk(lines, source, cursor, output)
        if old_eof and trailing:
            raise ValueError("Old end-of-file marker disagrees with the file.")
        if not lines or not lines[0].startswith("@@"):
            break
        if old_eof or new_eof or not _HUNK.fullmatch(lines[0]):
            raise ValueError("Invalid hunk after end of file.")
    output.extend(source[cursor:])
    if delete and output:
        raise ValueError("File deletion must remove the complete original text.")
    if output and not new_eof and (trailing or not text or old_eof):
        output.append("")
    return newline.join(output)


@dataclass(frozen=True)
class _Change:
    path: Path
    before: str | None
    after: str | None
    mode: int


def _plan(root: Path, arguments: dict[str, Any]) -> list[_Change]:
    if set(arguments) not in (
        {"path", "content"}, {"path", "old_text", "new_text"}, {"path", "patch"}, {"patch"},
    ) or not all(isinstance(value, str) for value in arguments.values()):
        raise ValueError("Supply a unified diff or a single file creation or replacement.")
    explicit = arguments.get("path")
    diff = arguments.get("patch")
    lines = deque(diff.replace("\r\n", "\n").split("\n") if diff is not None else [])
    if lines and lines[-1] == "":
        lines.pop()
    changes = []
    seen: set[Path] = set()
    while True:
        headers = bool(lines and lines[0].startswith("--- "))
        if headers:
            name, create, delete = _headers(lines)
            if explicit is not None and (changes or Path(name) != Path(explicit)):
                raise ValueError("File header disagrees with path. Omit path for a multi-file diff.")
        elif explicit and not changes:
            name, create, delete = explicit, "content" in arguments, False
        else:
            raise ValueError("Supply a relative path or paired --- and +++ headers.")
        path = _target(root, name)
        if path in seen:
            raise ValueError(f"Repeated file: {name}. Use multiple hunks in one diff.")
        if any(path in other.parents or other in path.parents for other in seen):
            raise ValueError("A patch cannot target both a file and its descendant.")
        seen.add(path)
        before = _read(path)
        if create and before is not None:
            raise ValueError(f"File already exists: {name}. Read it before editing.")
        if not create and before is None:
            raise ValueError(f"File not found: {name}")
        if diff is not None:
            updated = _apply(before or "", lines, headers=headers, delete=delete)
            after = None if delete else updated
        elif create:
            after = arguments["content"]
        else:
            old = arguments["old_text"]
            if not old or old not in before:
                raise ValueError(f"old_text not found in {name}.")
            if before.find(old) != before.rfind(old):
                raise ValueError(f"Ambiguous old_text in {name}. Include more context.")
            after = before.replace(old, arguments["new_text"], 1)
        if before == after:
            raise ValueError(f"No change to {name}.")
        if after is not None and "\x00" in after:
            raise ValueError("Only UTF-8 text can be patched.")
        mode = stat.S_IMODE(path.stat().st_mode) & 0o777 if before is not None else 0o600
        changes.append(_Change(path, before, after, mode))
        if not lines:
            return changes


def _publish(path: Path, text: str | None, mode: int, create: bool) -> None:
    if text is None:
        path.unlink()
        return
    fd, tmp = tempfile.mkstemp(dir=path.parent)
    try:
        with os.fdopen(fd, "wb") as out:
            out.write(text.encode("utf-8"))
        os.chmod(tmp, mode)
        if create:
            os.link(tmp, path)
        else:
            os.replace(tmp, path)
    finally:
        Path(tmp).unlink(missing_ok=True)


def _restore(root: Path, change: _Change) -> None:
    # Avoid undoing a third party's edit after a later file failed to publish.
    path = _target(root, str(change.path.relative_to(root)))
    if _read(path) != change.after:
        raise ValueError(f"Rollback stopped at externally modified file: {path.name}")
    _publish(path, change.before, change.mode, change.after is None)


def apply_changes(workspace: Path, arguments: dict[str, Any]) -> list[str]:
    """Preflight all files, publish per path and roll back on ordinary I/O errors."""
    root = workspace.resolve()
    changes = _plan(root, arguments)
    with ExitStack() as rollback:
        for change in changes:
            name = str(change.path.relative_to(root))
            if _read(_target(root, name)) != change.before:
                raise ValueError(f"Concurrent edit to {name}. Re-read the file.")
            if change.before is None:
                missing = []
                parent = change.path.parent
                while not parent.exists():
                    missing.append(parent)
                    parent = parent.parent
                for folder in reversed(missing):
                    folder.mkdir()
                    rollback.callback(folder.rmdir)
            _publish(change.path, change.after, change.mode, change.before is None)
            rollback.callback(_restore, root, change)
        rollback.pop_all()
    return [str(change.path.relative_to(root)) for change in changes]
