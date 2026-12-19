"""Guard against stale workspace edits and partially applied file sets."""

from pathlib import Path

import pytest

from ggbot.bus.events import ToolCall
from ggbot.config import ToolConfig
from ggbot.tools.base import ToolContext
from ggbot.tools.loader import load_builtin_tools
from ggbot.tools.registry import ToolRegistry


def registry(*enabled, allowlist=None):
    config = ToolConfig(enabled=list(enabled), shell_allowlist=allowlist or [])
    tools = ToolRegistry(config)
    tools.register_many(load_builtin_tools(config))
    return tools


@pytest.fixture
def edit(tmp_path):
    tools = registry("file")

    async def run(**kwargs):
        return await tools.execute(ToolCall("patch-1", "apply_patch", kwargs), ToolContext(tmp_path))

    return run


async def test_no_duplicate_writers_and_shell_free_browsing(tmp_path):
    files = {"apply_patch", "read_file", "grep"}
    assert set(registry("file", "shell").list_tools()) == files | {"exec"}
    assert set(registry("file").list_tools()) == files | {"list_files"}
    assert set(registry("file", "shell", allowlist=["git status"]).list_tools()) == files | {"exec", "list_files"}
    assert registry("list_files", "exec").list_tools() == ["exec", "list_files"]
    assert registry("write_file", "edit_file").list_tools() == []
    assert not registry("file").validate(ToolCall("unknown", "read_file", {"path": "a", "typo": 0}))[0]
    (tmp_path / "docs").mkdir()
    (tmp_path / "docs/a.md").write_text("hello")
    tools = registry("file")
    ctx = ToolContext(tmp_path, mutation_scope="read_only")
    result = await tools.execute(ToolCall("list", "list_files", {"pattern": "*.md"}), ctx)
    assert result.output == str(Path("docs/a.md"))
    denied = await tools.execute(ToolCall("write", "apply_patch", {"path": "b", "content": "x"}), ctx)
    assert denied.is_error and not (tmp_path / "b").exists()


async def test_unique_edits_preserve_text_and_empty_files(edit, tmp_path):
    assert not (await edit(path="docs/new", content="")).is_error
    ctx = ToolContext(tmp_path)
    empty = await registry("file").execute(ToolCall("r", "read_file", {"path": "docs/new"}), ctx)
    assert not empty.is_error and empty.output == ""
    assert not (await edit(path="docs/new", patch="@@ -0,0 +1 @@\n+score=13")).is_error
    assert not (await edit(path="docs/new", old_text="13", new_text="14")).is_error
    assert (tmp_path / "docs/new").read_bytes() == b"score=14\n"


async def test_stale_patch_never_overwrites_updated_result(edit, tmp_path):
    target = tmp_path / "study.md"
    original = b"# Study\nDataset A\nacc=93\nend\n"
    target.write_bytes(original)
    result = await edit(path="study.md", patch=(
        "--- a/study.md\n+++ b/study.md\n@@ -1,4 +1,4 @@\n"
        " # Study\n Dataset A\n-acc=89\n+acc=91\n end\n"
    ))
    assert result.is_error and "mismatch" in result.output
    assert target.read_bytes() == original


@pytest.mark.parametrize("before,diff,after", [
    (b"one\ntwo\nthree\n", "@@ -1,2 +1,2 @@\n-one\n+ONE\n two\n", b"ONE\ntwo\nthree\n"),
    (b"a\r\nb\r\n", "@@ -1,2 +1,2 @@\n a\n-b\n+B\n", b"a\r\nB\r\n"),
    (b"a\nb", "-b\n+B\n", b"a\nB"),
    (b"a\nb\n", "@@ -2 +2 @@\n-b\n+B\n\\ No newline at end of file\n", b"a\nB"),
    (b"a", "@@ -1 +1 @@\n-a\n\\ No newline at end of file\n+b\n", b"b\n"),
    (b"a\nb\nc\n", "@@ -1,0 +2 @@\n+X\n@@ -3 +3,0 @@\n-c\n", b"a\nX\nb\n"),
    (b"x\nx\n", "@@ -2 +2 @@\n-x\n+y\n", b"x\ny\n"),
    (b"", "@@ -0,0 +1 @@\n+hello\n", b"hello\n"),
])
async def test_exact_hunks_and_line_endings(edit, tmp_path, before, diff, after):
    path = tmp_path / "note"
    path.write_bytes(before)
    path.chmod(0o750)
    mode = path.stat().st_mode
    result = await edit(path="note", patch=diff)
    assert not result.is_error, result.output
    assert path.read_bytes() == after and path.stat().st_mode == mode


@pytest.mark.parametrize("args", [
    {"content": "overwrite"},
    {"old_text": "x", "new_text": "ambiguous"},
    {"old_text": "x", "new_text": "y", "patch": "-x\n+y\n"},
    {"patch": "-x\n+y\n"},
    {"patch": "@@ -1 +1 @@\n-x\n+x\n"},
    {"patch": "@@ -1,2 +1,2 @@\n-x\n+y\n stale\n"},
    {"patch": "@@ -1,2 +1,2 @@\n-x\n+y\n"},
    {"patch": "@@ -1 +1 @@\n-x\n+y\n@@ -1 +1 @@\n-x\n+z\n"},
    {"patch": "--- a/other\n+++ b/other\n@@ -1 +1 @@\n-x\n+y\n"},
    {"patch": "--- a/file\n+++ /dev/null\n@@ -1 +0,0 @@\n-x\n"},
    {"patch": "@@ -1 +1 @@\n-x\n+y\ntrailing garbage\n"},
])
async def test_invalid_edits_have_no_effect(edit, tmp_path, args):
    target = tmp_path / "file"
    target.write_text("x\nx\n")
    result = await edit(path="file", **args)
    assert result.is_error
    assert target.read_text() == "x\nx\n"


_DIFF = (
    "--- a/keep\n+++ b/keep\n@@ -1 +1 @@\n-old\n+updated\n"
    "--- /dev/null\n+++ b/new.md\n@@ -0,0 +1 @@\n+# New\n"
    "--- a/remove\n+++ /dev/null\n@@ -1 +0,0 @@\n-delete me\n"
)


async def test_multifile_create_edit_delete_and_preflight(edit, tmp_path):
    (tmp_path / "keep").write_bytes(b"old\n")
    (tmp_path / "remove").write_bytes(b"changed\n")
    assert (await edit(patch=_DIFF)).is_error
    assert (tmp_path / "keep").read_bytes() == b"old\n"
    assert not (tmp_path / "new.md").exists()
    assert (tmp_path / "remove").read_bytes() == b"changed\n"
    (tmp_path / "remove").write_bytes(b"delete me\n")
    assert not (await edit(patch=_DIFF)).is_error
    assert (tmp_path / "keep").read_bytes() == b"updated\n"
    assert (tmp_path / "new.md").read_bytes() == b"# New\n"
    assert not (tmp_path / "remove").exists()


async def test_io_failure_rolls_back_prior_changes(edit, tmp_path, monkeypatch):
    (tmp_path / "keep").write_bytes(b"old\n")
    (tmp_path / "remove").write_bytes(b"delete me\n")
    unlink = Path.unlink

    def fail_delete(self, *args, **kwargs):
        if self == tmp_path / "remove":
            raise OSError("test publish error")
        return unlink(self, *args, **kwargs)

    monkeypatch.setattr(Path, "unlink", fail_delete)
    result = await edit(patch=_DIFF.replace("b/new.md", "b/nested/sub/new.md"))
    assert result.is_error and "test publish error" in result.output
    assert {p.name: p.read_bytes() for p in tmp_path.iterdir()} == {
        "keep": b"old\n", "remove": b"delete me\n",
    }


async def test_workspace_boundary_and_symlink_traversal(tmp_path):
    root = tmp_path / "workspace"
    root.mkdir()
    outside = tmp_path / "private.txt"
    outside.write_text("private")
    tools = registry("file")
    ctx = ToolContext(root)
    for name in ("../private.txt", str(outside)):
        result = await tools.execute(ToolCall("bad", "apply_patch", {"path": name, "content": "x"}), ctx)
        assert result.is_error
    try:
        (root / "link").symlink_to(outside)
    except OSError:
        pytest.skip("OS does not permit symlinks")
    result = await tools.execute(ToolCall("bad", "apply_patch", {"path": "link", "patch": "-private\n+x"}), ctx)
    assert result.is_error and outside.read_text() == "private"
    for name, args in (("grep", {"path": ".", "pattern": "private"}), ("list_files", {})):
        result = await tools.execute(ToolCall("read", name, args), ctx)
        assert "link" not in result.output
