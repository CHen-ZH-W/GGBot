"""Shell / command execution tool with safety guardrails."""

from __future__ import annotations

import asyncio
import logging
import os
import platform
import re
import shlex
import signal
import subprocess
import threading
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from ggbot.bus.events import ToolResult
from ggbot.config import ToolConfig
from ggbot.tools.base import Tool, ToolContext

logger = logging.getLogger(__name__)

# Patterns that indicate destructive / dangerous commands
_DANGEROUS_PATTERNS = [
    re.compile(r"rm\s+-rf\s+[/~]"),
    re.compile(r"mkfs"),
    re.compile(r"dd\s+if=/dev/zero"),
    re.compile(r":\(\)\{\s*:\|:\&\s*\};:"),  # fork bomb
    re.compile(r">\s*/dev/sd[a-z]"),
    re.compile(r"curl\s+.*\|\s*(sh|bash)"),  # pipe curl to shell
    re.compile(r"wget\s+.*\|\s*(sh|bash)"),  # pipe wget to shell
]


@dataclass(frozen=True)
class _ShellSpec:
    argv_prefix: tuple[str, ...]
    environment: str


@dataclass(frozen=True)
class _CommandOutcome:
    returncode: int | None
    stdout: bytes
    stderr: bytes
    timed_out: bool = False
    cleanup_error: str = ""


def _contains_token(command: str, token: str) -> bool:
    """Check if *token* appears as a whole word in *command*.

    Splits command on whitespace and common shell metacharacters
    so that ``r m`` does not match ``rm``.
    """
    def tokens(value: str) -> list[str]:
        try:
            lexer = shlex.shlex(value, posix=True, punctuation_chars=True)
            lexer.whitespace_split = True
            return list(lexer)
        except ValueError:
            return re.split(r"[\s;|&<>()`$]+", value)

    parts = tokens(command)
    wanted = tokens(token.strip())
    return bool(token.strip()) and any(
        parts[index:index + len(wanted)] == wanted
        for index in range(len(parts))
    )


def _shell_spec() -> _ShellSpec:
    """Return the exact shell contract used by :class:`ExecTool`."""
    if os.name == "nt":
        executable = os.environ.get("COMSPEC", "").strip() or "cmd.exe"
        return _ShellSpec(
            argv_prefix=(executable, "/d", "/s", "/c"),
            environment=f"Windows ({platform.system() or 'Windows'}) cmd.exe: {executable}",
        )
    executable = "/bin/sh"
    system = platform.system() or "POSIX"
    return _ShellSpec(
        argv_prefix=(executable, "-c"),
        environment=f"{system} POSIX shell: {executable}",
    )


def shell_environment() -> str:
    """Human-readable OS and shell used by ``exec`` at runtime."""
    return _shell_spec().environment


def _exception_text(exc: BaseException) -> str:
    """Never turn an exception such as ``ProcessLookupError()`` into blank text."""
    message = str(exc).strip()
    return f"{type(exc).__name__}: {message}" if message else type(exc).__name__


def _terminate_posix_process_tree(proc: subprocess.Popen[bytes]) -> str:
    errors: list[str] = []
    try:
        os.killpg(proc.pid, signal.SIGTERM)
    except ProcessLookupError:
        return ""
    except Exception as exc:  # pragma: no cover - platform/permission specific
        errors.append(_exception_text(exc))

    # Give cooperative children a short chance to exit, then kill any process
    # still in the dedicated group. The group was created by start_new_session.
    time.sleep(0.2)
    try:
        os.killpg(proc.pid, signal.SIGKILL)
    except ProcessLookupError:
        pass
    except Exception as exc:  # pragma: no cover - platform/permission specific
        errors.append(_exception_text(exc))
    try:
        proc.wait(timeout=2)
    except subprocess.TimeoutExpired:
        errors.append("process group did not exit after SIGKILL")
    except Exception as exc:  # pragma: no cover - defensive
        errors.append(_exception_text(exc))
    return "; ".join(errors)


def _terminate_windows_process_tree(proc: subprocess.Popen[bytes]) -> str:
    errors: list[str] = []
    try:
        completed = subprocess.run(
            ["taskkill.exe", "/PID", str(proc.pid), "/T", "/F"],
            stdout=subprocess.DEVNULL,
            stderr=subprocess.PIPE,
            check=False,
            timeout=5,
        )
        if completed.returncode != 0 and proc.poll() is None:
            detail = completed.stderr.decode("utf-8", errors="replace").strip()
            errors.append(detail or f"taskkill exited with code {completed.returncode}")
    except Exception as exc:  # pragma: no cover - exercised on Windows
        errors.append(_exception_text(exc))
        try:
            proc.kill()
        except ProcessLookupError:
            pass
        except Exception as kill_exc:
            errors.append(_exception_text(kill_exc))
    try:
        proc.wait(timeout=2)
    except subprocess.TimeoutExpired:  # pragma: no cover - exercised on Windows
        errors.append("process tree did not exit after taskkill")
    except Exception as exc:  # pragma: no cover - defensive
        errors.append(_exception_text(exc))
    return "; ".join(errors)


def _start_command(
    command: str | list[str],
    *,
    workspace: Path,
    spec: _ShellSpec,
) -> subprocess.Popen[bytes]:
    """Create the process on the event-loop thread.

    On POSIX, forking from a worker thread can deadlock on inherited library
    locks before the child reaches ``exec``. Only pipe communication is moved
    to a worker thread below.
    """
    popen_kwargs: dict[str, Any] = {
        "cwd": str(workspace),
        "stdout": subprocess.PIPE,
        "stderr": subprocess.PIPE,
    }
    if os.name == "nt":
        popen_kwargs["creationflags"] = subprocess.CREATE_NEW_PROCESS_GROUP
    else:
        popen_kwargs["start_new_session"] = True
    argv = command if isinstance(command, list) else [*spec.argv_prefix, command]
    return subprocess.Popen(argv, **popen_kwargs)


def _drain_pipe(
    pipe: Any,
    output: list[bytes],
    errors: list[str],
) -> None:
    try:
        output.append(pipe.read() or b"")
    except Exception as exc:  # pragma: no cover - defensive
        errors.append(_exception_text(exc))


async def _collect_command(
    proc: subprocess.Popen[bytes],
    *,
    timeout: int,
) -> _CommandOutcome:
    """Drain pipes in threads while polling/reaping the child on the main thread.

    Some Python/sandbox combinations deadlock when either ``Popen`` or
    ``Popen.communicate`` performs process-management work from a worker thread.
    Reader threads only consume bytes; ``poll`` and timeout cleanup stay on the
    event-loop thread and do not depend on asyncio's child watcher.
    """
    stdout_parts: list[bytes] = []
    stderr_parts: list[bytes] = []
    reader_errors: list[str] = []
    readers = [
        threading.Thread(
            target=_drain_pipe,
            args=(proc.stdout, stdout_parts, reader_errors),
            daemon=True,
            name=f"ggbot-exec-stdout-{proc.pid}",
        ),
        threading.Thread(
            target=_drain_pipe,
            args=(proc.stderr, stderr_parts, reader_errors),
            daemon=True,
            name=f"ggbot-exec-stderr-{proc.pid}",
        ),
    ]
    for reader in readers:
        reader.start()

    deadline = asyncio.get_running_loop().time() + timeout
    timed_out = False
    cleanup_error = ""
    try:
        while proc.poll() is None:
            remaining = deadline - asyncio.get_running_loop().time()
            if remaining <= 0:
                timed_out = True
                cleanup_error = (
                    _terminate_windows_process_tree(proc)
                    if os.name == "nt"
                    else _terminate_posix_process_tree(proc)
                )
                break
            await asyncio.sleep(min(0.05, remaining))
    except asyncio.CancelledError:
        cleanup_error = (
            _terminate_windows_process_tree(proc)
            if os.name == "nt"
            else _terminate_posix_process_tree(proc)
        )
        raise
    finally:
        for reader in readers:
            reader.join(timeout=2)
            if reader.is_alive():
                reader_errors.append(
                    f"{reader.name} remained open after process cleanup"
                )

    cleanup_error = "; ".join(
        filter(None, [cleanup_error, *reader_errors])
    )
    return _CommandOutcome(
        proc.returncode,
        b"".join(stdout_parts),
        b"".join(stderr_parts),
        timed_out=timed_out,
        cleanup_error=cleanup_error,
    )


class ExecTool(Tool):
    """Execute a shell command inside the workspace directory."""

    def __init__(self, config: ToolConfig | None = None) -> None:
        self.config = config or ToolConfig()

    @property
    def name(self) -> str:
        return "exec"

    description = (
        "Run non-interactive commands from the workspace. Prefer read-only commands. "
        "Windows uses cmd.exe. Linux/macOS use /bin/sh."
    )
    parameters = {
        "type": "object",
        "properties": {
            "command": {"type": "string"},
            "timeout": {"type": "integer", "description": "Seconds, max 120", "default": 30},
        },
        "required": ["command"],
        "additionalProperties": False,
    }

    @property
    def exclusive(self) -> bool:
        """Commands run serially to avoid side-effect races."""
        return True

    async def execute(self, arguments: dict[str, Any], ctx: ToolContext) -> ToolResult:
        command = str(arguments.get("command", ""))
        if not command.strip():
            return _error("Empty command.", self.name)
        try:
            timeout = max(1, min(int(arguments.get("timeout", 30)), 120))
        except (TypeError, ValueError) as exc:
            return _error(f"Invalid timeout: {_exception_text(exc)}", self.name)

        for pattern in _DANGEROUS_PATTERNS:
            if pattern.search(command):
                return _error(
                    f"Command matches dangerous pattern: {pattern.pattern}",
                    self.name,
                )

        for pattern in self.config.shell_blocklist:
            if _contains_token(command, pattern):
                return _error(
                    f"Command blocked by safety policy: contains '{pattern}'",
                    self.name,
                )

        execution_command: str | list[str] = command
        if self.config.shell_allowlist:
            # A prefix allowlist must never authorize a second shell command,
            # substitution, or redirect. Execute parsed argv without a shell.
            if any(char in command for char in "|&;<>\n\r`$"):
                return _error("Shell composition is disabled by shellAllowlist.", self.name)
            try:
                argv = shlex.split(command)
                prefixes = [shlex.split(item) for item in self.config.shell_allowlist]
            except ValueError as exc:
                return _error(f"Invalid command or shellAllowlist: {exc}", self.name)
            if not any(prefix and argv[:len(prefix)] == prefix for prefix in prefixes):
                return _error("Command blocked: it is not in shellAllowlist.", self.name)
            execution_command = argv

        spec = _shell_spec()
        proc: subprocess.Popen[bytes] | None = None
        try:
            proc = _start_command(execution_command, workspace=ctx.workspace, spec=spec)
            outcome = await _collect_command(
                proc,
                timeout=timeout,
            )
        except Exception as exc:
            logger.exception("Shell command failed: %s", command)
            cleanup_error = ""
            if proc is not None:
                try:
                    if proc.poll() is None:
                        cleanup_error = (
                            _terminate_windows_process_tree(proc)
                            if os.name == "nt"
                            else _terminate_posix_process_tree(proc)
                        )
                except Exception as cleanup_exc:  # pragma: no cover - defensive
                    cleanup_error = _exception_text(cleanup_exc)
            cleanup_note = f" Cleanup warning: {cleanup_error}." if cleanup_error else ""
            return _error(
                f"Command execution failed ({spec.environment}): "
                f"{_exception_text(exc)}.{cleanup_note}",
                self.name,
            )

        out = outcome.stdout.decode("utf-8", errors="replace").strip()
        err = outcome.stderr.decode("utf-8", errors="replace").strip()
        if outcome.timed_out:
            detail = (
                f"Command timed out after {timeout} seconds. "
                f"The process tree was terminated. Shell environment: {spec.environment}."
            )
            if outcome.cleanup_error:
                detail += f" Cleanup warning: {outcome.cleanup_error}."
            if err:
                detail += f"\nstderr:\n{err}"
            if out:
                detail += f"\nstdout:\n{out}"
            return _error(detail, self.name)

        if outcome.returncode != 0:
            output = (
                f"Exit code {outcome.returncode}\n"
                f"Shell environment: {spec.environment}\n"
            )
            if err:
                output += f"stderr:\n{err}\n"
            if out:
                output += f"stdout:\n{out}"
            return _error(output.strip(), self.name)

        output = out
        if err:
            output += f"\nstderr:\n{err}"
        return ToolResult(
            tool_call_id="",
            name=self.name,
            output=output.strip(),
            is_error=False,
        )


def _error(msg: str, tool_name: str = "exec") -> ToolResult:
    output = str(msg).strip() or "Unknown execution error."
    return ToolResult(tool_call_id="", name=tool_name, output=output, is_error=True)
