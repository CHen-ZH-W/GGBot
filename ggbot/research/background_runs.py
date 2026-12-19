"""Durable lifecycle and recovery for research background agent runs."""

from __future__ import annotations

import json
import logging
import os
import threading
import uuid
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Any

from ggbot.bus.events import InboundMessage

logger = logging.getLogger(__name__)


_WATCHER_REPORT_TOOLS = frozenset({
    "watcher_report_prepare_run",
    "watcher_report_save",
})
_WATCHER_MONITOR_TOOLS = frozenset({
    "watcher_monitor_prepare_run",
    "watcher_monitor_record_run",
    "web_search",
    "web_fetch",
})
_WATCHER_MONITOR_SOURCE_TOOLS = frozenset({"watcher_fetch"})
_WATCHER_MONITOR_INGEST_TOOLS = frozenset({
    "paper_list",
    "paper_ingest",
})
_DEEPRESEARCH_TOOLS = frozenset({
    "deepresearch_context",
    "deepresearch_plan_save",
    "deepresearch_task_update",
    "deepresearch_scheduler_status",
    "deepresearch_run_ready",
    "deepresearch_evidence_record",
    "deepresearch_claim_record",
    "deepresearch_verification_record",
    "deepresearch_verify_claims",
    "deepresearch_verified_claim_pool",
    "deepresearch_report",
    "deepresearch_memory_writeback",
    "paper_search",
    "paper_read",
    "web_search",
    "web_fetch",
})


def _now() -> str:
    return datetime.now(UTC).isoformat()


def _parse_time(value: Any) -> datetime | None:
    text = str(value or "").strip()
    if not text:
        return None
    try:
        parsed = datetime.fromisoformat(text.replace("Z", "+00:00"))
    except ValueError:
        return None
    if parsed.tzinfo is None:
        parsed = parsed.replace(tzinfo=UTC)
    return parsed.astimezone(UTC)


def _error_text(error: Any) -> str:
    text = str(error or "").strip()
    return text or "background agent stopped before the durable completion checkpoint"


class DurableBackgroundRunManager:
    """Persist attempts and replay only unfinished research background work.

    AgentLoop remains the executor.  This manager owns delivery-independent
    lifecycle state, checks business completion from Watcher/Deep Research
    durable artifacts, and republishes retryable attempts from Heartbeat.
    """

    TERMINAL_STATUSES = {"completed", "failed", "cancelled"}

    def __init__(
        self,
        workspace: Path,
        *,
        watcher_workspace: Any = None,
        workflow_workspace: Any = None,
        max_attempts: int = 3,
        retry_base_seconds: float = 15.0,
        retry_max_seconds: float = 300.0,
    ) -> None:
        self.workspace = Path(workspace)
        self.watcher_workspace = watcher_workspace
        self.workflow_workspace = workflow_workspace
        self.max_attempts = max(1, int(max_attempts))
        self.retry_base_seconds = max(0.0, float(retry_base_seconds))
        self.retry_max_seconds = max(
            self.retry_base_seconds,
            float(retry_max_seconds),
        )
        self._path = self.workspace / "research" / "background_runs.json"
        self._lock = threading.RLock()
        self._runs = self._load()
        self._restore_interrupted_attempts()
        self._adopt_orphaned_deepresearch_runs()

    # ------------------------------------------------------------------
    # Gateway / AgentLoop integration
    # ------------------------------------------------------------------

    def prepare_message(self, inbound: InboundMessage) -> InboundMessage | None:
        """Attach a durable execution id, suppressing duplicate delivery."""
        kind, target_id = self._kind_and_target(inbound.metadata)
        if not kind:
            return inbound

        with self._lock:
            execution_id = str(
                inbound.metadata.get("background_execution_id", "")
            ).strip()
            record = self._find(execution_id) if execution_id else None
            if record is None:
                dedupe_key = self._dedupe_key(inbound, kind, target_id)
                record = self._find_by_dedupe_key(dedupe_key)
                if record is not None:
                    status = str(record.get("status", ""))
                    if status in {"queued", "running", "completed"}:
                        return None
                    if status == "retry_wait":
                        # A manual resume may expedite a persisted retry.  Cron
                        # redelivery of the same slot remains idempotent.
                        if not inbound.metadata.get("manual_run"):
                            return None
                    else:
                        record = None

            if record is None:
                execution_id = f"bg_{uuid.uuid4().hex[:16]}"
                dedupe_key = self._dedupe_key(inbound, kind, target_id)
                record = {
                    "execution_id": execution_id,
                    "dedupe_key": dedupe_key,
                    "kind": kind,
                    "target_id": target_id,
                    "status": "queued",
                    "attempts": 0,
                    "max_attempts": self.max_attempts,
                    "last_error": "",
                    "completion_detail": "",
                    "next_retry_at": "",
                    "channel": inbound.channel,
                    "chat_id": inbound.chat_id,
                    "session_key": inbound.session_key or "",
                    "text": inbound.text,
                    "metadata": self._json_dict(inbound.metadata),
                    "checkpoint": self._owner_checkpoint(inbound.metadata),
                    "attempt_history": [],
                    "events": [],
                    "created_at": _now(),
                    "updated_at": _now(),
                    "completed_at": "",
                }
                self._runs.append(record)
                self._event(record, "queued", "background message persisted")
            else:
                execution_id = str(record["execution_id"])
                record["status"] = "queued"
                record["next_retry_at"] = ""
                record["updated_at"] = _now()
                self._event(record, "queued", "retry message queued")

            inbound.metadata["background_execution_id"] = execution_id
            inbound.metadata["background_attempt"] = int(record.get("attempts", 0)) + 1
            record["metadata"] = self._json_dict(inbound.metadata)
            record["text"] = inbound.text
            self._sync_owner(record)
            self._save()
        return inbound

    def delivery_rejected(self, inbound: InboundMessage, error: str) -> None:
        """A queue refusal did not start an attempt. Leave a durable retry."""
        with self._lock:
            record = self._find(str(inbound.metadata.get("background_execution_id", "")))
            if record is not None and record.get("status") == "queued":
                self._schedule_retry(record, error)
                self._sync_owner(record)
                self._save()

    async def on_run_started(self, inbound: InboundMessage) -> None:
        execution_id = str(
            inbound.metadata.get("background_execution_id", "")
        ).strip()
        if not execution_id:
            return
        with self._lock:
            record = self._find(execution_id)
            if record is None:
                return
            now = _now()
            record["status"] = "running"
            record["completion_detail"] = ""
            record["attempts"] = int(record.get("attempts", 0)) + 1
            record["started_at"] = record.get("started_at") or now
            record["last_attempt_started_at"] = now
            record["updated_at"] = now
            record.setdefault("attempt_history", []).append({
                "attempt": record["attempts"],
                "status": "running",
                "started_at": now,
                "finished_at": "",
                "error": "",
            })
            self._event(record, "running", f"attempt {record['attempts']} started")
            self._sync_owner(record)
            self._save()

    async def on_run_finished(
        self,
        inbound: InboundMessage,
        result: Any = None,
        lifecycle_error: str = "",
    ) -> None:
        execution_id = str(
            inbound.metadata.get("background_execution_id", "")
        ).strip()
        if not execution_id:
            return
        with self._lock:
            record = self._find(execution_id)
            if record is None:
                return
            completion, completion_error = self._owner_outcome(record)
            stop_reason = getattr(getattr(result, "stop_reason", None), "value", "")
            result_error = getattr(result, "error", "")
            error = _error_text(
                lifecycle_error
                or result_error
                or completion_error
                or (f"agent stopped with {stop_reason}" if stop_reason != "completed" else "")
            )
            if completion == "completed":
                self._complete(record, completion_error)
            elif completion == "failed":
                self._fail(record, error, retry=False)
            else:
                self._fail(record, error, retry=True)
            self._sync_owner(record)
            self._save()

    async def retry_due(self, gateway: Any) -> int:
        """Republish due attempts after first checking durable completion."""
        now = datetime.now(UTC)
        due_ids: list[str] = []
        with self._lock:
            for record in self._runs:
                if record.get("status") != "retry_wait":
                    continue
                completion, completion_error = self._owner_outcome(record)
                if completion == "completed":
                    self._complete(record, completion_error)
                    self._sync_owner(record)
                    continue
                if completion == "failed":
                    self._fail(record, completion_error, retry=False)
                    self._sync_owner(record)
                    continue
                retry_at = _parse_time(record.get("next_retry_at"))
                if retry_at is None or retry_at <= now:
                    due_ids.append(str(record["execution_id"]))
            self._save()

        published = 0
        for execution_id in due_ids:
            with self._lock:
                record = self._find(execution_id)
                if record is None or record.get("status") != "retry_wait":
                    continue
                if int(record.get("attempts", 0)) >= int(record.get("max_attempts", 1)):
                    self._fail(record, record.get("last_error", ""), retry=False)
                    self._sync_owner(record)
                    self._save()
                    continue
                inbound = self._retry_message(record)
                record["status"] = "queued"
                record["next_retry_at"] = ""
                record["updated_at"] = _now()
                self._event(record, "queued", "durable retry republished")
                self._sync_owner(record)
                self._save()
            try:
                if await gateway.publish(inbound) is not False:
                    published += 1
            except Exception as exc:
                logger.exception("Failed to republish background run %s", execution_id)
                with self._lock:
                    record = self._find(execution_id)
                    if record is not None:
                        self._schedule_retry(record, self._exception_text(exc))
                        self._sync_owner(record)
                        self._save()
        return published

    # ------------------------------------------------------------------
    # Read API
    # ------------------------------------------------------------------

    def list_runs(self, *, kind: str = "", limit: int = 100) -> list[dict[str, Any]]:
        with self._lock:
            rows = self._runs
            if kind:
                rows = [row for row in rows if str(row.get("kind", "")).startswith(kind)]
            rows = sorted(rows, key=lambda row: str(row.get("created_at", "")), reverse=True)
            return json.loads(json.dumps(rows[: max(1, int(limit))], ensure_ascii=False))

    def get_run(self, execution_id: str) -> dict[str, Any] | None:
        with self._lock:
            record = self._find(execution_id)
            if record is None:
                return None
            return json.loads(json.dumps(record, ensure_ascii=False))

    def execution_policy(self, inbound: InboundMessage) -> dict[str, Any] | None:
        """Return the tools allowed by the verified Watcher or Deep Research record."""
        execution_id = str(
            inbound.metadata.get("background_execution_id", "")
        ).strip()
        kind, target_id = self._kind_and_target(inbound.metadata)
        if not execution_id or not kind or not target_id:
            return None

        with self._lock:
            record = self._find(execution_id)
            if record is None or record.get("status") not in {"queued", "running"}:
                return None
            if record.get("kind") != kind or str(record.get("target_id", "")) != target_id:
                return None
            if str(record.get("channel", "")) != inbound.channel:
                return None
            if str(record.get("chat_id", "")) != inbound.chat_id:
                return None

            tools: set[str]
            if kind == "watcher_report":
                if target_id not in {"daily", "weekly", "monthly"}:
                    return None
                tools = set(_WATCHER_REPORT_TOOLS)
                bindings = {"report_type": target_id}
            elif kind == "watcher_monitor":
                tools = set(_WATCHER_MONITOR_TOOLS)
                bindings = {"task_id": target_id}
                task = None
                if self.watcher_workspace is not None:
                    get_task = getattr(self.watcher_workspace, "get_monitor_task", None)
                    if callable(get_task):
                        task = get_task(target_id)
                if isinstance(task, dict):
                    if not task.get("target_urls"):
                        tools.update(_WATCHER_MONITOR_SOURCE_TOOLS)
                    if task.get("auto_ingest"):
                        tools.update(_WATCHER_MONITOR_INGEST_TOOLS)
            elif kind == "deepresearch":
                tools = set(_DEEPRESEARCH_TOOLS)
                bindings = {"run_id": target_id}
            else:
                return None

        return {
            "kind": kind,
            "mutation_scope": "write",
            "tool_names": sorted(tools),
            "tool_bindings": bindings,
        }

    # ------------------------------------------------------------------
    # State transitions
    # ------------------------------------------------------------------

    def _complete(self, record: dict[str, Any], detail: str = "") -> None:
        now = _now()
        record["status"] = "completed"
        record["last_error"] = ""
        record["completion_detail"] = str(detail or "").strip()
        record["next_retry_at"] = ""
        record["completed_at"] = now
        record["updated_at"] = now
        self._close_attempt(record, "completed", "")
        self._event(record, "completed", "durable business completion confirmed")

    def _fail(self, record: dict[str, Any], error: Any, *, retry: bool) -> None:
        error_text = _error_text(error)
        self._close_attempt(record, "failed", error_text)
        if retry and int(record.get("attempts", 0)) < int(record.get("max_attempts", 1)):
            self._schedule_retry(record, error_text)
            return
        now = _now()
        record["status"] = "failed"
        record["last_error"] = error_text
        record["completion_detail"] = ""
        record["next_retry_at"] = ""
        record["completed_at"] = now
        record["updated_at"] = now
        self._event(record, "failed", error_text)

    def _schedule_retry(self, record: dict[str, Any], error: Any) -> None:
        attempts = max(1, int(record.get("attempts", 0)))
        delay = min(self.retry_max_seconds, self.retry_base_seconds * (2 ** (attempts - 1)))
        retry_at = datetime.now(UTC) + timedelta(seconds=delay)
        record["status"] = "retry_wait"
        record["last_error"] = _error_text(error)
        record["completion_detail"] = ""
        record["next_retry_at"] = retry_at.isoformat()
        record["updated_at"] = _now()
        self._event(
            record,
            "retry_wait",
            f"retry after {delay:g}s: {record['last_error']}",
        )

    def _close_attempt(self, record: dict[str, Any], status: str, error: str) -> None:
        history = record.setdefault("attempt_history", [])
        if not history or history[-1].get("status") != "running":
            return
        history[-1]["status"] = status
        history[-1]["finished_at"] = _now()
        history[-1]["error"] = error

    def _restore_interrupted_attempts(self) -> None:
        changed = False
        for record in self._runs:
            if record.get("status") not in {"queued", "running"}:
                continue
            self._close_attempt(
                record,
                "interrupted",
                "process restarted before a terminal checkpoint",
            )
            record["status"] = "retry_wait"
            record["last_error"] = "process restarted before a terminal checkpoint"
            record["next_retry_at"] = _now()
            record["updated_at"] = _now()
            self._event(record, "retry_wait", record["last_error"])
            self._sync_owner(record)
            changed = True
        if changed:
            self._save()

    def _adopt_orphaned_deepresearch_runs(self) -> None:
        if self.workflow_workspace is None:
            return
        changed = False
        for run in self.workflow_workspace.list_runs(limit=1000):
            if run.get("status") not in {"running", "needs_repair"}:
                continue
            run_id = str(run.get("run_id", ""))
            if any(
                row.get("kind") == "deepresearch"
                and row.get("target_id") == run_id
                and row.get("status") not in self.TERMINAL_STATUSES
                for row in self._runs
            ):
                continue
            execution_id = f"bg_{uuid.uuid4().hex[:16]}"
            metadata = {
                "is_workflow": True,
                "workflow_type": "deepresearch",
                "background_run": True,
                "ephemeral_session": True,
                "suppress_response": True,
                "suppress_stream": True,
                "suppress_progress": True,
                "deepresearch_run_id": run_id,
                "background_execution_id": execution_id,
                "recovered_after_restart": True,
            }
            record = {
                "execution_id": execution_id,
                "dedupe_key": f"deepresearch:{run_id}",
                "kind": "deepresearch",
                "target_id": run_id,
                "status": "retry_wait",
                "attempts": 0,
                "max_attempts": self.max_attempts,
                "last_error": "adopted unfinished Deep Research run after restart",
                "completion_detail": "",
                "next_retry_at": _now(),
                "channel": "webui",
                "chat_id": f"deepresearch-{run_id}",
                "session_key": "",
                "text": "",
                "metadata": metadata,
                "checkpoint": {},
                "attempt_history": [],
                "events": [],
                "created_at": str(run.get("created_at", "")) or _now(),
                "updated_at": _now(),
                "completed_at": "",
            }
            self._event(record, "retry_wait", record["last_error"])
            self._runs.append(record)
            self._sync_owner(record)
            changed = True
        if changed:
            self._save()

    # ------------------------------------------------------------------
    # Workflow-specific completion / resume
    # ------------------------------------------------------------------

    def _owner_checkpoint(self, metadata: dict[str, Any]) -> dict[str, Any]:
        if self.watcher_workspace is None:
            return {}
        checkpoint = getattr(self.watcher_workspace, "background_checkpoint", None)
        if not callable(checkpoint):
            return {}
        return self._json_dict(checkpoint(metadata))

    def _owner_outcome(self, record: dict[str, Any]) -> tuple[str, str]:
        kind = str(record.get("kind", ""))
        if kind == "deepresearch" and self.workflow_workspace is not None:
            run = self.workflow_workspace.get_run(str(record.get("target_id", "")))
            if run is None:
                return "failed", "Deep Research run no longer exists"
            status = str(run.get("status", ""))
            if status == "completed":
                return "completed", ""
            if status == "failed":
                return "failed", str(run.get("summary", "")) or "workflow marked failed"
            return "", ""
        if kind.startswith("watcher_") and self.watcher_workspace is not None:
            outcome = getattr(self.watcher_workspace, "background_outcome", None)
            if callable(outcome):
                return outcome(record.get("metadata", {}), record.get("checkpoint", {}))
        return "", ""

    def _sync_owner(self, record: dict[str, Any]) -> None:
        kind = str(record.get("kind", ""))
        owner = self.workflow_workspace if kind == "deepresearch" else self.watcher_workspace
        update = getattr(owner, "update_background_execution", None)
        if callable(update):
            update(record)

    def _retry_message(self, record: dict[str, Any]) -> InboundMessage:
        metadata = self._json_dict(record.get("metadata", {}))
        metadata["background_execution_id"] = record["execution_id"]
        metadata["background_attempt"] = int(record.get("attempts", 0)) + 1
        metadata["recovery_run"] = True
        kind = str(record.get("kind", ""))
        if kind == "deepresearch" and self.workflow_workspace is not None:
            text = self.workflow_workspace.start_prompt(
                str(record.get("target_id", "")),
                recovery_error=str(record.get("last_error", "")),
            )
        else:
            text = str(record.get("text", ""))
            # Rebuild saved instructions on retry using the current tool contract.
            target = str(record.get("target_id", ""))
            watcher = self.watcher_workspace
            if watcher is not None and kind == "watcher_monitor":
                task = watcher.get_monitor_task(target)
                if task is not None:
                    text = watcher.monitor_cron_prompt(task)
            elif watcher is not None and kind == "watcher_report":
                schedule = watcher.get_report_schedule(target) or {"report_type": target}
                slot = metadata.get("cron_scheduled_run_at") or metadata.get("scheduled_run_at")
                if slot:
                    text = watcher.report_prompt(schedule).replace("{{cron_scheduled_run_at}}", str(slot))
            text += (
                "\n\n[Durable recovery]\n"
                "This is a retry of an unfinished background execution. Reuse durable outputs, "
                "repeat only incomplete work, and finish with the required save/record tool. "
                f"Previous error: {record.get('last_error', '')}"
            )
        return InboundMessage(
            text=text,
            channel=str(record.get("channel", "webui")),
            chat_id=str(record.get("chat_id", "")),
            session_key=str(record.get("session_key", "")) or None,
            metadata=metadata,
        )

    # ------------------------------------------------------------------
    # Persistence / identities
    # ------------------------------------------------------------------

    @staticmethod
    def _kind_and_target(metadata: dict[str, Any]) -> tuple[str, str]:
        run_id = str(metadata.get("deepresearch_run_id", "")).strip()
        if run_id:
            return "deepresearch", run_id
        task_id = str(metadata.get("watcher_task_id", "")).strip()
        if task_id:
            return "watcher_monitor", task_id
        report_type = str(metadata.get("watcher_report_type", "")).strip()
        if report_type:
            return "watcher_report", report_type
        return "", ""

    def _dedupe_key(self, inbound: InboundMessage, kind: str, target_id: str) -> str:
        if kind == "deepresearch":
            return f"deepresearch:{target_id}"
        metadata = inbound.metadata
        if metadata.get("is_cron"):
            slot = str(
                metadata.get("cron_scheduled_run_at")
                or metadata.get("cron_scheduled_run")
                or ""
            )
            return f"{kind}:{target_id}:cron:{slot}"
        return f"{kind}:{target_id}:manual:{inbound.message_id or uuid.uuid4().hex}"

    def _find(self, execution_id: str) -> dict[str, Any] | None:
        if not execution_id:
            return None
        return next(
            (row for row in self._runs if row.get("execution_id") == execution_id),
            None,
        )

    def _find_by_dedupe_key(self, dedupe_key: str) -> dict[str, Any] | None:
        return next(
            (row for row in reversed(self._runs) if row.get("dedupe_key") == dedupe_key),
            None,
        )

    @staticmethod
    def _event(record: dict[str, Any], status: str, detail: str) -> None:
        events = record.setdefault("events", [])
        events.append({"status": status, "detail": str(detail), "at": _now()})
        if len(events) > 100:
            del events[:-100]

    @staticmethod
    def _json_dict(value: Any) -> dict[str, Any]:
        if not isinstance(value, dict):
            return {}
        try:
            return json.loads(json.dumps(value, ensure_ascii=False, default=str))
        except (TypeError, ValueError):
            return {}

    @staticmethod
    def _exception_text(exc: Exception) -> str:
        detail = str(exc).strip()
        return f"{type(exc).__name__}: {detail}" if detail else type(exc).__name__

    def _load(self) -> list[dict[str, Any]]:
        if not self._path.exists():
            return []
        try:
            data = json.loads(self._path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            logger.exception("Failed to load durable background runs from %s", self._path)
            return []
        return data if isinstance(data, list) else []

    def _save(self) -> None:
        self._path.parent.mkdir(parents=True, exist_ok=True)
        temporary = self._path.with_suffix(self._path.suffix + ".tmp")
        temporary.write_text(
            json.dumps(self._runs, ensure_ascii=False, indent=2, default=str) + "\n",
            encoding="utf-8",
        )
        os.replace(temporary, self._path)
