"""Tests for Deep Research DAG scheduling."""

from __future__ import annotations

import asyncio
from pathlib import Path

import pytest

from ggbot.research.workflows import DAGScheduler, DeepResearchWorkspace, TaskResult


def _planned_workspace(tmp_path: Path) -> tuple[DeepResearchWorkspace, str]:
    workspace = DeepResearchWorkspace(tmp_path)
    run = workspace.create_run({"objective": "Study trustworthy deep research."})
    workspace.save_plan(run["run_id"], {
        "tasks": [
            {
                "task_id": "T1",
                "question": "Collect claim-evidence requirements.",
                "task_type": "method_review",
                "priority": 5,
            },
            {
                "task_id": "T2",
                "question": "Collect scheduler requirements.",
                "task_type": "background",
                "priority": 4,
            },
            {
                "task_id": "T3",
                "question": "Synthesize baseline harness design.",
                "task_type": "comparison",
                "dependencies": ["T1", "T2"],
                "priority": 3,
            },
        ],
    })
    return workspace, run["run_id"]


class RecordingWorker:
    def __init__(self) -> None:
        self.started: list[str] = []

    async def run_task(self, task, run, context):
        self.started.append(task["task_id"])
        await asyncio.sleep(0)
        return TaskResult(
            task_id=task["task_id"],
            summary=f"done {task['task_id']}",
            tool_calls=2,
            search_calls=1,
            evidence=[{
                "source_id": f"paper:{task['task_id']}",
                "source_type": "paper",
                "title": task["question"],
                "evidence_span": "Evidence span with source metadata.",
            }],
        )


class FlakyWorker:
    def __init__(self) -> None:
        self.calls = 0

    async def run_task(self, task, run, context):
        self.calls += 1
        if self.calls == 1:
            raise RuntimeError("temporary failure")
        return TaskResult(task_id=task["task_id"], summary="recovered")


def test_scheduler_runs_ready_frontiers_and_updates_budget(tmp_path: Path):
    workspace, run_id = _planned_workspace(tmp_path)
    worker = RecordingWorker()
    scheduler = DAGScheduler(workspace, worker, max_concurrency=2)

    first = asyncio.run(scheduler.run_ready_tasks(run_id))
    snapshot = workspace.scheduler_snapshot(run_id)

    assert {result.task_id for result in first} == {"T1", "T2"}
    assert snapshot["ready_task_ids"] == ["T3"]
    assert snapshot["budget_used"]["tool_calls"] == 4
    assert len(workspace.get_run(run_id)["evidence"]) == 2

    second = asyncio.run(scheduler.run_ready_tasks(run_id))
    final = workspace.scheduler_snapshot(run_id)

    assert [result.task_id for result in second] == ["T3"]
    assert final["unfinished_task_ids"] == []


def test_scheduler_retries_failed_task_once(tmp_path: Path):
    workspace = DeepResearchWorkspace(tmp_path)
    run = workspace.create_run({"objective": "Retry one task."})
    workspace.save_plan(run["run_id"], {
        "tasks": [{"task_id": "T1", "question": "Recover from transient errors."}],
    })
    scheduler = DAGScheduler(workspace, FlakyWorker(), max_retries=1)

    first = asyncio.run(scheduler.run_ready_tasks(run["run_id"]))
    pending = workspace.get_run(run["run_id"])["tasks"][0]

    assert first[0].status == "pending"
    assert pending["status"] == "pending"
    assert pending["attempts"] == 1
    assert pending["last_error"] == "temporary failure"

    second = asyncio.run(scheduler.run_ready_tasks(run["run_id"]))
    completed = workspace.get_run(run["run_id"])["tasks"][0]

    assert second[0].status == "completed"
    assert completed["status"] == "completed"
    assert completed["attempts"] == 2


def test_dynamic_repair_tasks_respect_budget(tmp_path: Path):
    workspace = DeepResearchWorkspace(tmp_path)
    run = workspace.create_run({"objective": "Repair missing evidence."})
    workspace.save_plan(run["run_id"], {
        "tasks": [
            {"task_id": "T1", "question": "Find evidence."},
            {"task_id": "T2", "question": "Find counter evidence."},
        ],
    })

    inserted = workspace.insert_repair_tasks(run["run_id"], [{
        "question": "Targeted search for contradiction.",
        "repair_for_claim_id": "claim_1",
    }], default_dependency="T1")

    assert inserted[0]["dynamic"] is True
    assert inserted[0]["dependencies"] == ["T1"]
    assert workspace.scheduler_snapshot(run["run_id"])["scheduler"]["dynamic_tasks_created"] == 1

    with pytest.raises(ValueError, match="dynamic repair task budget exhausted"):
        workspace.insert_repair_tasks(run["run_id"], [{
            "question": "Another repair beyond budget.",
        }], default_dependency="T2")


def test_plan_validation_rejects_missing_dependency_cycle_and_depth(tmp_path: Path):
    workspace = DeepResearchWorkspace(tmp_path)
    run = workspace.create_run({"objective": "Validate DAG."})

    with pytest.raises(ValueError, match="missing task dependencies"):
        workspace.save_plan(run["run_id"], {
            "tasks": [{"task_id": "T1", "question": "A", "dependencies": ["missing"]}],
        })

    with pytest.raises(ValueError, match="cycle"):
        workspace.save_plan(run["run_id"], {
            "tasks": [
                {"task_id": "T1", "question": "A", "dependencies": ["T2"]},
                {"task_id": "T2", "question": "B", "dependencies": ["T1"]},
            ],
        })

    with pytest.raises(ValueError, match="depth"):
        workspace.save_plan(run["run_id"], {
            "tasks": [
                {"task_id": "T1", "question": "A"},
                {"task_id": "T2", "question": "B", "dependencies": ["T1"]},
                {"task_id": "T3", "question": "C", "dependencies": ["T2"]},
                {"task_id": "T4", "question": "D", "dependencies": ["T3"]},
            ],
        })


def test_task_update_cannot_complete_before_dependencies(tmp_path: Path):
    workspace, run_id = _planned_workspace(tmp_path)

    with pytest.raises(ValueError, match="dependencies are not completed"):
        workspace.update_task(run_id, {"task_id": "T3", "status": "completed"})


@pytest.mark.parametrize("yield_during_search", [False, True])
def test_parallel_schedulers_stop_before_sixth_search(tmp_path, yield_during_search):
    from ggbot.research.rag.client import RAGClient
    from ggbot.research.workflows.worker import PaperRAGResearchWorker

    class CountingRAG(RAGClient):
        calls = 0

        async def search(self, *args, **kwargs):
            self.calls += 1
            if yield_during_search:
                await asyncio.sleep(0)
            return await super().search(*args, **kwargs)

    rag = CountingRAG(workspace=tmp_path)
    space = DeepResearchWorkspace(tmp_path, rag_client=rag)
    run_id = space.create_run({"objective": "Review sources", "budget": {"max_tool_calls": 5}})["run_id"]
    space.save_plan(run_id, {"tasks": [{"task_id": f"T{i}", "question": "Which findings have evidence?"}
                                      for i in range(8)]})
    other = DeepResearchWorkspace(tmp_path, rag_client=rag)

    async def run():
        await asyncio.gather(*(DAGScheduler(store, PaperRAGResearchWorker(rag)).run_until_blocked(run_id)
                               for store in (space, other)))

    asyncio.run(run())
    snapshot = space.scheduler_snapshot(run_id)
    assert rag.calls == snapshot["budget_used"]["tool_calls"] == 5
    assert "budget" in snapshot["deadlock_reason"]
    assert sum(t["attempts"] for t in space.get_run(run_id)["tasks"]) == 5
