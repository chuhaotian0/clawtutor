import json

from clawtutor.experiment_manager import ExperimentManager
from clawtutor.task_generator import TestTask as TutorTask


def _tasks(n: int) -> list[TutorTask]:
    return [
        TutorTask(
            id=f"T{i}",
            category="code",
            difficulty=1,
            description="d",
            success_criteria=["ok"],
        )
        for i in range(n)
    ]


def test_plan_handles_empty_tasks(tmp_path):
    manager = ExperimentManager(tmp_path)
    plan = manager.plan([])
    assert plan.sample_size == 0
    assert plan.tasks == []


def test_plan_uses_ratio_and_minimum_one(tmp_path):
    manager = ExperimentManager(tmp_path)
    plan = manager.plan(_tasks(5), ratio=0.1)
    assert plan.sample_size >= 1
    assert len(plan.tasks) == plan.sample_size


def test_summarize_writes_jsonl_and_returns_fields(tmp_path):
    manager = ExperimentManager(tmp_path)
    plan = manager.plan(_tasks(10), ratio=0.2)
    summary = manager.summarize(plan, delta_score=0.1, comparison={"ok": True})
    assert "confidence" in summary
    line = manager.path.read_text(encoding="utf-8").strip().splitlines()[-1]
    payload = json.loads(line)
    assert payload["experiment_id"] == plan.experiment_id


def test_confidence_is_bounded():
    assert 0.0 <= ExperimentManager._confidence_from_delta(-100, 1) <= 1.0
    assert 0.0 <= ExperimentManager._confidence_from_delta(100, 20) <= 1.0
