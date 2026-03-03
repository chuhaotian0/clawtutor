import json

from clawtutor.intervention_registry import InterventionRegistry


def test_registry_seeds_defaults(tmp_path):
    registry = InterventionRegistry(tmp_path)
    items = registry.list_all()
    assert len(items) >= 3


def test_recommend_prefers_overlapping_root_causes(tmp_path):
    registry = InterventionRegistry(tmp_path)
    rec = registry.recommend(["tool_protocol_failure"], limit=2)
    assert rec
    assert any("tool_protocol_failure" in r.root_causes for r in rec)


def test_record_outcome_updates_single_intervention_stats(tmp_path):
    registry = InterventionRegistry(tmp_path)
    iid = registry.list_all()[0].intervention_id
    before = {i.intervention_id: i for i in registry.list_all()}[iid]
    usage_before = before.usage_count

    registry.record_outcome([iid], delta_score=1.0, success=True, confidence=1.0)

    after = {i.intervention_id: i for i in registry.list_all()}[iid]
    assert after.usage_count == usage_before + 1
    assert after.success_count >= 1


def test_record_group_experiment_writes_jsonl(tmp_path):
    registry = InterventionRegistry(tmp_path)
    ids = [i.intervention_id for i in registry.list_all()[:2]]
    registry.record_outcome(ids, delta_score=0.3, success=False, confidence=0.6)

    lines = registry.experiment_path.read_text(encoding="utf-8").strip().splitlines()
    payload = json.loads(lines[-1])
    assert payload["intervention_ids"] == ids
    assert payload["attribution_mode"] == "group_only"
