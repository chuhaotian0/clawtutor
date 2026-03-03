from clawtutor.task_types import normalize_category


def test_normalize_category_keeps_known_values():
    assert normalize_category("planning") == "planning"


def test_normalize_category_maps_legacy_values():
    assert normalize_category("file_operations") == "file_operation"
    assert normalize_category("multi_step_reasoning") == "reasoning"


def test_normalize_category_falls_back_to_code():
    assert normalize_category("unknown") == "code"
