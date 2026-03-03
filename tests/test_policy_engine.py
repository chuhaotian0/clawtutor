from clawtutor.policy_engine import TrainingPolicyEngine


def test_load_state_returns_default_when_file_missing(tmp_path):
    engine = TrainingPolicyEngine(tmp_path)
    state = engine.load_state()
    assert state["paused"] is False
    assert state["difficulty_cap"] == 5


def test_decide_continue_when_no_history(tmp_path):
    engine = TrainingPolicyEngine(tmp_path)
    decision = engine.decide([])
    assert decision["action"] == "continue"


def test_decide_degrade_and_then_pause_after_streak(tmp_path):
    engine = TrainingPolicyEngine(tmp_path)
    d1 = engine.decide([{"status": "no_improvement"}])
    d2 = engine.decide([{"status": "no_improvement"}])
    d3 = engine.decide([{"status": "no_improvement"}])
    assert d1["action"] == "continue"
    assert d2["action"] == "degrade_difficulty"
    assert d3["action"] == "pause"


def test_decide_recovers_difficulty_after_improvement(tmp_path):
    engine = TrainingPolicyEngine(tmp_path)
    # drive difficulty cap down first
    engine.decide([{"status": "no_improvement"}])
    engine.decide([{"status": "no_improvement"}])
    recovered = engine.decide([{"status": "improved"}])
    assert recovered["action"] in {"recover_difficulty", "continue"}
