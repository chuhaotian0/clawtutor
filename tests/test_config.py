import json

from clawtutor.config import (
    ClawTutorConfig,
    ModelInfo,
    _apply_models_override,
    _is_valid_api_key,
    _parse_providers,
    load_config,
    load_models_override,
    save_models_override,
)


def test_is_valid_api_key_filters_placeholders():
    assert _is_valid_api_key("real-key-123") is True
    assert _is_valid_api_key("${OPENAI_API_KEY}") is False
    assert _is_valid_api_key("sk-xxx") is False


def test_parse_providers_skips_cloud_provider_without_valid_key(monkeypatch):
    raw = {
        "models": {
            "providers": {
                "local": {
                    "api": "ollama",
                    "baseUrl": "http://127.0.0.1:11434",
                    "models": [{"id": "qwen"}],
                },
                "cloud": {
                    "api": "openai",
                    "baseUrl": "https://api.example.com/v1",
                    "apiKey": "YOUR_API_KEY",
                    "models": [{"id": "gpt-x"}],
                },
            }
        }
    }
    models = _parse_providers(raw)
    assert [m.full_id for m in models] == ["local/qwen"]


def test_parse_providers_resolves_env_var_api_key(monkeypatch):
    monkeypatch.setenv("MY_API_KEY", "k-123")
    raw = {
        "models": {
            "providers": {
                "cloud": {
                    "api": "openai",
                    "baseUrl": "https://api.example.com/v1",
                    "apiKey": "${MY_API_KEY}",
                    "models": [{"id": "gpt-x"}],
                }
            }
        }
    }
    models = _parse_providers(raw)
    assert models[0].api_key == "k-123"


def test_models_override_roundtrip_and_apply(tmp_path):
    base_models = [
        ModelInfo(provider="a", model_id="m1", name="m1"),
        ModelInfo(provider="b", model_id="m2", name="m2"),
    ]
    disable = ["a/m1"]
    custom = [{"provider": "c", "model_id": "m3", "name": "m3", "api_type": "openai"}]

    save_models_override(tmp_path, disable, custom)
    d2, c2 = load_models_override(tmp_path)
    assert d2 == disable
    assert c2[0]["model_id"] == "m3"

    merged = _apply_models_override(tmp_path, base_models)
    ids = sorted(m.full_id for m in merged)
    assert ids == ["b/m2", "c/m3"]


def test_load_config_merges_goal_from_clawtutor_config(tmp_path):
    oc_path = tmp_path / "openclaw.json"
    oc_path.write_text(
        json.dumps(
            {
                "models": {
                    "providers": {
                        "local": {
                            "api": "ollama",
                            "baseUrl": "http://127.0.0.1:11434",
                            "models": [{"id": "qwen"}],
                        }
                    }
                },
                "gateway": {"host": "127.0.0.1", "port": 18789},
            }
        ),
        encoding="utf-8",
    )

    ct_path = tmp_path / "clawtutor.json"
    data_dir = tmp_path / "data"
    ct_path.write_text(
        json.dumps(
            {
                "goal": {
                    "description": "custom-goal",
                    "max_iterations": 5,
                    "examiner_count": 4,
                    "advisor_count": 3,
                },
                "gateway": {
                    "host": "10.0.0.2",
                    "port": 19999,
                },
                "data_dir": str(data_dir),
            }
        ),
        encoding="utf-8",
    )

    config = load_config(clawtutor_config_path=ct_path, openclaw_config_path=oc_path)
    assert isinstance(config, ClawTutorConfig)
    assert config.goal.description == "custom-goal"
    assert config.goal.max_iterations == 5
    assert config.data_dir == data_dir
    assert config.gateway.host == "10.0.0.2"
    assert config.gateway.port == 19999
    assert config.models
