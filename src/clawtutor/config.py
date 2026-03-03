"""全局配置管理

自动从 ~/.openclaw/openclaw.json 读取模型列表和 API 密钥，
合并用户自定义的 ClawTutor 配置。
"""

from __future__ import annotations

import json
import os
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any


OPENCLAW_CONFIG_PATH = Path(
    os.environ.get("OPENCLAW_CONFIG", "~/.openclaw/openclaw.json")
).expanduser()

CLAWTUTOR_DATA_DIR = Path(
    os.environ.get("CLAWTUTOR_DATA", "~/.clawtutor/data")
).expanduser()


@dataclass
class ModelInfo:
    provider: str
    model_id: str
    name: str
    reasoning: bool = False
    context_window: int = 32768
    max_tokens: int = 8192
    api_type: str = "ollama"
    base_url: str = ""
    api_key: str = ""
    input_types: list[str] = field(default_factory=lambda: ["text"])

    @property
    def full_id(self) -> str:
        return f"{self.provider}/{self.model_id}"

    def is_strong(self) -> bool:
        """粗略判断是否为强推理模型（大参数量或 reasoning 标记）"""
        if self.reasoning:
            return True
        name_lower = self.name.lower() + self.model_id.lower()
        strong_indicators = [
            "235b", "120b", "70b", "k2.5", "k2-thinking",
            "qwen3.5-plus", "qwen3-max", "glm-5", "deepseek-v3",
            "doubao-seed-1-8",
        ]
        return any(ind in name_lower for ind in strong_indicators)


@dataclass
class OpenClawGateway:
    host: str = "127.0.0.1"
    port: int = 18789
    auth_token: str = ""

    @property
    def ws_url(self) -> str:
        return f"ws://{self.host}:{self.port}"

    @property
    def http_url(self) -> str:
        return f"http://{self.host}:{self.port}"


@dataclass
class TrainingGoal:
    description: str = "让 OpenClaw 能独立完成一个 Vue 项目搭建并自动修复错误"
    max_iterations: int = 3
    target_score: float = 7.5
    examiner_count: int = 3
    advisor_count: int = 2
    discussion_rounds: int = 3
    target_agent: str = "main"
    structured: dict[str, Any] | None = None
    examiner_model_ids: list[str] = field(default_factory=list)
    advisor_model_ids: list[str] = field(default_factory=list)


@dataclass
class ClawTutorConfig:
    models: list[ModelInfo] = field(default_factory=list)
    gateway: OpenClawGateway = field(default_factory=OpenClawGateway)
    goal: TrainingGoal = field(default_factory=TrainingGoal)
    data_dir: Path = field(default_factory=lambda: CLAWTUTOR_DATA_DIR)
    openclaw_config_path: Path = field(default_factory=lambda: OPENCLAW_CONFIG_PATH)

    # --- 模型选取辅助 ---

    def get_models_by_provider(self, provider: str) -> list[ModelInfo]:
        return [m for m in self.models if m.provider == provider]

    def get_strong_models(self) -> list[ModelInfo]:
        return [m for m in self.models if m.is_strong()]

    def get_model(self, full_id: str) -> ModelInfo | None:
        for m in self.models:
            if m.full_id == full_id:
                return m
        return None

    def pick_examiner_models(self, count: int | None = None) -> list[ModelInfo]:
        """选取考官模型：若已配置 examiner_model_ids 则用其；否则自动推荐"""
        if self.goal.examiner_model_ids:
            picked = []
            for mid in self.goal.examiner_model_ids:
                m = self.get_model(mid)
                if m:
                    picked.append(m)
            if picked:
                return picked
        count = count or self.goal.examiner_count
        strong = self.get_strong_models()
        others = [m for m in self.models if not m.is_strong()]
        n_strong = max(1, count // 2)
        n_other = count - n_strong
        import random
        picked = []
        picked.extend(random.sample(strong, min(n_strong, len(strong))))
        picked.extend(random.sample(others, min(n_other, len(others))))
        if len(picked) < count:
            remaining = [m for m in self.models if m not in picked]
            picked.extend(random.sample(remaining, min(count - len(picked), len(remaining))))
        return picked[:count]

    def recommend_examiner_model_ids(self, count: int = 3) -> list[str]:
        """推荐考官模型 ID 列表（未选择时前端使用）"""
        return [m.full_id for m in self.pick_examiner_models(count)]

    def pick_advisor_models(self, count: int | None = None) -> list[ModelInfo]:
        """选取规划师模型：若已配置 advisor_model_ids 则用其；否则自动推荐"""
        if self.goal.advisor_model_ids:
            picked = []
            for mid in self.goal.advisor_model_ids:
                m = self.get_model(mid)
                if m:
                    picked.append(m)
            if picked:
                return picked
        count = count or self.goal.advisor_count
        strong = self.get_strong_models()
        if len(strong) < count:
            strong = self.models[:]
        strong.sort(key=lambda m: m.context_window, reverse=True)
        return strong[:count]

    def recommend_advisor_model_ids(self, count: int = 2) -> list[str]:
        """推荐规划师模型 ID 列表"""
        return [m.full_id for m in self.pick_advisor_models(count)]


def _is_valid_api_key(api_key: str) -> bool:
    """检查 API key 是否有效（非空、非占位符、非未解析的环境变量）"""
    if not api_key:
        return False
    if api_key.startswith("${") and api_key.endswith("}"):
        return False
    placeholder_patterns = [
        "VOLCANO_ENGINE_API_KEY", "YOUR_API_KEY", "CHANGE_ME",
        "sk-xxx", "your-key",
    ]
    return not any(p.lower() in api_key.lower() for p in placeholder_patterns)


def _parse_providers(raw_config: dict[str, Any]) -> list[ModelInfo]:
    """从 openclaw.json 的 models.providers 解析所有模型，跳过无效 key 的云端 provider"""
    models: list[ModelInfo] = []
    providers = raw_config.get("models", {}).get("providers", {})

    for provider_name, provider_data in providers.items():
        base_url = provider_data.get("baseUrl", "")
        api_key = provider_data.get("apiKey", "")
        api_type = provider_data.get("api", "ollama")

        # 解析环境变量引用 (${VAR_NAME})
        if api_key.startswith("${") and api_key.endswith("}"):
            env_var = api_key[2:-1]
            api_key = os.environ.get(env_var, "")

        # 云端 provider 必须有有效 key，Ollama 不需要
        if api_type != "ollama" and not _is_valid_api_key(api_key):
            continue

        for m in provider_data.get("models", []):
            models.append(ModelInfo(
                provider=provider_name,
                model_id=m["id"],
                name=m.get("name", m["id"]),
                reasoning=m.get("reasoning", False),
                context_window=m.get("contextWindow", 32768),
                max_tokens=m.get("maxTokens", 8192),
                api_type=m.get("api", api_type),
                base_url=base_url,
                api_key=api_key,
                input_types=m.get("input", ["text"]),
            ))

    return models


def _custom_to_model_info(c: dict[str, Any]) -> ModelInfo:
    """从 models.json 的 custom 项构建 ModelInfo"""
    provider = c.get("provider", "custom")
    model_id = c.get("model_id", c.get("id", "unknown"))
    api_key = c.get("api_key", "")
    if api_key.startswith("${") and api_key.endswith("}"):
        api_key = os.environ.get(api_key[2:-1], "")
    return ModelInfo(
        provider=provider,
        model_id=model_id,
        name=c.get("name", model_id),
        reasoning=c.get("reasoning", False),
        context_window=int(c.get("context_window", c.get("contextWindow", 32768))),
        max_tokens=int(c.get("max_tokens", c.get("maxTokens", 8192))),
        api_type=c.get("api_type", c.get("api", "openai")),
        base_url=c.get("base_url", c.get("baseUrl", "")),
        api_key=api_key,
        input_types=c.get("input", ["text"]),
    )


def _apply_models_override(data_dir: Path, models: list[ModelInfo]) -> list[ModelInfo]:
    """根据 data_dir/models.json 的 disable 与 custom 合并模型列表"""
    path = data_dir / "models.json"
    if not path.exists():
        return models
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except (json.JSONDecodeError, OSError):
        return models
    disable = set(data.get("disable", []))
    custom_list = data.get("custom", [])
    by_id: dict[str, ModelInfo] = {m.full_id: m for m in models if m.full_id not in disable}
    for c in custom_list:
        try:
            mi = _custom_to_model_info(c)
            by_id[mi.full_id] = mi
        except (KeyError, TypeError):
            continue
    return list(by_id.values())


def load_models_override(data_dir: Path) -> tuple[list[str], list[dict[str, Any]]]:
    """读取 models.json，返回 (disable 的 full_id 列表, custom 列表)"""
    path = data_dir / "models.json"
    if not path.exists():
        return [], []
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
        return list(data.get("disable", [])), list(data.get("custom", []))
    except (json.JSONDecodeError, OSError):
        return [], []


def save_models_override(data_dir: Path, disable: list[str], custom: list[dict[str, Any]]) -> None:
    """写入 models.json"""
    data_dir.mkdir(parents=True, exist_ok=True)
    path = data_dir / "models.json"
    data = {"disable": disable, "custom": custom}
    path.write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8")


def _parse_gateway(raw_config: dict[str, Any]) -> OpenClawGateway:
    gw = raw_config.get("gateway", {})
    auth = gw.get("auth", {})
    return OpenClawGateway(
        host=gw.get("host", "127.0.0.1") or "127.0.0.1",
        port=gw.get("port", 18789) or 18789,
        auth_token=auth.get("token", ""),
    )


def load_config(
    clawtutor_config_path: str | Path | None = None,
    openclaw_config_path: str | Path | None = None,
) -> ClawTutorConfig:
    """加载配置：先读 openclaw.json 获取模型，再合并 ClawTutor 自身配置"""

    oc_path = Path(openclaw_config_path or OPENCLAW_CONFIG_PATH).expanduser()
    if not oc_path.exists():
        raise FileNotFoundError(f"OpenClaw 配置不存在: {oc_path}")

    with open(oc_path, "r", encoding="utf-8") as f:
        raw_oc = json.load(f)

    models = _parse_providers(raw_oc)

    # 同时读取 agent 级别的 models.json 以补充更多模型
    agents_dir = oc_path.parent / "agents"
    if agents_dir.is_dir():
        for agent_models_file in agents_dir.glob("*/agent/models.json"):
            try:
                with open(agent_models_file, "r", encoding="utf-8") as f:
                    agent_raw = json.load(f)
                extra = _parse_providers({"models": {"providers": agent_raw.get("providers", {})}})
                existing_ids = {m.full_id for m in models}
                for em in extra:
                    if em.full_id not in existing_ids:
                        models.append(em)
                        existing_ids.add(em.full_id)
            except (json.JSONDecodeError, KeyError):
                continue

    gateway = _parse_gateway(raw_oc)

    config = ClawTutorConfig(
        models=models,
        gateway=gateway,
        openclaw_config_path=oc_path,
    )

    # 合并 ClawTutor 自身配置（先读传入路径，再读 data_dir/config.json）
    def _apply_goal(ct_raw: dict) -> None:
        goal_raw = ct_raw.get("goal", {})
        config.goal.description = goal_raw.get("description", config.goal.description)
        config.goal.max_iterations = goal_raw.get("max_iterations", config.goal.max_iterations)
        config.goal.examiner_count = goal_raw.get("examiner_count", config.goal.examiner_count)
        config.goal.advisor_count = goal_raw.get("advisor_count", config.goal.advisor_count)
        config.goal.examiner_model_ids = goal_raw.get("examiner_model_ids", []) or []
        config.goal.advisor_model_ids = goal_raw.get("advisor_model_ids", []) or []
        config.goal.discussion_rounds = goal_raw.get("discussion_rounds", config.goal.discussion_rounds)
        config.goal.target_agent = goal_raw.get("target_agent", config.goal.target_agent)
        gateway_raw = ct_raw.get("gateway", {})
        if isinstance(gateway_raw, dict):
            host = str(gateway_raw.get("host", "")).strip()
            if host:
                config.gateway.host = host
            raw_port = gateway_raw.get("port")
            if raw_port not in (None, ""):
                try:
                    port = int(raw_port)
                    if 1 <= port <= 65535:
                        config.gateway.port = port
                except (TypeError, ValueError):
                    pass
        # 兼容旧字段
        host_legacy = str(ct_raw.get("gateway_host", "")).strip()
        if host_legacy:
            config.gateway.host = host_legacy
        if ct_raw.get("gateway_port") not in (None, ""):
            try:
                port_legacy = int(ct_raw.get("gateway_port"))
                if 1 <= port_legacy <= 65535:
                    config.gateway.port = port_legacy
            except (TypeError, ValueError):
                pass
        if "data_dir" in ct_raw:
            config.data_dir = Path(ct_raw["data_dir"]).expanduser()

    if clawtutor_config_path:
        ct_path = Path(clawtutor_config_path).expanduser()
        if ct_path.exists():
            with open(ct_path, "r", encoding="utf-8") as f:
                _apply_goal(json.load(f))

    config.data_dir.mkdir(parents=True, exist_ok=True)
    ct_data_path = config.data_dir / "config.json"
    if ct_data_path.exists():
        try:
            with open(ct_data_path, "r", encoding="utf-8") as f:
                _apply_goal(json.load(f))
        except (json.JSONDecodeError, TypeError):
            pass
    config.models = _apply_models_override(config.data_dir, config.models)
    return config


def save_goal_config(config: ClawTutorConfig) -> None:
    """将当前可持久化配置写入 data_dir/config.json"""
    path = config.data_dir / "config.json"
    data = {}
    if path.exists():
        try:
            data = json.loads(path.read_text(encoding="utf-8"))
        except (json.JSONDecodeError, TypeError):
            pass
    data["goal"] = {
        "description": config.goal.description,
        "max_iterations": config.goal.max_iterations,
        "examiner_count": config.goal.examiner_count,
        "advisor_count": config.goal.advisor_count,
        "examiner_model_ids": config.goal.examiner_model_ids,
        "advisor_model_ids": config.goal.advisor_model_ids,
        "discussion_rounds": config.goal.discussion_rounds,
        "target_agent": config.goal.target_agent,
    }
    data["gateway"] = {
        "host": config.gateway.host,
        "port": config.gateway.port,
    }
    path.write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8")
