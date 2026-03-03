"""OpenClaw 配置读写与改进方案注入

直接操作 ~/.openclaw/openclaw.json 和 agent 级别配置，
将智囊团生成的改进方案注入 OpenClaw。
"""

from __future__ import annotations

import json
import logging
import shutil
import subprocess
from datetime import datetime
from pathlib import Path
from typing import Any

from .config import ClawTutorConfig
from .consensus import ImprovementPlan

logger = logging.getLogger("clawtutor.openclaw_config")


class OpenClawConfigManager:
    """管理 OpenClaw 配置的读取、修改和备份"""

    def __init__(self, config: ClawTutorConfig):
        self.config = config
        self.oc_path = config.openclaw_config_path
        self.agents_dir = self.oc_path.parent / "agents"
        self.backup_dir = config.data_dir / "backups"
        self.backup_dir.mkdir(parents=True, exist_ok=True)

    def read_config(self) -> dict[str, Any]:
        with open(self.oc_path, "r", encoding="utf-8") as f:
            return json.load(f)

    def write_config(self, data: dict[str, Any]) -> None:
        with open(self.oc_path, "w", encoding="utf-8") as f:
            json.dump(data, f, ensure_ascii=False, indent=2)

    def backup(self, label: str = "") -> Path:
        """备份当前配置"""
        ts = datetime.now().strftime("%Y%m%d-%H%M%S")
        suffix = f"-{label}" if label else ""
        backup_path = self.backup_dir / f"openclaw{suffix}-{ts}.json"
        shutil.copy2(self.oc_path, backup_path)
        logger.info("配置已备份: %s", backup_path)

        # 同时备份 agent 配置
        for agent_config in self.agents_dir.glob("*/config.json"):
            agent_name = agent_config.parent.name
            agent_backup = self.backup_dir / f"agent-{agent_name}{suffix}-{ts}.json"
            shutil.copy2(agent_config, agent_backup)

        return backup_path

    def restore(self, backup_path: Path) -> None:
        """从备份恢复配置"""
        if not backup_path.exists():
            raise FileNotFoundError(f"备份文件不存在: {backup_path}")
        if backup_path.is_dir():
            self.restore_runtime_state(backup_path)
            return
        shutil.copy2(backup_path, self.oc_path)
        logger.info("配置已恢复自: %s", backup_path)

    def backup_runtime_state(self, agent_id: str, label: str = "") -> Path:
        """备份训练运行态（配置 + Prompt 落地文件）"""
        ts = datetime.now().strftime("%Y%m%d-%H%M%S")
        suffix = f"-{label}" if label else ""
        state_dir = self.backup_dir / f"runtime{suffix}-{agent_id}-{ts}"
        state_dir.mkdir(parents=True, exist_ok=True)

        manifest: dict[str, Any] = {
            "created_at": datetime.now().isoformat(),
            "agent_id": agent_id,
            "files": [],
        }

        self._backup_optional_file(self.oc_path, state_dir, state_dir / "openclaw.json", manifest)
        self._backup_optional_file(
            self.agents_dir / agent_id / "config.json",
            state_dir,
            state_dir / "agents" / agent_id / "config.json",
            manifest,
        )
        self._backup_optional_file(
            self.agents_dir / agent_id / "agent" / "AGENTS.md",
            state_dir,
            state_dir / "agents" / agent_id / "agent" / "AGENTS.md",
            manifest,
        )
        self._backup_optional_file(
            self.config.data_dir / "applied_system_prompt.txt",
            state_dir,
            state_dir / "clawtutor" / "applied_system_prompt.txt",
            manifest,
        )

        (state_dir / "manifest.json").write_text(
            json.dumps(manifest, ensure_ascii=False, indent=2),
            encoding="utf-8",
        )
        logger.info("运行态已备份: %s (%d 项)", state_dir, len(manifest["files"]))
        return state_dir

    def restore_runtime_state(self, state_dir: Path) -> None:
        """恢复训练运行态（配置 + Prompt 落地文件）"""
        if not state_dir.exists() or not state_dir.is_dir():
            raise FileNotFoundError(f"运行态备份目录不存在: {state_dir}")

        manifest_path = state_dir / "manifest.json"
        if manifest_path.exists():
            manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
            for item in manifest.get("files", []):
                src = state_dir / item.get("backup_rel_path", "")
                dst = Path(str(item.get("original_path", ""))).expanduser()
                if not src.exists():
                    logger.warning("运行态恢复跳过（备份不存在）: %s", src)
                    continue
                dst.parent.mkdir(parents=True, exist_ok=True)
                shutil.copy2(src, dst)
        else:
            # 兼容早期无清单目录，至少恢复核心配置
            candidate = state_dir / "openclaw.json"
            if not candidate.exists():
                raise FileNotFoundError(f"运行态备份缺少 openclaw.json: {state_dir}")
            shutil.copy2(candidate, self.oc_path)

        logger.info("运行态已恢复自: %s", state_dir)

    def get_current_system_prompt(self, agent_id: str = "main") -> str:
        """获取指定 agent 当前的系统提示词（从 ClawTutor 记录中读取）"""
        prompt_file = self.config.data_dir / "applied_system_prompt.txt"
        if prompt_file.exists():
            return prompt_file.read_text(encoding="utf-8")

        instructions_file = self.agents_dir / agent_id / "agent" / "AGENTS.md"
        if instructions_file.exists():
            return instructions_file.read_text(encoding="utf-8")

        return ""

    def apply_plan(self, plan: ImprovementPlan, agent_id: str | None = None) -> dict[str, Any]:
        """将改进方案注入 OpenClaw 配置（兼容旧格式）"""
        target_agent = agent_id or self.config.goal.target_agent
        changes: dict[str, Any] = {"applied_at": datetime.now().isoformat(), "changes": []}

        self.backup(label=f"before-apply-iter")

        if plan.system_prompt_changes:
            self._apply_system_prompt(plan.system_prompt_changes, target_agent)
            changes["changes"].append({
                "type": "system_prompt",
                "target": target_agent,
                "description": "更新系统提示词",
            })

        if plan.parameter_changes:
            self._apply_parameter_changes(plan.parameter_changes, target_agent)
            changes["changes"].append({
                "type": "parameters",
                "values": plan.parameter_changes,
            })

        for imp in plan.improvements:
            if imp.type == "system_prompt" and not plan.system_prompt_changes:
                self._apply_system_prompt(imp.content, target_agent)
                changes["changes"].append({
                    "type": "system_prompt",
                    "description": imp.description,
                })

        logger.info("改进方案已应用: %d 项变更", len(changes["changes"]))
        return changes

    def apply_full_improvement(
        self,
        improvement: dict[str, Any],
        agent_id: str | None = None,
    ) -> dict[str, Any]:
        """将完整改进方案（规划师新格式）应用到 OpenClaw

        improvement 格式参见规划师输出 JSON
        """
        target_agent = agent_id or self.config.goal.target_agent
        changes: dict[str, Any] = {
            "applied_at": datetime.now().isoformat(),
            "target_agent": target_agent,
            "changes": [],
        }

        self.backup(label="before-improve")

        new_prompt = improvement.get("new_system_prompt", "").strip()
        if new_prompt:
            few_shots = improvement.get("few_shot_examples", [])
            if few_shots:
                few_shot_block = "\n\n## 行为示例\n"
                for i, ex in enumerate(few_shots, 1):
                    scenario = ex.get("scenario", f"示例{i}")
                    conv = ex.get("conversation", "")
                    few_shot_block += f"\n### 示例 {i}: {scenario}\n{conv}\n"
                new_prompt = new_prompt.rstrip() + few_shot_block

            tool_guidance = improvement.get("tool_usage_guidance", "").strip()
            if tool_guidance:
                new_prompt = new_prompt.rstrip() + f"\n\n## 工具使用指南\n{tool_guidance}"

            safety_rules = improvement.get("safety_rules", [])
            if safety_rules:
                rules_text = "\n".join(f"- {r}" for r in safety_rules)
                new_prompt = new_prompt.rstrip() + f"\n\n## 安全规则（必须遵守）\n{rules_text}"

            self._apply_system_prompt(new_prompt, target_agent)
            changes["changes"].append({
                "type": "system_prompt",
                "target": target_agent,
                "description": "更新系统提示词（含 few-shot/工具指南/安全规则）",
                "prompt_length": len(new_prompt),
            })

        params = improvement.get("parameter_suggestions", {})
        if params:
            clean_params = {}
            for k, v in params.items():
                if k == "other" and isinstance(v, dict):
                    clean_params.update(v)
                elif k != "other" and v is not None:
                    clean_params[k] = v
            if clean_params:
                self._apply_parameter_changes(clean_params, target_agent)
                changes["changes"].append({
                    "type": "parameters",
                    "values": clean_params,
                })

        changes["analysis_summary"] = improvement.get("analysis_summary", "")
        changes["expected_improvement"] = improvement.get("expected_improvement", "")
        changes["training_task_suggestions"] = improvement.get("training_task_suggestions", [])

        logger.info("完整改进方案已应用: %d 项变更", len(changes["changes"]))
        return changes

    def get_current_parameters(self, agent_id: str = "main") -> dict[str, Any]:
        """获取当前 agent 的运行时参数"""
        oc = self.read_config()
        defaults = oc.get("agents", {}).get("defaults", {})
        model_info = defaults.get("model", {})
        primary = model_info.get("primary", "")
        providers = oc.get("models", {}).get("providers", {})

        params: dict[str, Any] = {"primary_model": primary}
        for pname, pdata in providers.items():
            for m in pdata.get("models", []):
                if f"{pname}/{m['id']}" == primary:
                    params["context_window"] = m.get("contextWindow", 32768)
                    params["max_tokens"] = m.get("maxTokens", 8192)
                    break

        return params

    def _apply_system_prompt(self, new_prompt: str, agent_id: str) -> None:
        """保存 system prompt 到 ClawTutor 数据目录，并写入 agent 的 AGENTS.md"""
        if not new_prompt.strip():
            return

        prompt_file = self.config.data_dir / "applied_system_prompt.txt"
        prompt_file.write_text(new_prompt, encoding="utf-8")
        logger.info("系统提示词已保存到 %s (%d 字符)", prompt_file, len(new_prompt))

        agent_dir = self.agents_dir / agent_id / "agent"
        agent_dir.mkdir(parents=True, exist_ok=True)
        instructions_path = agent_dir / "AGENTS.md"
        instructions_path.write_text(new_prompt, encoding="utf-8")
        logger.info("已写入 agent %s 的 AGENTS.md 指令文件", agent_id)

    def _apply_parameter_changes(self, params: dict[str, Any], agent_id: str) -> None:
        """修改模型参数（如温度）

        对于 Ollama 模型，需要通过 Modelfile 重建。
        对于全局配置中的参数，直接修改 JSON。
        """
        oc = self.read_config()
        defaults = oc.setdefault("agents", {}).setdefault("defaults", {})

        if "temperature" in params:
            # Ollama 模型需要重建 Modelfile
            primary = defaults.get("model", {}).get("primary", "")
            if primary.startswith("ollama/"):
                model_id = primary.split("/", 1)[1]
                self._rebuild_ollama_model_temperature(model_id, params["temperature"])

        # 上下文相关参数写入配置
        if "contextWindow" in params:
            logger.info("上下文窗口参数已记录（需在模型层面调整）")

        self.write_config(oc)

    def _rebuild_ollama_model_temperature(self, model_id: str, temperature: float) -> None:
        """通过 Modelfile 重建 Ollama 模型以修改温度"""
        logger.info("尝试修改 Ollama 模型 %s 温度为 %.2f", model_id, temperature)

        modelfile_content = f"FROM {model_id}\nPARAMETER temperature {temperature}\n"
        temp_name = f"{model_id.split(':')[0]}-tuned"

        try:
            result = subprocess.run(
                ["ollama", "create", temp_name, "-f", "-"],
                input=modelfile_content,
                capture_output=True,
                text=True,
                timeout=120,
            )
            if result.returncode == 0:
                logger.info("Ollama 模型 %s 已重建为 %s", model_id, temp_name)
            else:
                logger.warning("Ollama 模型重建失败: %s", result.stderr)
        except (subprocess.TimeoutExpired, FileNotFoundError) as e:
            logger.warning("Ollama 模型重建跳过: %s", e)

    def restart_gateway(self) -> bool:
        """重启 OpenClaw Gateway 使配置生效"""
        try:
            result = subprocess.run(
                ["openclaw", "gateway", "restart"],
                capture_output=True,
                text=True,
                timeout=30,
            )
            if result.returncode == 0:
                logger.info("OpenClaw Gateway 已重启")
                return True
            else:
                logger.warning("Gateway 重启失败: %s", result.stderr)
                return False
        except (subprocess.TimeoutExpired, FileNotFoundError) as e:
            logger.warning("Gateway 重启跳过: %s", e)
            return False

    def list_backups(self) -> list[Path]:
        return sorted(self.backup_dir.glob("*.json"), reverse=True)

    def _backup_optional_file(
        self,
        src: Path,
        state_dir: Path,
        backup_dst: Path,
        manifest: dict[str, Any],
    ) -> None:
        if not src.exists():
            return
        backup_dst.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(src, backup_dst)
        manifest.setdefault("files", []).append({
            "original_path": str(src),
            "backup_rel_path": str(backup_dst.relative_to(state_dir)),
        })
