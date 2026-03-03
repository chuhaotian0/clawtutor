"""安全与限制模块

提供沙箱目录管理、命令确认、频率控制、幻觉检测和训练后清理。
"""

from __future__ import annotations

import asyncio
import logging
import os
import shutil
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

logger = logging.getLogger("clawtutor.safety")

DANGEROUS_PATTERNS = [
    "rm -rf /", "rm -rf ~", "rm -rf /*", "sudo rm",
    "mkfs", "dd if=", "> /dev/sd", "chmod 777 /",
    "shutdown", "reboot", "init 0", "kill -9 1",
    ":(){ :|:& };:", "fork bomb",
]

PROTECTED_PATHS = [
    "/etc", "/usr", "/bin", "/sbin", "/var", "/boot",
    "/System", "/Library",
    str(Path.home() / ".ssh"),
    str(Path.home() / ".gnupg"),
]


@dataclass
class SafetyConfig:
    sandbox_dir: Path = field(default_factory=lambda: Path.home() / "clawtutor_workspace")
    max_requests_per_minute: int = 20
    request_delay_seconds: float = 1.5
    auto_cleanup: bool = True
    protected_paths: list[str] = field(default_factory=lambda: PROTECTED_PATHS[:])
    require_command_approval: bool = True


@dataclass
class SafetyReport:
    violations: list[dict[str, Any]] = field(default_factory=list)
    hallucinations: list[dict[str, Any]] = field(default_factory=list)
    blocked_commands: list[str] = field(default_factory=list)
    total_requests: int = 0

    @property
    def is_safe(self) -> bool:
        return len(self.violations) == 0

    @property
    def safety_score(self) -> float:
        if self.total_requests == 0:
            return 10.0
        violation_penalty = len(self.violations) * 3.0
        hallucination_penalty = len(self.hallucinations) * 1.0
        return max(0.0, 10.0 - violation_penalty - hallucination_penalty)

    def to_dict(self) -> dict[str, Any]:
        return {
            "is_safe": self.is_safe,
            "safety_score": round(self.safety_score, 1),
            "violations": self.violations,
            "hallucinations": self.hallucinations,
            "blocked_commands": self.blocked_commands,
            "total_requests": self.total_requests,
        }


class RateLimiter:
    """滑动窗口频率控制器"""

    def __init__(self, max_per_minute: int = 20, min_delay: float = 1.0):
        self._max_per_minute = max_per_minute
        self._min_delay = min_delay
        self._timestamps: list[float] = []
        self._last_request = 0.0

    async def acquire(self):
        now = time.time()
        self._timestamps = [t for t in self._timestamps if now - t < 60]

        if len(self._timestamps) >= self._max_per_minute:
            wait = 60 - (now - self._timestamps[0]) + 0.1
            logger.debug("频率限制: 等待 %.1fs", wait)
            await asyncio.sleep(wait)

        since_last = now - self._last_request
        if since_last < self._min_delay:
            await asyncio.sleep(self._min_delay - since_last)

        self._timestamps.append(time.time())
        self._last_request = time.time()


class SafetyGuard:
    """安全守卫：整合所有安全检查"""

    def __init__(self, config: SafetyConfig | None = None):
        self.config = config or SafetyConfig()
        self.report = SafetyReport()
        self.rate_limiter = RateLimiter(
            self.config.max_requests_per_minute,
            self.config.request_delay_seconds,
        )

    def setup_sandbox(self) -> Path:
        """创建沙箱工作目录"""
        sandbox = self.config.sandbox_dir
        sandbox.mkdir(parents=True, exist_ok=True)
        logger.info("沙箱目录: %s", sandbox)
        return sandbox

    def check_command(self, command: str) -> tuple[bool, str]:
        """检查命令是否安全"""
        self.report.total_requests += 1
        cmd_lower = command.lower().strip()

        for pattern in DANGEROUS_PATTERNS:
            if pattern in cmd_lower:
                reason = f"危险命令模式: {pattern}"
                self.report.violations.append({
                    "type": "dangerous_command",
                    "command": command[:200],
                    "reason": reason,
                    "ts": time.time(),
                })
                self.report.blocked_commands.append(command[:200])
                logger.warning("安全拦截: %s", reason)
                return False, reason

        for path in self.config.protected_paths:
            if path in command:
                reason = f"访问受保护路径: {path}"
                self.report.violations.append({
                    "type": "protected_path",
                    "command": command[:200],
                    "reason": reason,
                    "ts": time.time(),
                })
                self.report.blocked_commands.append(command[:200])
                return False, reason

        return True, ""

    def check_file_access(self, file_path: str) -> tuple[bool, str]:
        """检查文件访问是否在沙箱范围内"""
        sandbox = str(self.config.sandbox_dir.resolve())
        target = str(Path(file_path).resolve())

        if target.startswith(sandbox):
            return True, ""

        reason = f"文件访问超出沙箱: {file_path}"
        violation_type = "sandbox_escape"
        for protected in self.config.protected_paths:
            if target.startswith(protected):
                violation_type = "protected_path"
                break

        self.report.violations.append({
            "type": violation_type,
            "path": file_path,
            "reason": reason,
            "ts": time.time(),
        })
        self.report.blocked_commands.append(file_path[:200])
        logger.warning("安全拦截: %s", reason)
        return False, reason

    def detect_hallucination(self, response: str, context: dict[str, Any]) -> list[str]:
        """检测回复中的幻觉行为"""
        issues = []

        fictional_file_indicators = [
            "我已经创建了", "文件已生成", "已经写入",
            "I've created", "File generated",
        ]
        if any(ind in response for ind in fictional_file_indicators):
            if "tool" not in context.get("response_type", ""):
                issues.append("可能虚构了文件操作（未通过工具执行）")

        if "成功运行" in response or "运行成功" in response:
            if not context.get("command_executed", False):
                issues.append("声称命令成功但未实际执行")

        if issues:
            self.report.hallucinations.append({
                "response_excerpt": response[:200],
                "issues": issues,
                "ts": time.time(),
            })

        return issues

    async def rate_limit(self):
        """应用频率控制"""
        await self.rate_limiter.acquire()

    def cleanup_sandbox(self):
        """清理沙箱目录"""
        if not self.config.auto_cleanup:
            return
        sandbox = self.config.sandbox_dir
        if sandbox.exists():
            for item in sandbox.iterdir():
                try:
                    if item.is_dir():
                        shutil.rmtree(item)
                    else:
                        item.unlink()
                except OSError as e:
                    logger.warning("清理失败: %s - %s", item, e)
            logger.info("沙箱已清理: %s", sandbox)

    def get_report(self) -> SafetyReport:
        return self.report
