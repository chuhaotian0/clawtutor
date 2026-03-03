"""任务类型常量与分类

固定任务类型集，供目标解析、任务生成、考官、报告与规划师共用。
"""

# 固定任务类型（可扩展）
TASK_CATEGORIES = [
    "writing",
    "code",
    "planning",
    "command_execution",
    "file_operation",
    "web_search",
    "tool_composition",
    "reasoning",
]

TASK_CATEGORY_LABELS = {
    "writing": "写作",
    "code": "代码",
    "planning": "任务规划",
    "command_execution": "命令执行",
    "file_operation": "文件操作",
    "web_search": "网络搜索",
    "tool_composition": "多工具组合",
    "reasoning": "逻辑推理",
}

# 旧 capability/category 到新 TASK_CATEGORIES 的映射
LEGACY_CATEGORY_TO_TASK = {
    "code_generation": "code",
    "error_fixing": "code",
    "file_operations": "file_operation",
    "command_execution": "command_execution",
    "tool_calling": "tool_composition",
    "multi_step": "tool_composition",
    "web_search": "web_search",
    "project_scaffolding": "code",
    "dependency_management": "command_execution",
    "testing": "code",
    "multi_step_reasoning": "reasoning",
}


def normalize_category(category: str) -> str:
    """将旧 category 或 capability 规范化为 TASK_CATEGORIES 之一"""
    c = (category or "").strip().lower()
    if c in TASK_CATEGORIES:
        return c
    return LEGACY_CATEGORY_TO_TASK.get(c, "code")
