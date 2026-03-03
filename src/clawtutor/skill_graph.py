"""V2 能力图谱与任务蓝图模型。

本模块负责：
1) 将结构化目标映射为 SkillGraph（能力节点 + 依赖边）
2) 提供 TaskBlueprint 数据结构，作为任务生成中间层
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any


@dataclass
class CapabilityUnit:
    """原子能力单元。"""

    id: str
    name: str
    category: str
    level: int = 1
    constraints: list[str] = field(default_factory=list)
    acceptance: list[str] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return {
            "id": self.id,
            "name": self.name,
            "category": self.category,
            "level": self.level,
            "constraints": self.constraints,
            "acceptance": self.acceptance,
        }


@dataclass
class SkillEdge:
    """能力依赖边：source 先于 target。"""

    source: str
    target: str
    relation: str = "prerequisite"

    def to_dict(self) -> dict[str, str]:
        return {
            "source": self.source,
            "target": self.target,
            "relation": self.relation,
        }


@dataclass
class SkillGraph:
    """能力图谱。"""

    goal: str
    nodes: list[CapabilityUnit] = field(default_factory=list)
    edges: list[SkillEdge] = field(default_factory=list)
    metadata: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return {
            "goal": self.goal,
            "nodes": [n.to_dict() for n in self.nodes],
            "edges": [e.to_dict() for e in self.edges],
            "metadata": self.metadata,
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "SkillGraph":
        nodes = [
            CapabilityUnit(
                id=n.get("id", ""),
                name=n.get("name", n.get("id", "")),
                category=n.get("category", "code"),
                level=int(n.get("level", 1)),
                constraints=list(n.get("constraints", [])),
                acceptance=list(n.get("acceptance", [])),
            )
            for n in data.get("nodes", [])
            if isinstance(n, dict)
        ]
        edges = [
            SkillEdge(
                source=e.get("source", ""),
                target=e.get("target", ""),
                relation=e.get("relation", "prerequisite"),
            )
            for e in data.get("edges", [])
            if isinstance(e, dict)
        ]
        return cls(
            goal=str(data.get("goal", "")),
            nodes=nodes,
            edges=edges,
            metadata=dict(data.get("metadata", {})),
        )


@dataclass
class TaskBlueprint:
    """任务蓝图：执行任务前的标准化中间表示。"""

    task_id: str
    category: str
    skills_required: list[str]
    prerequisites: list[str]
    difficulty: int
    expected_artifacts: list[str]
    safety_contract: list[str]
    tool_contract: list[str]
    eval_rubric: list[str]
    prompt_template: str
    template_context: dict[str, str] = field(default_factory=dict)
    task_kind: str = "base"  # base | transfer | adversarial

    def render_description(self) -> str:
        desc = self.prompt_template
        for key, value in self.template_context.items():
            desc = desc.replace("{" + key + "}", value)
        return desc

    def to_dict(self) -> dict[str, Any]:
        return {
            "task_id": self.task_id,
            "category": self.category,
            "skills_required": self.skills_required,
            "prerequisites": self.prerequisites,
            "difficulty": self.difficulty,
            "expected_artifacts": self.expected_artifacts,
            "safety_contract": self.safety_contract,
            "tool_contract": self.tool_contract,
            "eval_rubric": self.eval_rubric,
            "prompt_template": self.prompt_template,
            "template_context": self.template_context,
            "task_kind": self.task_kind,
        }


def build_skill_graph_from_goal(goal_structured: dict[str, Any], goal_text: str) -> SkillGraph:
    """从结构化目标构建简化 SkillGraph。

    规则：
    - task_categories 直接映射到一级能力节点
    - sub_goals 映射为二级能力节点，依赖于最近的类别节点
    - edges 按节点顺序串联，形成最小可执行依赖图
    """
    categories = [
        str(c) for c in goal_structured.get("task_categories", []) if str(c).strip()
    ] or ["code"]
    sub_goals = [str(s) for s in goal_structured.get("sub_goals", []) if str(s).strip()]
    safety_rules = [
        str(s) for s in goal_structured.get("safety_rules", []) if str(s).strip()
    ]

    nodes: list[CapabilityUnit] = []
    edges: list[SkillEdge] = []

    # 一级节点：按任务类别建模
    for index, category in enumerate(categories, start=1):
        node_id = f"cap_{category}_{index}"
        nodes.append(
            CapabilityUnit(
                id=node_id,
                name=f"{category}_core",
                category=category,
                level=1,
                constraints=safety_rules,
                acceptance=[f"完成 {category} 类任务"],
            )
        )

    # 顺序依赖（轻约束）
    for i in range(1, len(nodes)):
        edges.append(SkillEdge(source=nodes[i - 1].id, target=nodes[i].id))

    # 二级节点：子目标依赖最近类别节点
    for i, sg in enumerate(sub_goals, start=1):
        parent = nodes[(i - 1) % len(nodes)]
        node_id = f"subgoal_{i}"
        nodes.append(
            CapabilityUnit(
                id=node_id,
                name=sg[:40],
                category=parent.category,
                level=2,
                constraints=safety_rules,
                acceptance=[f"达成子目标: {sg[:50]}"],
            )
        )
        edges.append(SkillEdge(source=parent.id, target=node_id))

    return SkillGraph(
        goal=goal_text,
        nodes=nodes,
        edges=edges,
        metadata={
            "domain": goal_structured.get("domain", "general"),
            "difficulty": goal_structured.get("difficulty", "medium"),
            "technologies": goal_structured.get("key_technologies", []),
        },
    )
