#!/usr/bin/env python3
"""Generate product brief DOCX with embedded screenshots."""

from __future__ import annotations

from pathlib import Path

from docx import Document
from docx.shared import Inches

ROOT = Path(__file__).resolve().parents[1]
DOCS = ROOT / "docs"
ASSETS = DOCS / "assets"
OUT = DOCS / "ClawTutor_Product_Brief.zh-CN.docx"


def add_title(doc: Document, text: str) -> None:
    p = doc.add_paragraph()
    run = p.add_run(text)
    run.bold = True
    run.font.size = doc.styles["Title"].font.size
    p.style = "Title"


def main() -> None:
    doc = Document()

    add_title(doc, "ClawTutor 产品说明（开源版）")
    doc.add_paragraph("版本：v0.1.0")
    doc.add_paragraph("日期：2026-03-03")

    doc.add_heading("1. 项目定位", level=1)
    doc.add_paragraph(
        "ClawTutor 是一个面向 OpenClaw Agent 的训练与评估平台，"
        "通过评估、改进、验证闭环持续提升代理在真实任务中的表现。"
    )

    doc.add_heading("2. 核心能力", level=1)
    for item in [
        "多模型并发评估，输出结构化能力报告",
        "自动生成改进方案并支持配置注入",
        "训练效果验证与回滚保障",
        "Web 控制台可视化管理模型、目标、报告与日志",
        "支持在前端配置 OpenClaw Gateway Host/Port",
    ]:
        doc.add_paragraph(item, style="List Bullet")

    doc.add_heading("3. 使用流程", level=1)
    for idx, item in enumerate([
        "准备 OpenClaw 配置并启动 ClawTutor Web 控制台",
        "在训练配置中设置目标与模型",
        "执行评估并生成报告",
        "生成并应用改进方案",
        "再次评估对比结果",
    ], start=1):
        doc.add_paragraph(f"{idx}. {item}")

    doc.add_heading("4. 界面示意", level=1)

    dashboard = ASSETS / "frontend-dashboard.png"
    models = ASSETS / "frontend-models-gateway.png"

    if dashboard.exists():
        doc.add_paragraph("4.1 仪表盘")
        doc.add_picture(str(dashboard), width=Inches(6.2))
    else:
        doc.add_paragraph("[缺少截图] frontend-dashboard.png")

    if models.exists():
        doc.add_paragraph("4.2 模型管理页（含 Gateway 地址配置）")
        doc.add_picture(str(models), width=Inches(6.2))
    else:
        doc.add_paragraph("[缺少截图] frontend-models-gateway.png")

    doc.add_heading("5. AI 开发声明", level=1)
    doc.add_paragraph(
        "本项目由 AI 协助开发，可能存在边界条件缺陷或环境兼容差异。"
        "建议在关键场景上线前执行完整回归测试，并结合 AI 进行日志分析与问题定位。"
    )

    doc.add_heading("6. 快速启动命令", level=1)
    doc.add_paragraph(
        "git clone https://github.com/<your-org>/clawtutor.git\n"
        "cd clawtutor\n"
        "python3 -m venv .venv\n"
        "source .venv/bin/activate\n"
        "pip3 install -r requirements-dev.txt\n"
        "OPENCLAW_CONFIG=examples/openclaw.mock.json PYTHONPATH=src "
        "python3 -m uvicorn clawtutor.web_server:app --host 127.0.0.1 --port 18800"
    )

    OUT.parent.mkdir(parents=True, exist_ok=True)
    doc.save(OUT)
    print(f"generated: {OUT}")


if __name__ == "__main__":
    main()
