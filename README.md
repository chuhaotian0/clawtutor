# ClawTutor

![Python](https://img.shields.io/badge/Python-3.10%2B-3776AB?logo=python&logoColor=white)
![License](https://img.shields.io/badge/License-MIT-green)
![Tests](https://img.shields.io/badge/Tests-65%20passed-brightgreen)
![Status](https://img.shields.io/badge/Release-Ready-0ea5e9)
<img width="1024" height="1024" alt="ChatGPT Image 2026年3月3日 17_34_22_副本" src="https://github.com/user-attachments/assets/db6c8793-1326-41c7-96a1-547212f55aee" />


OpenClaw 智能体训练系统：通过“评估 -> 改进 -> 验证”的闭环，持续提升代理在真实任务中的稳定性和执行质量。

## 快速导航

- 操作文档（含截图）：`docs/OPERATION_GUIDE.zh-CN.md`
- 产品说明（Word，含截图）：`docs/ClawTutor_Product_Brief.zh-CN.docx`
- 项目介绍：`docs/INTRODUCTION.zh-CN.md`
- 开源检查清单：`docs/OPEN_SOURCE_CHECKLIST.zh-CN.md`
- 发布指南：`docs/GITHUB_RELEASE_GUIDE.zh-CN.md`
- 示例 OpenClaw 配置：`examples/openclaw.mock.json`

## 3 分钟上手

```bash
git clone https://github.com/<your-org>/clawtutor.git
cd clawtutor
python3 -m venv .venv
source .venv/bin/activate
pip3 install -r requirements-dev.txt

# 使用 mock 配置快速启动 Web 控制台
OPENCLAW_CONFIG=examples/openclaw.mock.json PYTHONPATH=src python3 -m uvicorn clawtutor.web_server:app --host 127.0.0.1 --port 18800
```

浏览器打开：`http://127.0.0.1:18800`

## 前端界面预览

### 仪表盘

![仪表盘](docs/assets/frontend-dashboard.png)

### 模型管理（含 OpenClaw 地址配置入口）

![模型管理与 Gateway 配置](docs/assets/frontend-models-gateway.png)

## 核心能力

- 多模型评估：多考官并发打分，输出结构化维度报告
- 改进方案生成：基于评估结果自动产出优化方案
- 安全回滚：改进无效时自动回滚，避免训练退化
- Web 控制台：可视化查看训练状态、日志、报告和改进历史
- OpenClaw 地址可配置：模型管理页可直接保存 Gateway Host/Port

## 配置方式

### 方式 A：命令行启动参数

```bash
./run.sh --goal "提升工具调用准确率" --iterations 3
```

### 方式 B：配置文件

1. 复制：

```bash
cp config.example.json config.json
```

2. 编辑关键字段：

- `goal`: 训练目标与轮次
- `gateway.host` / `gateway.port`: OpenClaw Gateway 地址
- `data_dir`: 运行数据目录

3. 启动：

```bash
./run.sh --config config.json
```

## 项目结构

```text
src/clawtutor/              # 主源码
tests/                      # 单元测试
scripts/                    # 回归与辅助脚本
docs/                       # 文档与截图
examples/                   # 示例配置
.github/workflows/          # CI / Release 工作流
```

## 测试与质量

```bash
python3 -m pytest -q
python3 -m pytest -q -p no:cacheprovider
```

当前测试基线：`65 passed`。

## GitHub 发布建议

1. 先跑测试：`python3 -m pytest -q`
2. 更新 `CHANGELOG.md`
3. 打 Tag：`v0.x.y`
4. 推送 Tag 触发 Release 工作流（自动打包并上传工件）

详细步骤见：`docs/GITHUB_RELEASE_GUIDE.zh-CN.md`

## 常见问题（FAQ）

### 1) 为什么评分是 0.0？

通常是模型或 Gateway 未正确连通。先在“模型管理”里测试模型，再检查 Gateway 地址与端口。

### 2) 如何切换 OpenClaw 地址？

进入“模型管理”页，填写 `OpenClaw Gateway Host/Port` 并点击“保存地址”。

### 3) 如何保证不泄露 key？

不要把真实 key 写入仓库文件；仅通过环境变量注入。提交前执行敏感信息扫描。

## 安全说明

- 配置修改前自动备份
- 改进失败支持回滚
- 推荐在测试环境先验证，再用于生产

## AI 开发声明

本项目由 AI 协助开发与维护，可能仍存在边界缺陷和环境兼容问题。建议在关键场景使用 AI 辅助调试（日志分析、最小复现、补丁生成与测试补齐）。

## License

MIT（见 `LICENSE`）
