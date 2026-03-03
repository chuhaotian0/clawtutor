# ClawTutor 操作文档（开源版）

## 1. 项目用途

ClawTutor 用于对 OpenClaw Agent 做持续训练与评估，核心流程是：

1. 生成任务并评估能力
2. 生成改进方案
3. 应用方案并再次验证

## 2. 启动前准备

```bash
git clone https://github.com/<your-org>/clawtutor.git
cd clawtutor
python3 -m venv .venv
source .venv/bin/activate
pip3 install -r requirements-dev.txt
```

准备 OpenClaw 配置文件（可用示例）：

- 示例文件：`examples/openclaw.mock.json`
- 真实环境：`~/.openclaw/openclaw.json`

## 3. 启动 Web 控制台

```bash
OPENCLAW_CONFIG=examples/openclaw.mock.json PYTHONPATH=src python3 -m uvicorn clawtutor.web_server:app --host 127.0.0.1 --port 18800
```

浏览器访问：

- `http://127.0.0.1:18800`

## 4. 页面使用说明

### 4.1 仪表盘（Dashboard）

查看系统状态、最近分数、模型数量、Gateway 连接状态、训练配置与报告。

![仪表盘](assets/frontend-dashboard.png)

### 4.2 模型管理页（重点）

在“模型管理”页可完成两件关键配置：

1. 配置 OpenClaw Gateway 地址（Host/Port）
2. 添加/测试/禁用模型

![模型管理与 Gateway 配置](assets/frontend-models-gateway.png)

## 5. 配置 OpenClaw 地址（新增入口）

操作路径：`模型管理` 页。

1. 填写 `OpenClaw Gateway Host`
2. 填写 `OpenClaw Gateway Port`
3. 点击 `保存地址`
4. 点击 `检测连接`

说明：地址会按当前配置规则写入 `data/config.json` 的 `gateway.host` 和 `gateway.port` 字段。

## 6. 常见操作流程

1. 在“训练配置”设置目标、考官模型、规划师模型并保存
2. 在“发起能力评估”点击开始评估
3. 在“评估与改进”查看报告并生成改进方案
4. 应用改进后再次评估，比较分数变化

## 7. 故障处理建议

- Gateway 离线：先检查 Host/Port，再点“检测连接”
- 模型调用失败：到“模型管理”测试单个模型连通性
- 评估异常：查看“运行日志”页的错误细节

## 8. AI 开发声明与调试建议

本项目由 AI 协助开发，可能存在边界条件问题或环境兼容差异。建议在遇到问题时使用 AI 辅助排查：

- 让 AI 分析运行日志与报错栈
- 让 AI 生成最小可复现步骤
- 让 AI 给出补丁并配套单元测试
