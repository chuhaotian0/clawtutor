# Contributing

感谢你对 ClawTutor 的贡献。

## 开发环境

1. 安装 Python 3.10+
2. 安装依赖：

```bash
python3 -m venv .venv
source .venv/bin/activate
pip3 install -r requirements-dev.txt
pip3 install -e .
```

## 提交前检查

```bash
python3 -m pytest -q
```

## 提交规范

- 保持改动最小且聚焦
- 代码中新增逻辑请附带单元测试
- 不要提交本地生成数据（`data/`）或敏感配置
- 提交 PR 时说明：问题、方案、验证结果
