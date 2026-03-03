# GitHub 发布指南

## 发布前

1. 同步分支并确认改动
2. 执行测试：

```bash
python3 -m pytest -q
```

3. 更新 `CHANGELOG.md`
4. 检查文档截图与操作说明是否最新

## 版本发布（推荐流程）

```bash
git add .
git commit -m "release: v0.1.0"
git tag v0.1.0
git push origin main --tags
```

推送 tag 后，GitHub Actions 的 `release.yml` 会自动：

- 构建 `sdist` / `wheel`
- 执行测试
- 创建 GitHub Release
- 附加打包工件到 Release

## Release 文案建议

- 标题：`v0.1.0 - Open Source Initial Release`
- 重点内容：
  - 新增前端 Gateway 地址配置入口
  - 65 项单元测试通过
  - 操作文档与截图齐备
  - AI 开发声明与调试建议

## 发布后检查

1. Release 页面是否包含 `dist/*`
2. README 徽章和截图是否显示正常
3. issue/pr 模板是否可用
4. `pip install` 本地可安装验证（可选）
