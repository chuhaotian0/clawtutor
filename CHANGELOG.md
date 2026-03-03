# Changelog

All notable changes to this project will be documented in this file.

## [0.1.0] - 2026-03-03

### Added

- Initial open-source release layout (`src/`, `tests/`, `docs/`, `examples/`)
- 65-unit-test baseline covering core modules
- OpenClaw Gateway host/port configurable from frontend model page
- Gateway config APIs:
  - `GET /api/gateway/config`
  - `POST /api/gateway/config`
- Operations guide with screenshots (`docs/OPERATION_GUIDE.zh-CN.md`)
- GitHub CI workflow and release workflow

### Fixed

- Sandbox file access now blocks non-sandbox paths by default
- Task quality metrics regex runtime error in task generator

### Security

- Cleaned runtime artifacts and local cache traces from OSS package
- Rechecked and removed sensitive data risks from publishable tree
