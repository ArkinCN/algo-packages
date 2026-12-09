# ACDS Algorithm Packages

独立算法包源，供 ACDS 只读调用。AI 不得修改 `run.py` / `manifest.yaml`；更新由人完成并打 Tag。

## 结构

```text
index.yaml          # 包清单（id/name/version/domain/path/status）
VERSION             # 当前版本
packages/           # 算法包（按能力域）
  vision/
  signal/
  spectral/
  ...
```

## 使用

```bash
git clone -b v1.0 --depth 1 https://github.com/ArkinCN/algo-packages.git
```

ACDS 会优先使用本地 `ACDS-algo-packages/`，找不到时按 `catalog/algorithm-source.yaml` 的 `repo/tag` 拉取；仍失败则要求在对话中上传 zip。

## 更新规则

1. 人工修改/新增包，跑包的校验；
2. 更新 `index.yaml` 与 `VERSION`；
3. 提交，打新 Tag（如 `v1.1`），推送；
4. ACDS 侧只改 `algorithm-source.yaml` 的 `tag`，不复制算法进 ACDS zip。
