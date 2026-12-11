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

## 入口契约（2026-12-11 起强制）

每个包 `manifest.yaml` 必须显式声明入口，不允许靠"约定 run.py 里的 run()"猜测：

```yaml
entry: "run.py:run"                 # ① 文件:函数（当前启用）
entry: "http://127.0.0.1:9100/run"  # ② 远程隔离调用（已预留，当前未启用）
entry: "exec:python runner.py"      # ③ 子进程隔离调用（已预留，当前未启用）
```

- 适配器 `call_algo.py` 只按 `entry` 加载；缺 entry / 函数不存在 / 越出包目录 → 明确报错；
  形态 ②③ 报 `AlgoEntryNotEnabled`（当前版本未启用，不是架构不支持）；
- **调用前强制按 `manifest.input_schema` 校验入参**，不合法抛 `AlgoSignatureError` 并中止，绝不返回 None 当结果；
- 实例运行时（`backend/app/algorithm_runtime.py`）同样按 entry 加载，不再写死 `run.py`；
- 元 Schema：仓库根 `algorithm-manifest.schema.json`（ACDS 侧副本 `ACDS/core/schemas/`；entry 为 Required）。

## 使用

```bash
git clone -b v1.2.1 --depth 1 https://github.com/ArkinCN/algo-packages.git
```

ACDS 会优先使用本地 `ACDS-algo-packages/`，找不到时按 `catalog/algorithm-source.yaml` 的 `repo/tag` 拉取；仍失败则要求在对话中上传 zip。

## 更新规则

1. 人工修改/新增包，跑包的校验；
2. 更新 `index.yaml` 与 `VERSION`；
3. 提交，打新 Tag（如 `v1.1`），推送；
4. ACDS 侧只改 `algorithm-source.yaml` 的 `tag`，不复制算法进 ACDS zip。
