"""算法包统一调用适配器（thin adapter，不改任何包）。

三条硬规矩：
1) 入口显式：每个包 manifest.yaml 必须声明 `entry`，本适配器只按它加载，不猜 run.py。
2) 入参先校验：调用前用 manifest.input_schema 做 JSON Schema 校验，不合法直接抛
   AlgoSignatureError 并中止——绝不允许"悄悄返回 None"的失败形态。
3) 调用约定自适应：扁平 / 信封两种签名自动转接，调用方只写一次。

支持的 entry 形态（2026-12-11 起）：
- `文件.py:函数名`  —— 当前版本启用（进程内加载）
- `http://host:port/path` —— 预留：远程隔离进程调用（当前版本未启用，配置后明确报错）
- `exec:命令`       —— 预留：子进程/容器隔离调用（当前版本未启用，配置后明确报错）

调用方式：
    from call_algo import call_algo
    call_algo("rule/spc_control_chart", values=[...], chart="i-mr")
    call_algo("rule/iso10816_zone", rms_mm_s=4.8)   # 信封型自动包 payload
"""
from __future__ import annotations

import importlib.util
import inspect
from pathlib import Path
from typing import Any

import yaml

_HOME = Path(__file__).resolve().parent
_PACKAGES = _HOME / "packages"

SUPPORTED_ENTRY_SUFFIXES = {".py"}   # 进程内加载当前只启用 Python
ENTRY_KIND_LOCAL = "python_local"
ENTRY_KIND_HTTP = "http_remote"
ENTRY_KIND_EXEC = "exec_process"


class AlgoNotFound(Exception):
    """算法包不存在：上层据此返回 404 / 明确报错，而不是假装有结果。"""


class AlgoManifestError(Exception):
    """manifest 缺契约字段或入口声明非法。"""


class AlgoEntryNotEnabled(AlgoManifestError):
    """入口形态合法但当前版本未启用（http/exec 为架构预留位，不是"不支持"）。"""


class AlgoEntryError(Exception):
    """entry 指向的文件不存在，或函数不存在/不可调用。"""


class AlgoArgumentError(Exception):
    """入参不符合 manifest.input_schema（缺必填、类型错、枚举越界等）。"""


class AlgoSignatureError(AlgoArgumentError):
    """入参与契约/函数签名不符。保留旧名兼容，父类是 AlgoArgumentError。"""


def _package_dir(package: str) -> Path:
    pkg_dir = (_PACKAGES / package).resolve()
    if not pkg_dir.is_dir():
        raise AlgoNotFound(f"算法包不存在：{package}（期望 {pkg_dir}）")
    if _PACKAGES.resolve() not in pkg_dir.parents:
        raise AlgoNotFound(f"非法包路径：{package}")
    return pkg_dir


def read_manifest(package: str) -> dict[str, Any]:
    """读取包的 manifest；缺失或非法 YAML 时明确报错。"""
    manifest = _package_dir(package) / "manifest.yaml"
    if not manifest.exists():
        raise AlgoManifestError(f"{package} 缺 manifest.yaml（入口必须由 manifest.entry 声明）")
    try:
        data = yaml.safe_load(manifest.read_text(encoding="utf-8")) or {}
    except yaml.YAMLError as exc:
        raise AlgoManifestError(f"{package} manifest.yaml 非法 YAML：{exc}") from exc
    if not isinstance(data, dict):
        raise AlgoManifestError(f"{package} manifest.yaml 顶层必须是映射")
    return data


def parse_entry(entry: str) -> tuple[str, str, str]:
    """把 entry 解析成 (kind, 目标, 函数名)；不做任何默认猜测。

    - 文件:函数 → (python_local, 文件, 函数)
    - http(s)://... → (http_remote, url, "")
    - exec:命令 → (exec_process, 命令, "")
    """
    raw = (entry or "").strip()
    if not raw:
        raise AlgoManifestError(
            'manifest 缺少 entry 字段（要求如 entry: "run.py:run"）；拒绝盲猜 run.py'
        )
    lowered = raw.lower()
    if lowered.startswith(("http://", "https://")):
        return ENTRY_KIND_HTTP, raw, ""
    if lowered.startswith("exec:"):
        command = raw.split(":", 1)[1].strip()
        if not command:
            raise AlgoManifestError(f"entry 的 exec 形态缺少命令：{raw!r}")
        return ENTRY_KIND_EXEC, command, ""

    file_part, sep, func_part = raw.partition(":")
    if not sep or not file_part.strip() or not func_part.strip():
        raise AlgoManifestError(
            f"entry 格式非法：{raw!r}（应为 文件路径:函数名 / http(s)://… / exec:命令）"
        )
    return ENTRY_KIND_LOCAL, file_part.strip(), func_part.strip()


def entry_kind(package: str) -> str:
    kind, _, _ = parse_entry(str(read_manifest(package).get("entry") or ""))
    return kind


def resolve_entry(package: str) -> tuple[Path, str]:
    """解析本地 Python 入口；http/exec 形态明确提示"当前版本未启用"（已预留扩展位）。"""
    manifest = read_manifest(package)
    kind, target_part, func_part = parse_entry(str(manifest.get("entry") or ""))

    if kind == ENTRY_KIND_HTTP:
        raise AlgoEntryNotEnabled(
            f"{package} entry 为远程调用 {target_part}；该形态已预留但当前版本未启用"
            "（需接入隔离进程/HTTP 客户端后开启）"
        )
    if kind == ENTRY_KIND_EXEC:
        raise AlgoEntryNotEnabled(
            f"{package} entry 为进程隔离调用 exec:{target_part}；该形态已预留但当前版本未启用"
            "（需接入子进程沙箱后开启）"
        )

    suffix = Path(target_part).suffix.lower()
    if suffix not in SUPPORTED_ENTRY_SUFFIXES:
        raise AlgoManifestError(
            f"{package} entry 文件类型 {target_part!r} 当前版本未启用；"
            f"进程内加载仅启用 {sorted(SUPPORTED_ENTRY_SUFFIXES)}，其他语言请走 http/exec 形态"
        )

    pkg_dir = _package_dir(package)
    target = (pkg_dir / target_part).resolve()
    if pkg_dir not in target.parents:
        raise AlgoManifestError(f"{package} entry 越出包目录：{target_part!r}")
    if not target.exists():
        raise AlgoEntryError(f"{package} entry 文件不存在：{target_part!r}")
    return target, func_part


def load_entry(package: str):
    """加载 entry 指向的函数（不是模块），供调用方直接用。"""
    target, func_name = resolve_entry(package)
    module_name = f"algo_{package.replace('/', '_')}_{target.stem}"
    spec = importlib.util.spec_from_file_location(module_name, target)
    if spec is None or spec.loader is None:
        raise AlgoEntryError(f"{package} 入口无法加载：{target}")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    func = getattr(module, func_name, None)
    if func is None or not callable(func):
        raise AlgoEntryError(f"{package} entry 函数不存在或不可调用：{func_name}（文件 {target.name}）")
    return func


def validate_input(package: str, manifest: dict[str, Any], payload: dict[str, Any]) -> None:
    """按 manifest.input_schema 强制校验入参；不合法直接抛 AlgoSignatureError。

    纪律：校验不通过就中止，绝不把非法入参送进算法函数、更不允许"返回 None 当结果"。
    schema 未声明 additionalProperties 时按 JSON Schema 默认（允许额外字段）。
    """
    schema = manifest.get("input_schema") or {}
    if not isinstance(schema, dict) or not schema:
        raise AlgoManifestError(f"{package} 缺 input_schema，无法校验入参（拒绝盲调）")
    try:
        from jsonschema import Draft202012Validator
        from jsonschema.exceptions import ValidationError
    except ImportError as exc:  # 依赖缺失也绝不静默放行
        raise AlgoManifestError(
            "缺少 jsonschema 依赖，无法执行入参契约校验；请先安装 jsonschema（不做无校验调用）"
        ) from exc

    validator = Draft202012Validator(schema)
    try:
        validator.validate(payload)
    except ValidationError as exc:
        location = ".".join(str(p) for p in exc.absolute_path) or "(根)"
        raise AlgoSignatureError(
            f"{package} 入参不符合契约：字段 {location} — {exc.message}；"
            f"请按 manifest.input_schema 传参（本次调用已中止）"
        ) from exc


def call_style(package: str) -> str:
    """返回该包的调用约定：'flat' 或 'envelope'（看入口函数签名，而非固定 run）。"""
    func = load_entry(package)
    params = list(inspect.signature(func).parameters)
    return "envelope" if params[:1] == ["payload"] else "flat"


def call_algo(package: str, **kwargs: Any) -> dict:
    """统一调用：按 manifest.entry 加载 → 按 input_schema 校验 → 自适应签名调用。

    - flat：func(**payload)
    - envelope：func(payload=payload, params=...)
    任何一步不合契约都抛明确异常，不返回"看起来像结果"的空值。
    """
    manifest = read_manifest(package)
    func = load_entry(package)
    sig = inspect.signature(func)
    names = list(sig.parameters)
    envelope = names[:1] == ["payload"]

    payload = dict(kwargs)
    params = payload.pop("params", None) or {}
    # 关键：先校验，再执行。信封型 payload 与扁平型 kwargs 都按 input_schema 校验。
    validate_input(package, manifest, payload)
    if params and not isinstance(params, dict):
        raise AlgoSignatureError(f"{package} 的 params 必须是字典，收到 {type(params).__name__}")

    if envelope:
        try:
            return func(payload=payload, params=params)
        except TypeError as exc:
            raise AlgoSignatureError(
                f"{package} 为信封型，payload 需包含 {names}；实际字段 {sorted(payload)}。原始错误：{exc}"
            ) from exc

    accepted = {n for n, p in sig.parameters.items()
                if p.kind in (p.POSITIONAL_OR_KEYWORD, p.KEYWORD_ONLY)}
    extra = set(payload) - accepted
    if extra:
        raise AlgoSignatureError(
            f"{package} 为扁平型，不接受字段 {sorted(extra)}；可用字段 {sorted(accepted)}"
        )
    return func(**payload)


def list_packages() -> list[dict]:
    """列出全部包：路径、入口声明与形态、调用约定、是否可加载。"""
    out: list[dict] = []
    for manifest_path in sorted(_PACKAGES.glob("*/*/manifest.yaml")):
        pkg = manifest_path.parent.relative_to(_PACKAGES).as_posix()
        entry = ""
        kind = ""
        load_error = ""
        try:
            manifest = read_manifest(pkg)
            entry = str(manifest.get("entry") or "")
            kind = entry_kind(pkg)
            style = call_style(pkg)
        except Exception as exc:  # 契约不全如实标 unloadable，不掩盖
            style = "unloadable"
            load_error = f"{type(exc).__name__}: {exc}"
        out.append({"package": pkg, "domain": pkg.split("/")[0],
                    "entry": entry, "entry_kind": kind,
                    "call_style": style, "load_error": load_error})
    return out


if __name__ == "__main__":
    import json

    print(json.dumps(list_packages(), ensure_ascii=False, indent=2))
