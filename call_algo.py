"""算法包统一调用适配器（thin adapter，不改任何包）。

为什么需要它：
1) 30 个算法包的 `run()` 存在**两种调用约定**——
   - 扁平（20 个）：`run(values=[...], chart="i-mr")`，参数即入参名；
   - 信封（10 个）：`run(payload={...}, params={...})`，入参装在字典里。
   外部 Agent 若直接调 `run(**kwargs)`，信封型的会抛 TypeError。
2) 入口**不再靠约定猜**：每个包 manifest.yaml 必须显式声明
   `entry: "文件路径:函数名"`（如 `run.py:run`），本适配器只按该字段加载。
   缺 entry / 函数不存在 / 文件越界 / 非 Python 入口 → 明确报错，绝不盲猜 run.py。

调用方式：
    from call_algo import call_algo
    call_algo("rule/spc_control_chart", values=[...], chart="i-mr")
    call_algo("rule/iso10816_zone", rms_mm_s=4.8, machine_class="II")   # 信封型自动包 payload

纪律：
- 不修改、不生成算法包，只做"按契约加载 + 调用转接"；
- 找不到包、缺入口、签名不匹配时抛明确异常，不静默返回假结果。
"""
from __future__ import annotations

import importlib.util
import inspect
from pathlib import Path
from typing import Any

import yaml

_HOME = Path(__file__).resolve().parent
_PACKAGES = _HOME / "packages"

SUPPORTED_ENTRY_SUFFIXES = {".py"}   # 未来接非 Python 入口时在此扩展加载器


class AlgoNotFound(Exception):
    """算法包不存在：上层据此返回 404 / 明确报错，而不是假装有结果。"""


class AlgoManifestError(Exception):
    """manifest 缺契约字段或入口声明非法（缺失 entry / 路径越界 / 非 Python 入口）。"""


class AlgoEntryError(Exception):
    """entry 指向的文件不存在，或函数不存在/不可调用。"""


class AlgoSignatureError(TypeError):
    """调用的入参与该包入口函数声明不符。"""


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


def resolve_entry(package: str) -> tuple[Path, str]:
    """按 manifest.entry（文件:函数）解析出绝对路径与函数名；不做任何默认猜测。"""
    manifest = read_manifest(package)
    entry = str(manifest.get("entry") or "").strip()
    if not entry:
        raise AlgoManifestError(
            f"{package} manifest 缺少 entry 字段（要求如 entry: \"run.py:run\"）；"
            "拒绝盲猜 run.py，请补契约后重试"
        )
    file_part, sep, func_part = entry.partition(":")
    if not sep or not file_part.strip() or not func_part.strip():
        raise AlgoManifestError(f"{package} entry 格式非法：{entry!r}（应为 文件路径:函数名）")

    suffix = Path(file_part).suffix.lower()
    if suffix not in SUPPORTED_ENTRY_SUFFIXES:
        raise AlgoManifestError(
            f"{package} entry 指向非 Python 入口 {file_part!r}；当前适配器只支持 "
            f"{sorted(SUPPORTED_ENTRY_SUFFIXES)}，接入其他语言需先扩展加载器（不静默降级）"
        )

    pkg_dir = _package_dir(package)
    target = (pkg_dir / file_part).resolve()
    if pkg_dir not in target.parents:
        raise AlgoManifestError(f"{package} entry 越出包目录：{file_part!r}")
    if not target.exists():
        raise AlgoEntryError(f"{package} entry 文件不存在：{file_part!r}")
    return target, func_part.strip()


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


def call_style(package: str) -> str:
    """返回该包的调用约定：'flat' 或 'envelope'（看入口函数签名，而非固定 run）。"""
    func = load_entry(package)
    params = list(inspect.signature(func).parameters)
    return "envelope" if params[:1] == ["payload"] else "flat"


def call_algo(package: str, **kwargs: Any) -> dict:
    """统一调用：按 manifest.entry 加载函数，自动适配扁平 / 信封签名。

    - flat：func(**kwargs)
    - envelope：func(payload=kwargs, params=...)
    """
    func = load_entry(package)
    sig = inspect.signature(func)
    names = list(sig.parameters)

    if names[:1] == ["payload"]:
        payload = dict(kwargs)
        params = payload.pop("params", None) or {}
        try:
            return func(payload=payload, params=params)
        except TypeError as exc:
            raise AlgoSignatureError(
                f"{package} 为信封型，payload 需包含 {names}；实际字段 {sorted(payload)}。原始错误：{exc}"
            ) from exc

    accepted = {n for n, p in sig.parameters.items()
                if p.kind in (p.POSITIONAL_OR_KEYWORD, p.KEYWORD_ONLY)}
    extra = set(kwargs) - accepted
    if extra:
        raise AlgoSignatureError(
            f"{package} 为扁平型，不接受字段 {sorted(extra)}；可用字段 {sorted(accepted)}"
        )
    return func(**kwargs)


def list_packages() -> list[dict]:
    """列出全部包：路径、入口声明、调用约定、是否可加载。供目录检索/选型。"""
    out: list[dict] = []
    for manifest in sorted(_PACKAGES.glob("*/*/manifest.yaml")):
        pkg = manifest.parent.relative_to(_PACKAGES).as_posix()
        entry = ""
        try:
            entry = str(read_manifest(pkg).get("entry") or "")
            style = call_style(pkg)
        except Exception as exc:  # 契约不全如实标 unloadable，不掩盖
            style = "unloadable"
            entry = entry or f"加载失败：{type(exc).__name__}"
        out.append({"package": pkg, "domain": pkg.split("/")[0],
                    "entry": entry, "call_style": style})
    return out


if __name__ == "__main__":
    import json

    print(json.dumps(list_packages(), ensure_ascii=False, indent=2))
