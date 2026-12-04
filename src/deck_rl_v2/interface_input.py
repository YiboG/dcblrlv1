"""接口格式基准输入归一化。

接口格式（BaseData.json + layout-input .json 两份模板定义的字段）只承载业务数据；
求解器还需要编译后的场景层（甲板几何、廊道、运动学、调度声明）以及少量逐条执行字段。
本模块只做一件事：以场景模板补齐这些缺口，其余业务数据原样保留。

规则：
- 阵位位置以 ``x``/``y``/``angle`` 平铺给出，归一化时收拢为 ``location`` 对象；
- 值为 ``None`` 的键一律删除（编译器接受"缺键"，但拒绝显式 null）；
- 缺失的键只从场景模板同名记录补齐，场景模板里同样是 ``None`` 的键不补。
"""
from __future__ import annotations

import copy
import json
from pathlib import Path
from typing import Any

SCENE_SUFFIX = ".scene.json"

SITE_KEY = "ssitesID"
TYPE_KEY = "stype"
RECORD_KEYS = {
    "cursite": SITE_KEY,
    "aircraft": TYPE_KEY,
    "fixres": "id",
    "moveres": "id",
    "job": "id",
}
SCENE_BLOCKS = ("geometry", "deck", "geometryImport")


class InterfaceInputError(ValueError):
    """接口输入无法归一化为求解输入。"""


def _load_json(source: str | Path | dict[str, Any]) -> dict[str, Any]:
    if isinstance(source, dict):
        return copy.deepcopy(source)
    path = Path(source)
    try:
        text = path.read_text(encoding="utf-8-sig")
    except OSError as error:
        raise InterfaceInputError(f"{path}: 无法读取 ({error})") from error
    try:
        payload = json.loads(text)
    except json.JSONDecodeError as error:
        raise InterfaceInputError(f"{path}: 不是合法 JSON ({error})") from error
    if not isinstance(payload, dict):
        raise InterfaceInputError(f"{path}: 顶层必须是对象")
    return payload


def _drop_none(node: Any) -> Any:
    """删除值为 None 的键：编译器接受缺键，拒绝显式 null。"""
    if isinstance(node, dict):
        return {key: _drop_none(value) for key, value in node.items() if value is not None}
    if isinstance(node, list):
        return [_drop_none(item) for item in node]
    return node


def _index(records: list[Any] | None, key: str, label: str) -> dict[Any, dict[str, Any]]:
    index: dict[Any, dict[str, Any]] = {}
    for position, record in enumerate(records or []):
        if not isinstance(record, dict):
            raise InterfaceInputError(f"{label}[{position}] 必须是对象")
        identity = record.get(key)
        if identity in (None, ""):
            raise InterfaceInputError(f"{label}[{position}] 缺少 {key}")
        if identity in index:
            raise InterfaceInputError(f"{label}: {key}={identity} 重复")
        index[identity] = record
    return index


def _fill(target: dict[str, Any], source: dict[str, Any] | None, label: str,
          filled: dict[str, int]) -> None:
    """把 source 中有、target 中缺的键补进 target；source 值为 None 的键不补。"""
    if not source:
        return
    for name, value in source.items():
        if name in target or value is None:
            continue
        target[name] = copy.deepcopy(value)
        filled[label] = filled.get(label, 0) + 1


def _flatten_location(site: dict[str, Any], position: int) -> None:
    """把平铺的 x/y/angle 收拢为 location 对象；已有 location 的保持不变。"""
    if isinstance(site.get("location"), dict):
        site.pop("x", None)
        site.pop("y", None)
        site.pop("angle", None)
        return
    axes = {axis: site.pop(axis, None) for axis in ("x", "y", "angle")}
    if any(value is None for value in axes.values()):
        raise InterfaceInputError(
            f"baseData.cursite[{position}]: 缺少位置，需要 x/y/angle 或 location 对象")
    site["location"] = axes


def resolve_scene_source(source: str | Path | dict[str, Any],
                         scene: str | Path | dict[str, Any] | None) -> dict[str, Any]:
    """定位并读取场景模板；未显式给出时使用同名 ``*.scene.json`` 侧车。"""
    if scene is not None:
        return _load_json(scene)
    if isinstance(source, dict):
        raise InterfaceInputError("以字典传入接口输入时必须显式提供场景模板")
    candidate = Path(source).with_suffix(SCENE_SUFFIX)
    if not candidate.exists():
        raise InterfaceInputError(f"未找到场景模板侧车：{candidate}")
    return _load_json(candidate)


def normalize_interface_input(payload: dict[str, Any],
                              scene: dict[str, Any],
                              *,
                              report: dict[str, Any] | None = None) -> dict[str, Any]:
    """接口输入 + 场景模板 → 求解输入。``report`` 可选接收补齐统计。"""
    if not isinstance(payload, dict) or not isinstance(scene, dict):
        raise InterfaceInputError("接口输入与场景模板都必须是对象")
    base = payload.get("baseData")
    scene_base = scene.get("baseData")
    if not isinstance(base, dict) or not isinstance(scene_base, dict):
        raise InterfaceInputError("接口输入与场景模板都必须包含 baseData 对象")
    if not isinstance(scene_base.get("geometry"), dict):
        raise InterfaceInputError("场景模板缺少 baseData.geometry，无法补齐求解所需几何")

    result = _drop_none(copy.deepcopy(payload))
    result_base = result["baseData"]
    filled: dict[str, int] = {}

    for block, key in RECORD_KEYS.items():
        mine = result_base.get(block)
        theirs = _index(scene_base.get(block), key, f"场景 baseData.{block}")
        if block == "cursite":
            for position, site in enumerate(mine or []):
                _flatten_location(site, position)
        mine_index = _index(mine, key, f"baseData.{block}")
        for identity, record in mine_index.items():
            _fill(record, theirs.get(identity), f"baseData.{block}", filled)

    for block in SCENE_BLOCKS:
        if scene_base.get(block) is None:
            continue
        if block not in result_base:
            result_base[block] = copy.deepcopy(scene_base[block])
            filled[f"baseData.{block}"] = 1
        elif isinstance(result_base[block], dict):
            # 块已存在时只补缺失的键（例如 deck 的 angle_unit 等单位元数据）
            _fill(result_base[block], scene_base[block], f"baseData.{block}", filled)

    scene_batches = scene.get("batches") or []
    for position, batch in enumerate(result.get("batches") or []):
        counterpart = scene_batches[position] if position < len(scene_batches) else None
        _fill(batch, counterpart, "batches", filled)
        scene_layouts = (counterpart or {}).get("layouts") or []
        for layout_position, layout in enumerate(batch.get("layouts") or []):
            scene_layout = (scene_layouts[layout_position]
                            if layout_position < len(scene_layouts) else None)
            _fill(layout, scene_layout, "layouts", filled)
            scene_aircraft = {
                item.get("sid"): item
                for item in (scene_layout or {}).get("aircrafts") or []
                if isinstance(item, dict)
            }
            for aircraft in layout.get("aircrafts") or []:
                counterpart_aircraft = scene_aircraft.get(aircraft.get("sid"))
                _fill(aircraft, counterpart_aircraft, "aircrafts", filled)
                scene_tasks = {
                    item.get("taskID"): item
                    for item in (counterpart_aircraft or {}).get("tasks") or []
                    if isinstance(item, dict)
                }
                for task in aircraft.get("tasks") or []:
                    _fill(task, scene_tasks.get(task.get("taskID")), "tasks", filled)

    if report is not None:
        report.update(dict(sorted(filled.items())))
    return result


def load_interface_input(source: str | Path | dict[str, Any],
                         scene: str | Path | dict[str, Any] | None = None,
                         *,
                         report: dict[str, Any] | None = None) -> dict[str, Any]:
    """读取接口输入并返回可直接编译的求解输入。"""
    payload = _load_json(source)
    scene_payload = resolve_scene_source(source, scene)
    return normalize_interface_input(payload, scene_payload, report=report)
