"""Lossless geometry editing of the unified layout JSON contract.

The editor does not select a mission or invoke the execution compiler: editing
the shared BaseData is also useful for layouts the solver cannot yet execute.
"""
from __future__ import annotations

import copy
import math
from pathlib import Path

from .layout_input import read_layout_input
from .scenario import _load_yaml_with_inheritance, load_scenario_v2


_SITE_GEOMETRY_FIELDS = (
    "zone", "row", "index", "supported_types", "envelope_length_m", "envelope_width_m",
)
_RUNWAY_FIELDS = ("width_m", "takeoff_roll_m", "climb_out_m")
_GEOMETRY_FIELDS = (
    "clearance_m", "min_turn_radius_m", "taxi_speed_mps", "kinematics", "tow", "simulation",
)


def _pose(location):
    return [float(location[key]) for key in ("x", "y", "angle")]


def _checked_pose(value, label):
    if not isinstance(value, (list, tuple)) or len(value) not in (2, 3):
        raise ValueError(f"{label} 需要 X、Y 和可选的朝向")
    result = [float(v) for v in value]
    if len(result) == 2:
        result.append(0.0)
    if not all(math.isfinite(v) for v in result):
        raise ValueError(f"{label} 的坐标和朝向必须为有限数字")
    result[2] %= 360
    return result


def _index(items, key, label):
    result = {}
    for item in items:
        identity = str(item[key])
        if identity in result:
            raise ValueError(f"{label} 存在重复编号 {identity}")
        result[identity] = item
    return result


def _same_ids(current, original, label):
    if set(current) != set(original):
        raise ValueError(
            f"统一 layout JSON 暂不支持新增、删除或重命名{label}；"
            "请在统一业务输入中显式调整相应定义、资源覆盖和任务引用后重新打开"
        )


def _site_aliases(base):
    aliases = {}
    for site in base["cursite"]:
        sid = str(site["ssitesID"])
        for field in ("ssitesID", "id", "name", "ssitesid"):
            if site.get(field) not in (None, ""):
                aliases.setdefault(str(site[field]), set()).add(sid)
    return {key: next(iter(ids)) for key, ids in aliases.items() if len(ids) == 1}


def _editor_data(payload):
    base = payload["baseData"]
    geometry = base.get("geometry")
    if not isinstance(geometry, dict):
        raise ValueError("baseData.geometry 缺失，无法编辑甲板布局")
    for key in ("rows", "keypoints"):
        if not isinstance(geometry.get(key), list):
            raise ValueError(f"baseData.geometry.{key} 需要数组")
    data = copy.deepcopy(geometry)
    data["deck"] = copy.deepcopy(base["deck"])
    data["aircraft_types"] = {}
    for item in base["aircraft"]:
        kind = str(item["stype"])
        if not isinstance(item.get("geometry"), dict):
            raise ValueError(f"baseData.aircraft[{kind}].geometry 缺失")
        data["aircraft_types"][kind] = copy.deepcopy(item["geometry"])
    data["slots"] = []
    data["runways"] = []
    for site in base["cursite"]:
        sid = str(site["ssitesID"])
        if not isinstance(site.get("geometry"), dict):
            raise ValueError(f"baseData.cursite[{sid}].geometry 缺失")
        slot = copy.deepcopy(site["geometry"])
        required = set(_SITE_GEOMETRY_FIELDS) - {"supported_types"}
        if not required.issubset(slot):
            raise ValueError(f"baseData.cursite[{sid}].geometry 缺少 {sorted(required - set(slot))}")
        slot.update(id=sid, pose=_pose(site["location"]))
        slot.setdefault("supported_types", copy.deepcopy(site.get("vsuppJZJTypes", [])))
        slot["roles"] = ["launch_staging"] if site.get("bIsToSite") else ["recovery_slot", "support_slot"]
        data["slots"].append(slot)
        if site.get("bIsToSite"):
            runway = copy.deepcopy(geometry.get("runway_defaults", {}))
            runway.update(id=sid, entry_pose=_pose(site["location"]), heading_deg=float(site["location"]["angle"]))
            data["runways"].append(runway)

    # These references protect occupied slots in the existing editor model.
    # They are not compiled missions and do not assign free-position aircraft
    # to invented slots.  All batches/layouts remain in the original payload.
    data["fleet"], data["deck_aircraft"] = [], []
    aliases = _site_aliases(base)
    for batch in payload["batches"]:
        for layout in batch["layouts"]:
            for aircraft in layout["aircrafts"]:
                reference = {"id": str(aircraft["sid"]), "type": str(aircraft["stype"])}
                if aircraft.get("scurSite") not in (None, ""):
                    reference["slot"] = aliases[str(aircraft["scurSite"])]
                    data["deck_aircraft"].append(reference)
                else:
                    data["fleet"].append(reference)
    return data


def load_editor_document(path):
    """Return ``(mutable_editor_data, original_unified_payload_or_None)``.

    YAML remains the resolved, validated legacy V2 scenario. JSON is validated
    for business references without restricting its layouts to solver features.
    """
    path = Path(path).resolve()
    if path.suffix.lower() == ".json":
        payload = read_layout_input(path)
        return _editor_data(payload), payload
    load_scenario_v2(path)
    return _load_yaml_with_inheritance(path), None


def _merge_items(original, edited, key, fields, label, *, allow_added=False):
    current = _index(edited, key, label)
    previous = _index(original, key, label)
    missing = set(previous) - set(current)
    if missing:
        raise ValueError(f"统一 layout JSON 暂不支持删除{label}；缺少 {sorted(missing)}")
    added = set(current) - set(previous)
    if added and not allow_added:
        raise ValueError(f"统一 layout JSON 暂不支持新增{label}；新增 {sorted(added)}")
    result = copy.deepcopy(original)
    for item in result:
        change = current[str(item[key])]
        for field in fields:
            if field in change:
                item[field] = copy.deepcopy(change[field])
    if allow_added:
        result.extend(copy.deepcopy(item) for item in edited if str(item[key]) in added)
    return result


def _merge_mapping(destination, source):
    """Update explicit geometry while retaining nested template extensions."""
    for key, value in source.items():
        if isinstance(value, dict) and isinstance(destination.get(key), dict):
            _merge_mapping(destination[key], value)
        else:
            destination[key] = copy.deepcopy(value)


def build_unified_output(data, original_payload=None, template_path=None):
    """Merge edited geometry into a complete, independently readable layout.

    Legacy YAML needs either its embedded ``metadata.layout_input.source_payload``
    or an explicit unified JSON template. Aircraft and site IDs must match; the
    adapter never guesses business type mappings or resource/task definitions.
    All caller-owned dictionaries remain untouched, including on failure.
    """
    if original_payload is None:
        if template_path is not None:
            original_payload = read_layout_input(template_path)
        else:
            original_payload = data.get("metadata", {}).get("layout_input", {}).get("source_payload")
    if original_payload is None:
        raise ValueError("YAML 导出统一 layout JSON 需要显式选择完整的统一 JSON 业务模板；不能由几何配置推测资源和任务")
    payload = read_layout_input(original_payload)
    baseline = _editor_data(payload)
    base = payload["baseData"]
    geometry = base["geometry"]
    types = _index(base["aircraft"], "stype", "机型")
    _same_ids(data["aircraft_types"], types, "机型")
    sites = _index(base["cursite"], "ssitesID", "阵位")
    slots = _index(data["slots"], "id", "阵位")
    old_slots = _index(baseline["slots"], "id", "阵位")
    _same_ids(slots, sites, "阵位")
    runways = _index(data.get("runways", []), "id", "弹射入口")
    old_runways = _index(baseline["runways"], "id", "弹射入口")
    removed_runways = set(old_runways) - set(runways)
    if removed_runways:
        raise ValueError(f"统一 layout JSON 暂不支持删除弹射入口；缺少 {sorted(removed_runways)}")
    added_runways = set(runways) - set(old_runways)
    unknown_runways = added_runways - set(sites)
    if unknown_runways:
        raise ValueError(f"统一 JSON 的新增起飞点必须使用已有阵位编号；未知 {sorted(unknown_runways)}")

    _merge_mapping(geometry, {field: data[field] for field in _GEOMETRY_FIELDS if field in data})
    # This legacy top-level field overrides the simulation interval during
    # compilation. Keep an explicit geometry change effective after export.
    simulation = data.get("simulation", {})
    if ("timeIntervalArrival" in payload and "recovery_interval_min" in simulation
            and simulation["recovery_interval_min"] != baseline.get("simulation", {}).get("recovery_interval_min")):
        payload["timeIntervalArrival"] = copy.deepcopy(simulation["recovery_interval_min"])

    base["deck"].update(copy.deepcopy(data["deck"]))
    for kind, definition in types.items():
        definition["geometry"].update(copy.deepcopy(data["aircraft_types"][kind]))
    changed_locations = {}
    for sid, site in sites.items():
        slot = slots[sid]
        pose = _checked_pose(slot["pose"], f"阵位 {sid}")
        original_pose = _checked_pose(_pose(site["location"]), f"原阵位 {sid}")
        if sid in runways:
            runway_pose = _checked_pose(runways[sid]["entry_pose"], f"弹射入口 {sid}")
            if pose != original_pose and runway_pose != original_pose and pose != runway_pose:
                raise ValueError(f"阵位 {sid} 与同编号弹射入口的位置或朝向不一致；它们在统一 JSON 中共用 location")
            if runway_pose != original_pose:
                pose = runway_pose
        # Preserve unchanged numeric spelling, original angles, and extensions.
        if pose != original_pose:
            site["location"].update(dict(zip(("x", "y", "angle"), pose)))
            changed_locations[sid] = site["location"]
        for field in _SITE_GEOMETRY_FIELDS:
            if field in slot and slot[field] != old_slots[sid].get(field):
                site["geometry"][field] = copy.deepcopy(slot[field])

    # A unified launch point is an existing site with an R_TO resource.  Keep
    # its location shared with the selected slot and clone the resource shape
    # from an existing launch point so the execution compiler sees a complete
    # business definition rather than an orphaned visual marker.
    if added_runways:
        templates = [item for item in base.get("fixres", []) if str(item.get("type")) == "R_TO"]
        if not templates:
            raise ValueError("无法新增起飞点：统一 JSON 缺少可复制的 R_TO 起飞资源模板")
        used_resource_ids = {str(item.get("id")) for item in base["fixres"]}
        for sid in sorted(added_runways):
            sites[sid]["bIsToSite"] = True
            if any(str(resource.get("type")) == "R_TO" and sid in {str(value) for value in resource.get("zwids", ())}
                   for resource in base["fixres"]):
                continue
            resource = copy.deepcopy(templates[0])
            resource_id = f"R_TO_{sid}"
            suffix = 2
            while resource_id in used_resource_ids:
                resource_id = f"R_TO_{sid}_{suffix}"
                suffix += 1
            resource["id"] = resource_id
            resource["name"] = f"{sid}-R_TO"
            resource["zwids"] = [sid]
            base["fixres"].append(resource)
            used_resource_ids.add(resource_id)

    # pointType=1 binds an aircraft to a site. An optional redundant location
    # must follow that site, or a saved document would fail later compilation.
    aliases = _site_aliases(base)
    for batch in payload["batches"]:
        for layout in batch["layouts"]:
            for aircraft in layout["aircrafts"]:
                sid = aliases.get(str(aircraft.get("scurSite", "")))
                if aircraft.get("pointType") == 1 and aircraft.get("location") is not None and sid in changed_locations:
                    aircraft["location"].update({key: changed_locations[sid][key] for key in ("x", "y", "angle")})

    geometry["rows"] = _merge_items(
        geometry["rows"], data["rows"], "id", ("zone", "slot_ids", "entrance_pose"), "行",
    )
    geometry["keypoints"] = _merge_items(
        geometry["keypoints"], data.get("keypoints", []), "id", ("pose",), "通道／回收点", allow_added=True,
    )
    # The unified contract declares a common set of runway dimensions.
    # Reject heterogeneous legacy runway sizes instead of losing them.
    for field in _RUNWAY_FIELDS:
        values = {item[field] for item in runways.values() if field in item}
        if len(values) > 1:
            raise ValueError(f"弹射入口 {field} 不一致，统一 JSON 仅支持公共 runway_defaults")
        if values:
            geometry.setdefault("runway_defaults", {})[field] = values.pop()
    result = read_layout_input(payload)
    _editor_data(result)
    return result
