"""File settings and playback model for the input-only route desktop demo.

This module has no Tk dependencies. The GUI and tests use the same scanning,
export and fixed-period replay behaviour.
"""

from __future__ import annotations

import json
import math
import os
import tempfile
from dataclasses import dataclass
from pathlib import Path

from .route import RouteResponse, plan_route
from .route.motion import RoutePose


ROOT = Path(__file__).resolve().parents[2]
SETTINGS_PATH = ROOT / "output" / "gui" / "route_json_settings.json"
ALGORITHMS = {"Hybrid A*（Dubins / Reeds–Shepp）": plan_route}


@dataclass(frozen=True)
class DemoPaths:
    input_dir: Path
    output_dir: Path

    def __post_init__(self) -> None:
        object.__setattr__(self, "input_dir", Path(self.input_dir).expanduser().resolve())
        object.__setattr__(self, "output_dir", Path(self.output_dir).expanduser().resolve())


def default_paths() -> DemoPaths:
    return DemoPaths(ROOT / "examples" / "route", ROOT / "output" / "route_gui")


def load_paths(config_path: Path | None = None) -> DemoPaths:
    """Recover defaults for missing/corrupt settings, without rewriting them.

    A saved but currently unavailable directory is retained: the GUI can report
    its scan error and let the user choose a replacement rather than silently
    losing the selected location.
    """
    path = Path(config_path) if config_path is not None else SETTINGS_PATH
    try:
        payload = json.loads(path.read_text(encoding="utf-8-sig"))
        if not isinstance(payload, dict):
            return default_paths()
        values = []
        for name in ("input_dir", "output_dir"):
            value = payload[name]
            if not isinstance(value, str) or not value.strip():
                return default_paths()
            candidate = Path(value).expanduser()
            values.append(candidate if candidate.is_absolute() else ROOT / candidate)
        return DemoPaths(*values)
    except (OSError, UnicodeError, ValueError, KeyError, TypeError):
        return default_paths()


def _atomic_json(path: Path, payload: dict) -> None:
    """Serialize before touching an existing file, then atomically replace it."""
    content = json.dumps(payload, ensure_ascii=False, indent=2, allow_nan=False) + "\n"
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = None
    try:
        with tempfile.NamedTemporaryFile(
            mode="w", encoding="utf-8", newline="\n", dir=path.parent,
            prefix=f".{path.name}.", suffix=".tmp", delete=False,
        ) as handle:
            temporary = Path(handle.name)
            handle.write(content)
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(temporary, path)
        temporary = None
    finally:
        if temporary is not None:
            temporary.unlink(missing_ok=True)


def save_paths(paths: DemoPaths, config_path: Path | None = None) -> None:
    if not paths.input_dir.is_dir():
        raise ValueError(f"输入目录不存在或不是文件夹：{paths.input_dir}")
    paths.output_dir.mkdir(parents=True, exist_ok=True)
    path = Path(config_path) if config_path is not None else SETTINGS_PATH
    _atomic_json(path, {"input_dir": str(paths.input_dir), "output_dir": str(paths.output_dir)})


def scan_inputs(input_dir: Path) -> tuple[Path, ...]:
    """List top-level JSON files, including invalid requests for visible errors."""
    directory = Path(input_dir)
    if not directory.is_dir():
        raise ValueError(f"输入目录不存在或不是文件夹：{directory}")
    return tuple(sorted(
        (path.resolve() for path in directory.iterdir() if path.is_file() and path.suffix.lower() == ".json"),
        key=lambda path: (path.name.casefold(), path.name),
    ))


def export_response(response: RouteResponse, source_path: Path, output_dir: Path) -> Path:
    """Export exactly the current response; never run the solver or overwrite input."""
    source = Path(source_path).resolve()
    stem = source.stem
    name = stem[:-6] + "_output" if stem.lower().endswith("_input") else stem + "_output"
    destination = Path(output_dir).resolve() / (name + ".json")
    if destination.resolve() == source:
        raise ValueError("输出文件不能覆盖输入文件")
    if source.exists() and destination.exists() and os.path.samefile(source, destination):
        raise ValueError("输出文件不能覆盖输入文件")
    _atomic_json(destination, response.to_dict())
    return destination


class RoutePlayback:
    """Replay only executable frames on their original seconds-based time grid."""

    def __init__(self, response: RouteResponse):
        self._frames: tuple[tuple[RoutePose, int], ...] = ()
        self.sample_period_s = 0.02
        if response.status != "FOUND" or response.is_path_accessible is not True or not response.paths:
            return
        period = response.diagnostics.get("sample_period_s", 0.02)
        if isinstance(period, bool) or not isinstance(period, (float, int)) or not math.isfinite(period) or period <= 0:
            raise ValueError("回放采样周期必须是正有限秒数")
        self.sample_period_s = float(period)
        frames = []
        for index, frame in enumerate(response.paths):
            if not isinstance(frame, (list, tuple)) or len(frame) != 4:
                raise ValueError(f"回放第 {index} 帧格式错误")
            coordinates = frame[:3]
            if any(isinstance(value, bool) or not isinstance(value, (float, int)) or not math.isfinite(value) for value in coordinates):
                raise ValueError(f"回放第 {index} 帧必须是有限坐标")
            direction = frame[3]
            if isinstance(direction, bool) or not isinstance(direction, int) or direction not in (0, 1):
                raise ValueError(f"回放第 {index} 帧方向错误")
            frames.append((RoutePose(*coordinates), direction))
        self._frames = tuple(frames)
        if not math.isfinite(self.duration_s):
            raise ValueError("回放时长超出有限数值范围")

    @property
    def has_frames(self) -> bool:
        return bool(self._frames)

    @property
    def duration_s(self) -> float:
        return max(0, len(self._frames) - 1) * self.sample_period_s

    def frame_at(self, seconds: float) -> tuple[RoutePose, int]:
        if not self._frames:
            raise ValueError("没有可播放的当前可执行路径")
        if isinstance(seconds, bool) or not isinstance(seconds, (int, float)) or not math.isfinite(seconds):
            raise ValueError("回放时间必须是有限秒数")
        value = min(self.duration_s, max(0.0, float(seconds)))
        # A tiny scale-relative reserve makes exact grid timestamps robust to
        # division roundoff (e.g. 0.06 / 0.02) without interpolating geometry.
        index = min(len(self._frames) - 1, int(math.floor(value / self.sample_period_s + 1e-10)))
        return self._frames[index]
