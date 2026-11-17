"""Document main-paragraph 240 planar single-body and coupled model.

The equations use SI units and continuous, unwrapped radians. Physical lengths
and limits are caller supplied; this module contains no guessed aircraft or
tractor dimensions. The three-state model is the first three equations of the
document model, used as a parameterized submodel for an unattached actor.

Time traces contain piecewise-constant controls and RK4 states. Playback at an
intermediate instant integrates a partial RK4 step from the preceding saved
state, rather than interpolating distance or independently rotating either body.
"""
from __future__ import annotations

from bisect import bisect_right
from dataclasses import dataclass
import math
from numbers import Real
from typing import Any, Callable, Iterable, Mapping, Sequence


MODEL_VERSION = "document_custom_v1"
TRACE_SCHEMA = "deck.document_dynamics.trace.v1"
PROFILE_SCHEMA = "deck.document_dynamics.profile.v1"
SOURCE_DOCUMENT = "整合文档_2024.1.31.docx"
SOURCE_PARAGRAPH_ZERO_BASED = 240
MAX_INTEGRATION_STEPS = 2_000_000

State3 = tuple[float, float, float]
State6 = tuple[float, float, float, float, float, float]
State = State3 | State6


class DocumentDynamicsError(ValueError):
    """A model, control, state or persisted time trace violates the contract."""


def _finite(value: Any, label: str) -> float:
    if isinstance(value, bool) or not isinstance(value, Real):
        raise DocumentDynamicsError(f"{label} must be a finite number")
    result = float(value)
    if not math.isfinite(result):
        raise DocumentDynamicsError(f"{label} must be a finite number")
    return result


def _positive(value: Any, label: str) -> float:
    result = _finite(value, label)
    if result <= 0.0:
        raise DocumentDynamicsError(f"{label} must be positive")
    return result


def _identity(value: Any, label: str) -> str:
    if not isinstance(value, str) or not value.strip():
        raise DocumentDynamicsError(f"{label} must be a nonempty string")
    return value


def _keys(raw: Mapping, allowed: set[str], label: str) -> None:
    if not isinstance(raw, Mapping):
        raise DocumentDynamicsError(f"{label} must be an object")
    unknown = set(raw) - allowed
    if unknown:
        raise DocumentDynamicsError(f"{label} has unsupported fields: {sorted(unknown)}")


def _array(raw: Any, label: str) -> tuple:
    if not isinstance(raw, (list, tuple)):
        raise DocumentDynamicsError(f"{label} must be an array")
    return tuple(raw)


def _state(raw: Sequence[float], size: int | None = None) -> State:
    if isinstance(raw, (str, bytes)):
        raise DocumentDynamicsError("state must contain 3 or 6 numeric values")
    try:
        values = tuple(_finite(v, f"state[{i}]") for i, v in enumerate(raw))
    except TypeError as exc:
        raise DocumentDynamicsError("state must contain 3 or 6 numeric values") from exc
    if len(values) not in (3, 6) or (size is not None and len(values) != size):
        raise DocumentDynamicsError(f"state must contain {size or '3 or 6'} values")
    return values


@dataclass(frozen=True)
class Control:
    """Signed longitudinal speed ``v`` (m/s), front steering ``delta`` (rad)."""
    v: float
    delta: float

    def __post_init__(self):
        object.__setattr__(self, "v", _finite(self.v, "control.v"))
        object.__setattr__(self, "delta", _finite(self.delta, "control.delta"))

    def to_dict(self) -> dict[str, float]:
        return {"v": self.v, "delta": self.delta}

    @classmethod
    def from_dict(cls, raw: Mapping) -> "Control":
        _keys(raw, {"v", "delta"}, "control")
        try:
            return cls(raw["v"], raw["delta"])
        except KeyError as exc:
            raise DocumentDynamicsError(f"missing control field {exc.args[0]}") from exc


@dataclass(frozen=True)
class DocumentDynamicsProfile:
    """Explicit parameters for the document equations, never measured defaults.

    L1 is the steering actor's wheelbase. L2 is the hitch-to-follower-reference
    length in the paragraph-240 coupled equation. A single-body profile may set L2=None.
    ``parameter_origin`` distinguishes user/document parameters from synthetic
    verification parameters; the document reference identifies the equations.
    """
    profile_id: str
    L1_m: float
    L2_m: float | None
    max_forward_speed_mps: float
    max_reverse_speed_mps: float
    max_steer_rad: float
    parameter_origin: str
    source_document: str = SOURCE_DOCUMENT
    source_paragraph_zero_based: int = SOURCE_PARAGRAPH_ZERO_BASED
    source_sha256: str | None = None

    def __post_init__(self):
        _identity(self.profile_id, "profile_id")
        _identity(self.parameter_origin, "parameter_origin")
        _identity(self.source_document, "source_document")
        object.__setattr__(self, "L1_m", _positive(self.L1_m, "L1_m"))
        if self.L2_m is not None:
            object.__setattr__(self, "L2_m", _positive(self.L2_m, "L2_m"))
        for name in ("max_forward_speed_mps", "max_reverse_speed_mps"):
            value = _finite(getattr(self, name), name)
            if value < 0.0:
                raise DocumentDynamicsError(f"{name} must be nonnegative")
            object.__setattr__(self, name, value)
        steer = _finite(self.max_steer_rad, "max_steer_rad")
        if not 0.0 <= steer < math.pi / 2:
            raise DocumentDynamicsError("max_steer_rad must be in [0, pi/2)")
        object.__setattr__(self, "max_steer_rad", steer)
        if (isinstance(self.source_paragraph_zero_based, bool)
                or not isinstance(self.source_paragraph_zero_based, int)
                or self.source_paragraph_zero_based < 0):
            raise DocumentDynamicsError("source_paragraph_zero_based must be a nonnegative integer")
        if self.source_sha256 is not None and (not isinstance(self.source_sha256, str)
                or len(self.source_sha256) != 64
                or any(c not in "0123456789abcdefABCDEF" for c in self.source_sha256)):
            raise DocumentDynamicsError("source_sha256 must be a 64-character hexadecimal digest")

    def to_dict(self) -> dict[str, Any]:
        return {"schema": PROFILE_SCHEMA, "model_version": MODEL_VERSION,
                "profile_id": self.profile_id, "L1_m": self.L1_m, "L2_m": self.L2_m,
                "max_forward_speed_mps": self.max_forward_speed_mps,
                "max_reverse_speed_mps": self.max_reverse_speed_mps,
                "max_steer_rad": self.max_steer_rad, "parameter_origin": self.parameter_origin,
                "source_document": self.source_document,
                "source_paragraph_zero_based": self.source_paragraph_zero_based,
                "source_sha256": self.source_sha256}

    @classmethod
    def from_dict(cls, raw: Mapping) -> "DocumentDynamicsProfile":
        fields = {"profile_id", "L1_m", "L2_m", "max_forward_speed_mps",
                  "max_reverse_speed_mps", "max_steer_rad", "parameter_origin",
                  "source_document", "source_paragraph_zero_based", "source_sha256"}
        _keys(raw, fields | {"schema", "model_version"}, "profile")
        if raw.get("schema") != PROFILE_SCHEMA or raw.get("model_version") != MODEL_VERSION:
            raise DocumentDynamicsError("unsupported document dynamics profile version")
        try:
            return cls(**{key: raw[key] for key in fields})
        except KeyError as exc:
            raise DocumentDynamicsError(f"missing profile field {exc.args[0]}") from exc


@dataclass(frozen=True)
class ControlSegment:
    duration_s: float
    control: Control

    def __post_init__(self):
        object.__setattr__(self, "duration_s", _positive(self.duration_s, "segment.duration_s"))
        if not isinstance(self.control, Control):
            raise DocumentDynamicsError("segment.control must be a Control")

    def to_dict(self):
        return {"duration_s": self.duration_s, "control": self.control.to_dict()}

    @classmethod
    def from_dict(cls, raw: Mapping) -> "ControlSegment":
        _keys(raw, {"duration_s", "control"}, "segment")
        try:
            return cls(raw["duration_s"], Control.from_dict(raw["control"]))
        except KeyError as exc:
            raise DocumentDynamicsError(f"missing segment field {exc.args[0]}") from exc


def validate_control(control: Control, profile: DocumentDynamicsProfile, *, allow_reverse: bool = False) -> None:
    if not isinstance(control, Control) or not isinstance(profile, DocumentDynamicsProfile):
        raise DocumentDynamicsError("control and profile must use the document model types")
    if not isinstance(allow_reverse, bool):
        raise DocumentDynamicsError("allow_reverse must be an explicit boolean")
    if control.v < 0.0 and not allow_reverse:
        raise DocumentDynamicsError("reverse motion requires explicit allow_reverse=True")
    if control.v > profile.max_forward_speed_mps or -control.v > profile.max_reverse_speed_mps:
        raise DocumentDynamicsError("control speed exceeds its source profile limit")
    if abs(control.delta) > profile.max_steer_rad:
        raise DocumentDynamicsError("control steering exceeds its source profile limit")


def _rhs(values: State, control: Control, profile: DocumentDynamicsProfile) -> State:
    x1, y1, theta1 = values[:3]
    v = control.v
    first = (v * math.cos(theta1), v * math.sin(theta1), v * math.tan(control.delta) / profile.L1_m)
    if len(values) == 3:
        return first
    if profile.L2_m is None:
        raise DocumentDynamicsError("coupled dynamics requires explicit positive L2_m")
    theta2 = values[5]
    angle = theta1 - theta2
    following_speed = v * math.cos(angle)
    return (*first, following_speed * math.cos(theta2), following_speed * math.sin(theta2),
            v * math.sin(angle) / profile.L2_m)


def rhs_single(state: Sequence[float], control: Control, profile: DocumentDynamicsProfile,
               *, allow_reverse: bool = False) -> State3:
    """The first three paragraph-240 equations with explicit actor parameters."""
    validate_control(control, profile, allow_reverse=allow_reverse)
    return _state(_rhs(_state(state, 3), control, profile), 3)


def rhs_coupled(state: Sequence[float], control: Control, profile: DocumentDynamicsProfile,
                *, allow_reverse: bool = False) -> State6:
    """The six paragraph-240 equations for a steering actor and follower."""
    validate_control(control, profile, allow_reverse=allow_reverse)
    return _state(_rhs(_state(state, 6), control, profile), 6)


def hitch_residual(state: Sequence[float], profile: DocumentDynamicsProfile) -> tuple[float, float]:
    """Return x/y residual of x1=x2+L2*cos(theta2), y1=y2+L2*sin(theta2)."""
    values = _state(state, 6)
    if profile.L2_m is None:
        raise DocumentDynamicsError("hitch residual requires explicit positive L2_m")
    return (values[0] - values[3] - profile.L2_m * math.cos(values[5]),
            values[1] - values[4] - profile.L2_m * math.sin(values[5]))


def hitch_residual_m(state: Sequence[float], profile: DocumentDynamicsProfile) -> float:
    return math.hypot(*hitch_residual(state, profile))


def rk4_step(state: Sequence[float], control: Control, duration_s: float,
             profile: DocumentDynamicsProfile, *, allow_reverse: bool = False) -> State:
    """Integrate one constant-control RK4 step; never clamp invalid controls."""
    values = _state(state)
    validate_control(control, profile, allow_reverse=allow_reverse)
    dt = _finite(duration_s, "duration_s")
    if dt < 0.0:
        raise DocumentDynamicsError("duration_s must be nonnegative")
    k1 = _state(_rhs(values, control, profile), len(values))
    if dt == 0.0:
        return values

    def shifted(derivative, factor):
        return _state(tuple(a + factor * dt * b for a, b in zip(values, derivative)), len(values))

    k2 = _state(_rhs(shifted(k1, .5), control, profile), len(values))
    k3 = _state(_rhs(shifted(k2, .5), control, profile), len(values))
    k4 = _state(_rhs(shifted(k3, 1.), control, profile), len(values))
    return _state(tuple(a + dt * (b + 2*c + 2*d + e) / 6.
                        for a, b, c, d, e in zip(values, k1, k2, k3, k4)), len(values))


@dataclass(frozen=True)
class DocumentTrace:
    profile: DocumentDynamicsProfile
    actor_profile_id: str
    initial_state: State
    segments: tuple[ControlSegment, ...]
    step_s: float
    allow_reverse: bool
    hitch_tolerance_m: float
    times_s: tuple[float, ...]
    states: tuple[State, ...]
    interval_controls: tuple[Control, ...]

    def __post_init__(self):
        if not isinstance(self.profile, DocumentDynamicsProfile):
            raise DocumentDynamicsError("trace.profile must be a DocumentDynamicsProfile")
        _identity(self.actor_profile_id, "actor_profile_id")
        _positive(self.step_s, "trace.step_s")
        _positive(self.hitch_tolerance_m, "trace.hitch_tolerance_m")
        if not isinstance(self.allow_reverse, bool):
            raise DocumentDynamicsError("allow_reverse must be an explicit boolean")
        initial = _state(self.initial_state)
        if not self.times_s or len(self.states) != len(self.times_s) or len(self.interval_controls) != len(self.times_s)-1:
            raise DocumentDynamicsError("trace states, times and controls have inconsistent lengths")
        times = tuple(_finite(t, "trace.times_s") for t in self.times_s)
        if times[0] != 0.0 or any(b<=a for a,b in zip(times,times[1:])):
            raise DocumentDynamicsError("trace times must begin at zero and be strictly increasing")
        for state in self.states:
            _state(state, len(initial))
        if tuple(self.states[0]) != initial:
            raise DocumentDynamicsError("trace initial state differs from its first saved state")
        for control in self.interval_controls:
            validate_control(control, self.profile, allow_reverse=self.allow_reverse)
        for segment in self.segments:
            if not isinstance(segment, ControlSegment):
                raise DocumentDynamicsError("trace segments must be ControlSegment values")
            validate_control(segment.control, self.profile, allow_reverse=self.allow_reverse)
        if not math.isclose(sum(s.duration_s for s in self.segments), times[-1], rel_tol=1e-12, abs_tol=1e-12):
            raise DocumentDynamicsError("trace duration differs from its control segments")
        object.__setattr__(self, "initial_state", initial)
        object.__setattr__(self, "times_s", times)
        object.__setattr__(self, "states", tuple(_state(state, len(initial)) for state in self.states))
        object.__setattr__(self, "segments", tuple(self.segments))
        object.__setattr__(self, "interval_controls", tuple(self.interval_controls))

    @property
    def duration_s(self) -> float:
        return self.times_s[-1]

    @property
    def model_kind(self) -> str:
        return "coupled" if len(self.initial_state) == 6 else "single"

    def sample(self, time_s: float) -> State:
        """Integrate the partial interval from its left saved state exactly as RK4."""
        at = _finite(time_s, "sample time_s")
        tolerance = 1e-12 * max(1.0, self.duration_s)
        if at < -tolerance or at > self.duration_s + tolerance:
            raise DocumentDynamicsError("sample time is outside the recorded trace")
        at = min(self.duration_s, max(0., at))
        index = bisect_right(self.times_s, at) - 1
        if at == self.times_s[index] or index == len(self.times_s)-1:
            return self.states[index]
        return rk4_step(self.states[index], self.interval_controls[index], at-self.times_s[index],
                        self.profile, allow_reverse=self.allow_reverse)

    state_at = sample

    def to_dict(self) -> dict[str, Any]:
        return {"schema": TRACE_SCHEMA, "model_version": MODEL_VERSION,
                "model_kind": self.model_kind, "actor_profile_id": self.actor_profile_id,
                "profile": self.profile.to_dict(), "state_units": "m,m,rad" if self.model_kind == "single" else "m,m,rad,m,m,rad",
                "control_units": "m/s,rad", "time_unit": "s", "duration_s": self.duration_s,
                "step_s": self.step_s, "allow_reverse": self.allow_reverse,
                "hitch_tolerance_m": self.hitch_tolerance_m,
                "initial_state": list(self.initial_state),
                "segments": [segment.to_dict() for segment in self.segments],
                "times_s": list(self.times_s), "states": [list(state) for state in self.states]}

    @classmethod
    def from_dict(cls, raw: Mapping) -> "DocumentTrace":
        fields = {"schema", "model_version", "model_kind", "actor_profile_id", "profile", "state_units",
                  "control_units", "time_unit", "duration_s", "step_s", "allow_reverse", "hitch_tolerance_m",
                  "initial_state", "segments", "times_s", "states"}
        _keys(raw, fields, "trace")
        if set(raw) != fields:
            raise DocumentDynamicsError(f"trace has missing fields: {sorted(fields-set(raw))}")
        if raw["schema"] != TRACE_SCHEMA or raw["model_version"] != MODEL_VERSION:
            raise DocumentDynamicsError("unsupported document dynamics trace version")
        if raw["control_units"] != "m/s,rad" or raw["time_unit"] != "s":
            raise DocumentDynamicsError("trace units differ from the document SI/radian contract")
        profile = DocumentDynamicsProfile.from_dict(raw["profile"])
        trace = integrate_controls(raw["initial_state"],
            tuple(ControlSegment.from_dict(item) for item in _array(raw["segments"], "trace.segments")), profile,
            actor_profile_id=raw["actor_profile_id"], step_s=raw["step_s"],
            allow_reverse=raw["allow_reverse"], hitch_tolerance_m=raw["hitch_tolerance_m"])
        units = "m,m,rad" if trace.model_kind == "single" else "m,m,rad,m,m,rad"
        if raw["model_kind"] != trace.model_kind or raw["state_units"] != units:
            raise DocumentDynamicsError("trace state shape/units disagree with its model")
        duration = _finite(raw["duration_s"], "trace.duration_s")
        times = tuple(_finite(t, "trace.times_s") for t in _array(raw["times_s"], "trace.times_s"))
        states = tuple(_state(state, len(trace.initial_state)) for state in _array(raw["states"], "trace.states"))
        if len(times) != len(trace.times_s) or len(states) != len(trace.states):
            raise DocumentDynamicsError("trace sample count differs from reintegrated controls")
        if abs(duration-trace.duration_s) > 1e-10 or any(abs(a-b)>1e-10 for a,b in zip(times,trace.times_s)):
            raise DocumentDynamicsError("trace timing differs from reintegrated controls")
        if any(abs(a-b)>1e-9 for before,after in zip(states,trace.states) for a,b in zip(before,after)):
            raise DocumentDynamicsError("trace state differs from reintegrated document controls")
        return trace


def integrate_controls(initial_state: Sequence[float], segments: Iterable[ControlSegment],
                       profile: DocumentDynamicsProfile, *, actor_profile_id: str,
                       step_s: float = .05, allow_reverse: bool = False,
                       hitch_tolerance_m: float = 1e-6,
                       stop_check: Callable[[], None] | None = None) -> DocumentTrace:
    """Integrate finite piecewise-constant controls without changing their limits.

    ``step_s`` and the hitch tolerance are numerical settings, not measured
    physical parameters. A coupled initial state must satisfy the source geometric
    relation; no hidden projection or replacement of either body's state occurs.
    Empty controls produce a zero-duration stationary trace.
    """
    _identity(actor_profile_id, "actor_profile_id")
    step = _positive(step_s, "step_s")
    tolerance = _positive(hitch_tolerance_m, "hitch_tolerance_m")
    values = _state(initial_state)
    initial = values
    if not isinstance(profile, DocumentDynamicsProfile):
        raise DocumentDynamicsError("profile must be a DocumentDynamicsProfile")
    if not isinstance(allow_reverse, bool):
        raise DocumentDynamicsError("allow_reverse must be an explicit boolean")
    if stop_check is not None and not callable(stop_check):
        raise DocumentDynamicsError("stop_check must be a callable or None")
    if len(values) == 6 and hitch_residual_m(values, profile) > tolerance:
        raise DocumentDynamicsError("coupled initial state violates the source hitch geometry")
    controls = tuple(segments)
    # Validate even a later segment before beginning; no illegal control is
    # silently omitted because an earlier segment happened to stop the actor.
    for segment in controls:
        if not isinstance(segment, ControlSegment):
            raise DocumentDynamicsError("segments must contain ControlSegment values")
        validate_control(segment.control, profile, allow_reverse=allow_reverse)
    if stop_check is not None:
        stop_check()
    times = [0.]
    states = [values]
    intervals = []
    for segment in controls:
        start = times[-1]
        ratio = segment.duration_s / step
        if not math.isfinite(ratio) or ratio > MAX_INTEGRATION_STEPS-len(intervals):
            raise DocumentDynamicsError("requested trace exceeds the numerical integration step budget")
        count = max(1, math.ceil(ratio))
        if count > MAX_INTEGRATION_STEPS-len(intervals):
            raise DocumentDynamicsError("requested trace exceeds the numerical integration step budget")
        for index in range(1, count+1):
            if stop_check is not None:
                stop_check()
            at = start + segment.duration_s * index / count
            if not math.isfinite(at) or at <= times[-1]:
                raise DocumentDynamicsError("control duration cannot advance finite trace time")
            values = rk4_step(values, segment.control, at-times[-1], profile, allow_reverse=allow_reverse)
            if len(values) == 6 and hitch_residual_m(values, profile) > tolerance:
                raise DocumentDynamicsError("RK4 hitch residual exceeds tolerance; reduce step_s")
            times.append(at)
            states.append(values)
            intervals.append(segment.control)
    return DocumentTrace(profile, actor_profile_id, initial, controls, step, allow_reverse,
                         tolerance, tuple(times), tuple(states), tuple(intervals))
