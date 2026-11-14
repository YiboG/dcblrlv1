"""Complete V2 program: request parsing, orchestration and fixed-step access.

This is the program-level entry point.  It composes the existing allocator,
path planner, mission builder, simulator and audit; it does not duplicate their
models.  The JSON request/result contract is documented in
``docs/v2_complete_program_design.md``.
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from .clearance import clearance_payload
from .figure import write_layout_svg
from .pipeline import (
    ScenarioReport,
    export_report,
    solve_scenario,
)
from .two_phase import solve_two_phase_scenario
from .scenario import ScenarioV2, apply_mission_input, load_scenario_v2
from .layout_input import DEFAULT_LAYOUT_INPUT, compile_layout_input
from .simulator import DeckSimulatorV2, Frame
from .viewer import write_viewer

SCHEMA_REQUEST = "deck-v2-program/1"
SCHEMA_RESULT = "deck-v2-program-result/1"


@dataclass(frozen=True)
class ProgramOptions:
    time_limit_seconds: float = 60.0
    seed: int = 7
    max_repairs: int = 3
    dt_min: float | None = None
    include_images: bool = True
    write_viewer: bool = True
    write_figure: bool = True
    two_phase: bool = True
    rl_policy_path: str | None = None
    rl_candidate: bool = False
    rl_device: str = "cpu"
    rl_launch_actions: bool = False
    rl_dispatch_actions: bool = False


@dataclass(frozen=True)
class ProgramRequest:
    scenario_path: str = ""
    options: ProgramOptions = field(default_factory=ProgramOptions)
    output_dir: str | None = None
    relocations: tuple[dict[str, Any], ...] = ()
    flights: tuple[dict[str, Any], ...] = ()
    deck_aircraft: tuple[dict[str, Any], ...] = ()
    #: Operators state contingencies as events; see deck_rl_v2.contingencies.
    contingencies: tuple[dict[str, Any], ...] = ()
    schema: str = SCHEMA_REQUEST
    layout_input_path: str | None = None
    batch_id: str | int | None = None
    layout_id: str | int | None = None

    @classmethod
    def from_dict(cls, payload: dict[str, Any]) -> "ProgramRequest":
        schema = str(payload.get("schema", SCHEMA_REQUEST))
        if schema != SCHEMA_REQUEST:
            raise ValueError(f"unsupported request schema {schema!r}")
        scenario = payload.get("scenario")
        layout_input = payload.get("layout_input", payload.get("layout_input_path"))
        if scenario and layout_input:
            raise ValueError("choose request.layout_input or the historical request.scenario, not both")
        if not scenario and not layout_input:
            layout_input = str(DEFAULT_LAYOUT_INPUT)
        raw_options = payload.get("options") or {}
        if not isinstance(raw_options, dict):
            raise ValueError("request.options must be an object")
        options = ProgramOptions(
            time_limit_seconds=float(raw_options.get("time_limit_s", 60.0)),
            seed=int(raw_options.get("seed", 7)),
            max_repairs=int(raw_options.get("max_repairs", 3)),
            dt_min=(
                None
                if raw_options.get("dt_min") is None
                else float(raw_options["dt_min"])
            ),
            include_images=bool(raw_options.get("include_images", True)),
            write_viewer=bool(raw_options.get("write_viewer", True)),
            write_figure=bool(raw_options.get("write_figure", True)),
            two_phase=bool(raw_options.get("two_phase", True)),
            rl_policy_path=(
                None
                if raw_options.get("rl_policy_path") is None
                else str(raw_options["rl_policy_path"])
            ),
            rl_candidate=bool(raw_options.get("rl_candidate", False)),
            rl_device=str(raw_options.get("rl_device", "cpu")),
            rl_launch_actions=bool(
                raw_options.get("rl_launch_actions", False)
            ),
            rl_dispatch_actions=bool(
                raw_options.get("rl_dispatch_actions", False)
            ),
        )
        relocations = payload.get("relocations") or ()
        if not isinstance(relocations, (list, tuple)):
            raise ValueError("request.relocations must be a list")
        flights = payload.get("flights") or ()
        if not isinstance(flights, (list, tuple)):
            raise ValueError("request.flights must be a list")
        deck_aircraft = payload.get("deck_aircraft") or ()
        if not isinstance(deck_aircraft, (list, tuple)):
            raise ValueError("request.deck_aircraft must be a list")
        contingencies = payload.get("contingencies") or ()
        if not isinstance(contingencies, (list, tuple)):
            raise ValueError("request.contingencies must be a list")
        return cls(
            scenario_path=str(scenario or ""),
            options=options,
            output_dir=payload.get("output_dir"),
            relocations=tuple(dict(item) for item in relocations),
            flights=tuple(dict(item) for item in flights),
            deck_aircraft=tuple(dict(item) for item in deck_aircraft),
            contingencies=tuple(dict(item) for item in contingencies),
            schema=schema,
            layout_input_path=None if layout_input is None else str(layout_input),
            batch_id=payload.get("batch_id"),
            layout_id=payload.get("layout_id"),
        )

    @classmethod
    def from_json(cls, path: str | Path) -> "ProgramRequest":
        payload = json.loads(Path(path).read_text(encoding="utf-8"))
        if not isinstance(payload, dict):
            raise ValueError("request JSON must be an object")
        return cls.from_dict(payload)

    def to_dict(self) -> dict[str, Any]:
        payload = {
            "schema": self.schema,
            "scenario": self.scenario_path,
            "options": {
                "time_limit_s": self.options.time_limit_seconds,
                "seed": self.options.seed,
                "max_repairs": self.options.max_repairs,
                "dt_min": self.options.dt_min,
                "include_images": self.options.include_images,
                "write_viewer": self.options.write_viewer,
                "write_figure": self.options.write_figure,
                "two_phase": self.options.two_phase,
                "rl_policy_path": self.options.rl_policy_path,
                "rl_candidate": self.options.rl_candidate,
                "rl_device": self.options.rl_device,
                "rl_launch_actions": self.options.rl_launch_actions,
                "rl_dispatch_actions": self.options.rl_dispatch_actions,
            },
            "output_dir": self.output_dir,
            "relocations": list(self.relocations),
            "flights": list(self.flights),
            "deck_aircraft": list(self.deck_aircraft),
            "contingencies": list(self.contingencies),
        }
        if self.layout_input_path or not self.scenario_path:
            payload.pop("scenario")
            payload["layout_input"] = self.layout_input_path or str(DEFAULT_LAYOUT_INPUT)
        if self.batch_id is not None:
            payload["batch_id"] = self.batch_id
        if self.layout_id is not None:
            payload["layout_id"] = self.layout_id
        return payload


@dataclass
class ProgramResult:
    report: ScenarioReport
    artifacts: dict[str, Path]
    schema: str = SCHEMA_RESULT
    _basedata_audit: dict[str, Any] | None = field(default=None, init=False, repr=False)

    @property
    def feasible(self) -> bool:
        return self.report.feasible

    @property
    def basedata_audit(self) -> dict[str, Any] | None:
        if not self.report.scenario.metadata.get("basedata"):
            return None
        if self._basedata_audit is None:
            if self.report.plan is None:
                self._basedata_audit = {"status": "NOT_RUN", "issues": ["No actual plan is available for BaseData execution audit."]}
            else:
                from .basedata_audit import audit_basedata_plan

                self._basedata_audit = audit_basedata_plan(self.report.scenario, self.report.plan)
        return self._basedata_audit

    @property
    def full_basedata_execution_passed(self) -> bool:
        return bool(self.feasible and self.basedata_audit and self.basedata_audit["status"] == "PASS")

    def to_dict(self) -> dict[str, Any]:
        report = self.report
        plan = report.plan
        clearance = report.clearance
        source = report.scenario.metadata.get("layout_input", {})
        return {
            "schema": self.schema,
            "scenario": report.scenario.name,
            "input": {key: source[key] for key in ("source_path", "source_sha256", "batch_id", "layout_id") if key in source},
            "feasible": report.feasible,
            "geometric_plan_feasible": report.feasible,
            "basedata_audit": self.basedata_audit,
            "full_basedata_execution_passed": self.full_basedata_execution_passed,
            "candidate_source": report.candidate_source,
            "attempts": report.attempts,
            "allocation": {
                "status": report.allocation.status,
                "solver": report.allocation.solver,
                "makespan_min": report.allocation.makespan_min,
                "objective": report.allocation.objective,
                "best_bound": report.allocation.best_bound,
            },
            "plan": None
            if plan is None
            else {
                "valid": plan.valid,
                "makespan_min": plan.makespan_min,
                "iterations": plan.iterations,
                "issues": list(plan.issues),
            },
            "clearance": None if clearance is None else clearance_payload(clearance),
            "assignments": dict(sorted(report.allocation.assignments.items())),
            "launch_assignments": dict(
                sorted(report.allocation.launch_assignments.items())
            ),
            "parking_mode": (
                "two-phase"
                if any(
                    schedule.launch_slot_id is not None
                    for schedule in report.allocation.schedules.values()
                )
                else "single"
            ),
            "diagnostics": list(report.notes),
            "artifacts": {key: str(value) for key, value in self.artifacts.items()},
        }


class DeckProgram:
    """Load one scenario, run the full pipeline and expose the fixed-step API."""

    def __init__(
        self,
        scenario: ScenarioV2,
        scenario_path: str,
        options: ProgramOptions | None = None,
        output_dir: str | Path | None = None,
    ) -> None:
        self.scenario = scenario
        self.scenario_path = scenario_path
        self.options = options or ProgramOptions()
        self.output_dir = Path(
            output_dir or f"output/v2/{scenario.name}"
        )
        self.report: ScenarioReport | None = None
        self.result: ProgramResult | None = None
        self.contingency_notes: tuple[str, ...] = ()
        self.contingency_entries: tuple[dict[str, Any], ...] = ()
        self._simulator: DeckSimulatorV2 | None = None

    @classmethod
    def from_request(cls, request: ProgramRequest) -> "DeckProgram":
        if request.relocations:
            raise NotImplementedError(
                "relocation execution is not implemented yet; "
                "see docs/v2_complete_program_design.md section 5"
            )
        if request.layout_input_path and request.scenario_path:
            raise ValueError("choose layout_input_path or the historical scenario_path, not both")
        source = request.layout_input_path or request.scenario_path or str(DEFAULT_LAYOUT_INPUT)
        unified = bool(request.layout_input_path or not request.scenario_path or Path(source).suffix.lower() == ".json")
        if unified:
            if request.flights or request.deck_aircraft or request.contingencies:
                raise ValueError("layout_input is the task source; put aircraft, tasks and contingencies in that input rather than request overrides")
            scenario = compile_layout_input(source, batch_id=request.batch_id, layout_id=request.layout_id)
        else:
            if request.batch_id is not None or request.layout_id is not None:
                raise ValueError("batch_id/layout_id require a layout_input JSON source")
            scenario = load_scenario_v2(source)
            scenario = apply_mission_input(
                scenario,
                flights=request.flights,
                deck_aircraft=request.deck_aircraft,
            )
        program = cls(
            scenario,
            str(source),
            request.options,
            request.output_dir,
        )
        # Contingencies are applied in run(): an urgent task needs the
        # insertion planner rather than a plain re-solve.
        program.contingency_entries = tuple(request.contingencies)
        return program

    @classmethod
    def from_scenario(
        cls,
        scenario_path: str | Path,
        **options: Any,
    ) -> "DeckProgram":
        return cls(
            load_scenario_v2(scenario_path),
            str(scenario_path),
            ProgramOptions(**options),
        )

    def run(self) -> ProgramResult:
        from .execution_input import prepare_execution_scenario

        self.scenario = prepare_execution_scenario(self.scenario)
        if self.contingency_entries:
            if not self.options.two_phase:
                raise ValueError(
                    "contingencies are supported in two-phase mode only"
                )
            from .contingencies import solve_with_contingencies

            baseline, notes = solve_with_contingencies(
                self.scenario,
                self.contingency_entries,
                scenario_path=self.scenario_path,
                time_limit_seconds=self.options.time_limit_seconds,
                seed=self.options.seed,
            )
            self.contingency_notes = tuple(notes)
            self.scenario = baseline.scenario
            self.report = baseline
            paths = export_report(
                self.report,
                self.output_dir,
                dt_min=self.options.dt_min,
            )
            if self.options.write_figure:
                paths["figure"] = write_layout_svg(
                    self.report,
                    self.output_dir / f"{self.scenario.name}_layout.svg",
                    include_images=self.options.include_images,
                )
            if self.options.write_viewer and self.report.plan is not None:
                paths["viewer"] = write_viewer(
                    self.report,
                    self.output_dir / f"{self.scenario.name}_viewer.html",
                    svg_path=paths.get("figure"),
                    dt_min=self.options.dt_min,
                )
            paths["result"] = self.output_dir / f"{self.scenario.name}_program.json"
            self.result = ProgramResult(self.report, paths)
            paths["result"].write_text(
                json.dumps(self.result.to_dict(), ensure_ascii=False, indent=2),
                encoding="utf-8",
            )
            if self.report.plan is not None:
                self._simulator = DeckSimulatorV2(self.report.plan)
            return self.result
        if self.options.two_phase:
            baseline = solve_two_phase_scenario(
                self.scenario,
                scenario_path=self.scenario_path,
                time_limit_seconds=self.options.time_limit_seconds,
                seed=self.options.seed,
            )
            if self.options.rl_candidate:
                if not self.options.rl_policy_path:
                    raise ValueError(
                        "rl_candidate requires options.rl_policy_path"
                    )
                if (
                    self.options.rl_dispatch_actions
                    and self.options.rl_launch_actions
                ):
                    raise ValueError(
                        "rl_dispatch_actions and rl_launch_actions are exclusive"
                    )
                if self.options.rl_dispatch_actions:
                    from .rl.dispatch import load_policy as load_dispatch_policy
                    from .rl.integration import solve_with_dispatch_candidate

                    policy, _ = load_dispatch_policy(
                        self.options.rl_policy_path,
                        device=self.options.rl_device,
                    )
                    baseline = solve_with_dispatch_candidate(
                        self.scenario,
                        baseline,
                        policy,
                        scenario_path=self.scenario_path,
                        device=self.options.rl_device,
                    )
                else:
                    from .rl.integration import solve_with_rl_candidate
                    from .rl.policy import load_policy

                    policy, _ = load_policy(
                        self.options.rl_policy_path,
                        device=self.options.rl_device,
                    )
                    baseline = solve_with_rl_candidate(
                        self.scenario,
                        baseline,
                        policy,
                        scenario_path=self.scenario_path,
                        device=self.options.rl_device,
                        launch_actions=self.options.rl_launch_actions,
                    )
            self.report = baseline
        else:
            if self.options.rl_candidate:
                raise ValueError("rl_candidate is only available in two-phase mode")
            self.report = solve_scenario(
                self.scenario,
                scenario_path=self.scenario_path,
                time_limit_seconds=self.options.time_limit_seconds,
                seed=self.options.seed,
                max_repairs=self.options.max_repairs,
            )
        if self.contingency_notes:
            # Surface the applied contingencies in the same diagnostics list
            # integrators already read, so the result explains itself.
            self.report.notes = tuple(self.report.notes) + self.contingency_notes
        paths = export_report(
            self.report,
            self.output_dir,
            dt_min=self.options.dt_min,
        )
        if self.options.write_figure:
            paths["figure"] = write_layout_svg(
                self.report,
                self.output_dir / f"{self.scenario.name}_layout.svg",
                include_images=self.options.include_images,
            )
        if self.options.write_viewer and self.report.plan is not None:
            paths["viewer"] = write_viewer(
                self.report,
                self.output_dir / f"{self.scenario.name}_viewer.html",
                svg_path=paths.get("figure"),
                dt_min=self.options.dt_min,
            )
        paths["result"] = self.output_dir / f"{self.scenario.name}_program.json"
        self.result = ProgramResult(self.report, paths)
        paths["result"].write_text(
            json.dumps(self.result.to_dict(), ensure_ascii=False, indent=2),
            encoding="utf-8",
        )
        if self.report.plan is not None:
            self._simulator = DeckSimulatorV2(self.report.plan)
        return self.result

    def recommend_layout(self):
        if self.report is None:
            raise RuntimeError("call run() before reading the recommendation")
        return self.report.allocation

    def plan_paths(self):
        if self.report is None:
            raise RuntimeError("call run() before reading the plan")
        return self.report.plan

    def audit(self):
        if self.report is None:
            raise RuntimeError("call run() before reading the audit")
        return self.report.audit, self.report.clearance

    def step(self, dt_min: float | None = None) -> Frame:
        if self._simulator is None:
            raise RuntimeError("call run() before stepping the simulation")
        return self._simulator.advance(dt_min)

    def next_poses(self, dt_min: float | None = None) -> Frame:
        if self._simulator is None:
            raise RuntimeError("call run() before stepping the simulation")
        return self._simulator.next_poses(dt_min)

    def frame_at(self, time_min: float) -> Frame:
        if self._simulator is None:
            raise RuntimeError("call run() before stepping the simulation")
        return self._simulator.frame_at(time_min)
