from __future__ import annotations

from types import SimpleNamespace

import pytest

from deck_rl.domain import Pose
from deck_rl_v2.allocator import AircraftSchedule, AllocationResult
from deck_rl_v2.mission import MissionPlan, PlannedMovement


@pytest.fixture(scope="module")
def tk_root():
    tk = pytest.importorskip("tkinter")
    try:
        root = tk.Tk()
    except tk.TclError:
        pytest.skip("Tk display unavailable")
    root.withdraw()
    yield root
    try:
        root.destroy()
    except tk.TclError:
        pass


@pytest.fixture
def demo_plan(scenario_4):
    schedules = {}
    movements = {}
    for index, aircraft in enumerate(scenario_4.fleet):
        slot = scenario_4.slots[index]
        start = 2.0 + index * 2
        schedules[aircraft.id] = AircraftSchedule(
            aircraft.id, slot.id, scenario_4.runways[0].id,
            start, start + 1, {}, {}, start + 1,
            start + 3, start + 4, start + 5, start + 6, start + 6,
            launch_slot_id=slot.id, relocation_start_min=start + 1.5,
            relocation_end_min=start + 2.5,
        )
        movements[f"recovery:{aircraft.id}"] = PlannedMovement(
            aircraft.id, "recovery", start, start + 1,
            (Pose(slot.pose.x - 10, slot.pose.y, slot.pose.heading_deg), slot.pose),
            10, ("a", "b"),
        )
    allocation = AllocationResult("feasible", {i: s.slot_id for i, s in schedules.items()}, schedules,
                                  14, 14, None, "test", 0, {})
    return MissionPlan(scenario_4, allocation, allocation, movements, 14, True, (), 1, 0)


def test_dynamic_controls_stay_in_right_panel_and_snapshot_is_independent(tk_root, demo_plan):
    from deck_rl_v2.dynamic_gui import DynamicPlanningWindow

    window = DynamicPlanningWindow(tk_root, demo_plan)
    window.update()
    try:
        assert window.notebook.tab(0, "text") == "调度设置"
        assert window.settings_tab.winfo_parent() == str(window.notebook)
        assert window.baseline is not demo_plan
        assert window.baseline.schedule is not demo_plan.schedule
        window.baseline.schedule.schedules.clear()
        assert demo_plan.schedule.schedules
    finally:
        window._close()


def test_configuration_change_removes_stale_execution_result(tk_root, demo_plan):
    from deck_rl_v2.dynamic_gui import DynamicPlanningWindow

    window = DynamicPlanningWindow(tk_root, demo_plan)
    window.update()
    try:
        window.result = SimpleNamespace(end_time_min=10)
        window.play_button.configure(state="normal")
        window.export_button.configure(state="normal")
        window._invalidate_result()
        assert window.result is None
        assert str(window.play_button.cget("state")) == "disabled"
        assert str(window.export_button.cget("state")) == "disabled"
        assert window.time_var.get() == 0
    finally:
        window._close()


def test_dynamic_entry_requires_audited_two_phase_plan_and_reuses_window(tk_root, demo_plan):
    from deck_rl_v2.gui import DeckDemoGUI

    app = DeckDemoGUI(tk_root)
    tk_root.update()
    try:
        assert str(app.dynamic_button.cget("state")) == "disabled"
        app.report = SimpleNamespace(feasible=True, plan=demo_plan, scenario_path="configs/deck_v2_4ac.yaml")
        app._update_dynamic_entry()
        assert str(app.dynamic_button.cget("state")) == "disabled"
        app._solved_two_phase = True
        app._update_dynamic_entry()
        assert str(app.dynamic_button.cget("state")) == "normal"
        app.mode_var.set("单阶段（对照）")
        app._update_dynamic_entry()
        assert str(app.dynamic_button.cget("state")) == "disabled"
        app.mode_var.set("两阶段（回收位→起飞位）")
        original_scene = app.scenario_var.get()
        app.scenario_var.set("10 机（10ac）")
        app._update_dynamic_entry()
        assert str(app.dynamic_button.cget("state")) == "disabled"
        app.scenario_var.set(original_scene)
        app._update_dynamic_entry()
        app._open_dynamic_window()
        first = app.dynamic_window
        app._open_dynamic_window()
        assert app.dynamic_window is first
        first._close()
        assert app.dynamic_window is None
        assert app.report.plan is demo_plan
        assert tk_root.winfo_exists()
        app.report = None
        app._update_dynamic_entry()
        assert str(app.dynamic_button.cget("state")) == "disabled"
    finally:
        for after_id in (app.poll_after, app.resize_after):
            if after_id:
                tk_root.after_cancel(after_id)


def test_blocked_result_cannot_replay_unverified_future(tk_root, demo_plan):
    from deck_rl_v2.dynamic_gui import DynamicPlanningWindow
    from deck_rl_v2.simulator import DeckSimulatorV2

    window = DynamicPlanningWindow(tk_root, demo_plan)
    simulator = DeckSimulatorV2(demo_plan)
    result = SimpleNamespace(
        plan=demo_plan, status="blocked", end_time_min=1.25,
        controlled=True, disturbances=(), conflicts=(), events=(),
        makespan_min=14, unresolved_count=1, replan_count=1,
        total_wait_min=0, finished_count=0,
        audit=SimpleNamespace(min_clearance_m=None, feasible=False, issues=("blocked",)),
        frame_at=simulator.frame_at,
    )
    try:
        window._on_result(result)
        window._set_time(100)
        assert window.time_var.get() == pytest.approx(1.25)
        assert "未完成" in window.metrics_vars["完工时间变化"].get()
        assert window.metrics_vars["采样校验"].get() == "未完成"
        assert window.metrics_vars["累计预测冲突"].get() == "0"
        assert "预测最小间距" in window.metrics_vars
        window._next_event()
        assert window.time_var.get() == pytest.approx(1.25)
    finally:
        window._close()


def test_invalid_deviation_is_rejected_and_speed_percent_is_converted(tk_root, demo_plan, monkeypatch):
    from deck_rl_v2.dynamic_gui import DynamicPlanningWindow

    errors = []
    monkeypatch.setattr("deck_rl_v2.dynamic_gui.messagebox.showerror", lambda *args, **kwargs: errors.append(args))
    window = DynamicPlanningWindow(tk_root, demo_plan)
    window.phase_var.set("回收滑行")
    try:
        for value in ("nan", "-1", "601", "not a number"):
            window.value_var.set(value)
            window._add_disturbance()
            assert window.disturbances == []
        assert len(errors) == 4
        window.deviation_var.set("行进速度变化")
        window.value_var.set("80")
        window._add_disturbance()
        assert len(window.disturbances) == 1
        assert window.disturbances[0].mode == "speed"
        assert window.disturbances[0].value == pytest.approx(.8)
    finally:
        window._close()


def test_job_locks_settings_and_close_signals_cancellation(tk_root, demo_plan, monkeypatch):
    from deck_rl_v2.dynamic_gui import DynamicPlanningWindow

    class PendingThread:
        def __init__(self, **kwargs):
            pass
        def start(self):
            pass
    monkeypatch.setattr("deck_rl_v2.dynamic_gui.threading.Thread", PendingThread)
    window = DynamicPlanningWindow(tk_root, demo_plan)
    window._start_job("run", ((), True))
    try:
        assert window._busy
        assert all(str(widget.cget("state")) == "disabled" for widget, _ in window._configuration_widgets)
        assert window.run_button.cget("text") == "取消计算"
        window._finish_job()
        assert all(str(widget.cget("state")) == state for widget, state in window._configuration_widgets)
    finally:
        window._close()
    assert window._cancel.is_set()


def test_next_route_is_visible_without_drawing_every_future_aircraft(tk_root, demo_plan):
    from deck_rl_v2.dynamic_gui import DynamicPlanningWindow
    from deck_rl_v2.simulator import DeckSimulatorV2

    window = DynamicPlanningWindow(tk_root, demo_plan)
    window.update()
    try:
        simulator = DeckSimulatorV2(demo_plan)
        window.result = SimpleNamespace(
            plan=demo_plan, status="completed", conflicts=(),
            events=(SimpleNamespace(time_min=3, aircraft_ids=("P04",)),),
            frame_at=simulator.frame_at,
        )
        assert [m.aircraft_id for m in window._future_route_candidates(0)] == ["P04"]
        window._selected_ids = {"P02"}
        assert [m.aircraft_id for m in window._future_route_candidates(0)] == ["P02"]
        window._draw_map()
        future = window.canvas.find_withtag("future-route")
        assert len(future) == 1
        assert window.canvas.itemcget(future[0], "fill") == "#15803d"
        window.result.status = "blocked"
        window._draw_map()
        future = window.canvas.find_withtag("future-route")
        assert len(future) == 1
        assert window.canvas.itemcget(future[0], "fill") == "#b45309"
        assert window.canvas.itemcget(future[0], "dash")
    finally:
        window._close()
