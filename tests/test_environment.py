from __future__ import annotations

from collections import defaultdict
from dataclasses import FrozenInstanceError, replace

import pytest

from deck_rl import DeckOperationEnv, load_scenario
from deck_rl.baseline import HeuristicPolicy
from deck_rl.domain import ActionKind, Pose


CONFIG = "configs/ford_one_stop.yaml"


def run_heuristic() -> tuple[DeckOperationEnv, float]:
    env = DeckOperationEnv(load_scenario(CONFIG), seed=0)
    policy = HeuristicPolicy()
    total_reward = 0.0
    for _ in range(1000):
        actions = env.valid_actions()
        if not actions:
            break
        reward, done, _ = env.step(actions[policy.choose(env.observe(), actions)])
        total_reward += reward
        if done:
            break
    return env, total_reward


def test_initial_action_mask_respects_precedence_and_arrival() -> None:
    env = DeckOperationEnv(load_scenario(CONFIG))
    actions = env.valid_actions()
    labels = {action.label for action in actions}
    legal_labels = {action.label for action in env.legal_actions()}
    # First recovery is released at T+180 s, so only the initially parked jet
    # can begin its pre-relocation support work at simulation time zero.
    assert not any(label.startswith("park:P01:") for label in legal_labels)
    assert "start_task:P06:fuel:fuel" in labels
    assert "start_task:P06:disarm:weapon" in labels
    assert "start_task:P06:arm:weapon" not in labels
    assert labels <= legal_labels
    assert not any(":ins:" in label for label in labels)
    # Idling remains legal while waiting for the first recovery release.
    assert any(action.kind == ActionKind.ADVANCE for action in actions)


def test_heuristic_completes_and_reward_equals_negative_makespan() -> None:
    env, total_reward = run_heuristic()
    assert env.done
    assert not env.deadlocked, env.deadlock_reason
    assert env.makespan_min is not None
    assert abs(total_reward + env.makespan_min) < 1e-6
    assert all(env.aircraft[aid].launched_at is not None for aid in env.launch_aircraft_ids)
    summary = env.summary()
    assert summary["hard_constraints"]["relocation_after_all_recovery"] is True
    assert summary["hard_constraints"]["launch_requires_all_launch_aircraft_ins"] is True
    assert summary["configured_parameters"]["max_concurrent_launch_taxi"] == 2
    assert summary["configured_parameters"]["task_resources"]["arm"] == "weapon"
    assert (
        summary["configured_parameters"]["environment"]["motion_planner"]
        ["tow_grid_resolution_m"]
        == 4.0
    )


def test_one_stop_support_real_relocations_and_global_launch_barrier() -> None:
    env, _ = run_heuristic()
    records_by_aircraft: dict[str, list] = defaultdict(list)
    for record in env.records:
        records_by_aircraft[record.aircraft_id].append(record)

    latest_ins = 0.0
    for aircraft_id in env.launch_aircraft_ids:
        records = records_by_aircraft[aircraft_id]
        support = [record for record in records if record.operation in {"fuel", "arm", "disarm", "ins"}]
        launch = next(record for record in records if record.operation == "launch_taxi_and_takeoff")
        assert all(record.origin == record.destination for record in support)
        own_ins_done = max(record.end_min for record in support if record.operation == "ins")
        latest_ins = max(latest_ins, own_ins_done)
        assert launch.start_min >= own_ins_done - 1e-9

    first_launch = min(
        record.start_min for record in env.records if record.operation == "launch_taxi_and_takeoff"
    )
    assert first_launch >= latest_ins - 1e-9
    assert env.recovery_completed_at is not None
    assert first_launch >= env.recovery_completed_at - 1e-9
    assert all(
        record.start_min >= env.recovery_completed_at - 1e-9
        for record in env.records
        if record.operation == "relocate"
    )

    assert not any(record.operation == "transfer" for record in env.records)
    aircraft_movement_operations = {
        "recovery_taxi",
        "relocate",
        "launch_taxi_and_takeoff",
    }
    for aircraft_id, records in records_by_aircraft.items():
        movements = sorted(
            (record for record in records if record.operation in aircraft_movement_operations),
            key=lambda record: (record.start_min, record.end_min),
        )
        for previous, current in zip(movements, movements[1:]):
            assert previous.destination == current.origin, aircraft_id


def test_parallel_fuel_and_weapon_and_capacity_limits() -> None:
    env, _ = run_heuristic()
    p06 = [record for record in env.records if record.aircraft_id == "P06"]
    fuel = next(record for record in p06 if record.operation == "fuel")
    disarm = next(record for record in p06 if record.operation == "disarm")
    arm = next(record for record in p06 if record.operation == "arm")
    assert fuel.start_min == disarm.start_min
    assert arm.start_min >= disarm.end_min

    for resource, capacity in env.config.resources.items():
        intervals = [record for record in env.records if record.resource == resource]
        points = sorted({value for record in intervals for value in (record.start_min, record.end_min)})
        for point in points:
            active = sum(record.start_min <= point < record.end_min for record in intervals)
            assert active <= capacity


def test_launch_taxi_concurrency_is_a_hard_action_mask() -> None:
    config = replace(load_scenario(CONFIG), max_concurrent_launch_taxi=1)
    env = DeckOperationEnv(config, seed=0)
    policy = HeuristicPolicy()

    for _ in range(1000):
        actions = env.valid_actions()
        launch_actions = [action for action in actions if action.kind == ActionKind.LAUNCH]
        if launch_actions:
            env.step(launch_actions[0])
            assert sum(movement.purpose == "launch_taxi" for movement in env.active_movements) == 1
            assert not any(action.kind == ActionKind.LAUNCH for action in env.valid_actions())
            return
        assert actions, env.deadlock_reason
        env.step(actions[policy.choose(env.observe(), actions)])

    raise AssertionError("scenario never reached its first launch action")


def test_strict_envelope_profile_rejects_a_path_through_a_parked_aircraft() -> None:
    """The imported-scenario profile must gate on aircraft rectangles, not rays."""

    base = load_scenario(CONFIG)
    config = replace(
        base,
        environment=replace(base.environment, enforce_full_aircraft_envelope=True),
    )
    env = DeckOperationEnv(config, seed=0)
    parked = env.aircraft["P06"].pose
    assert parked is not None
    # This centre line crosses P06.  The old circular centre-line planner could
    # not express the complete moving-aircraft footprint check exercised here.
    path = (
        Pose(parked.x - 20.0, parked.y, 0.0),
        Pose(parked.x + 20.0, parked.y, 0.0),
    )
    assert not env._path_envelope_clear(
        "P01",
        path,
        start_time=0.0,
        end_time=1.0,
    )


def test_configured_support_precedence_changes_the_action_mask() -> None:
    config = replace(
        load_scenario(CONFIG),
        support_task_precedence={"arm": ("fuel",), "ins": ("arm",)},
    )
    config.validate()
    env = DeckOperationEnv(config, seed=0)

    initial_actions = env.valid_actions()
    labels = {action.label for action in initial_actions}
    assert "start_task:P06:fuel:fuel" in labels
    assert "start_task:P06:arm:weapon" not in labels
    fuel_action = next(action for action in initial_actions if action.label == "start_task:P06:fuel:fuel")
    env.step(fuel_action)

    policy = HeuristicPolicy()
    for _ in range(1000):
        actions = env.valid_actions()
        labels = {action.label for action in actions}
        if "start_task:P06:arm:weapon" in labels:
            p06 = next(item for item in config.aircraft if item.id == "P06")
            assert env.time_min >= config.task_duration_min(p06, "fuel")
            return
        assert actions, env.deadlock_reason
        env.step(actions[policy.choose(env.observe(), actions)])

    raise AssertionError("configured arm-after-fuel action never became available")


def test_public_state_and_action_queries_are_immutable_and_pure() -> None:
    env = DeckOperationEnv(load_scenario(CONFIG), seed=0)
    before = env.observe()

    legal_first = env.legal_actions()
    legal_second = env.legal_actions()

    assert legal_first == legal_second
    assert env.observe() == before
    assert not before.done
    assert {action.label for action in env.candidate_actions()} <= {
        action.label for action in legal_first
    }
    with pytest.raises(FrozenInstanceError):
        before.time_min = 10.0  # type: ignore[misc]


def test_step_result_exposes_next_state_and_candidate_actions() -> None:
    env = DeckOperationEnv(load_scenario(CONFIG), seed=0)
    action = env.candidate_actions()[0]

    result = env.step(action)

    assert result.state == env.observe()
    assert result.candidate_actions == env.candidate_actions()
    assert result.reward <= 0.0
    assert result.done == (result.terminated or result.truncated)


def test_fork_is_independent_and_replays_the_same_transition() -> None:
    env = DeckOperationEnv(load_scenario(CONFIG), seed=0)
    fork = env.fork()
    before_key = env.state_key()
    action = env.candidate_actions()[0]

    fork.step(action)

    assert env.state_key() == before_key
    assert fork.state_key() != before_key
    replay = env.fork()
    replay.step(action)
    assert replay.state_key() == fork.state_key()
    assert replay.summary() == fork.summary()
