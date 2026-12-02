"""Run archive-aligned heuristic or learned static-deck search."""
from __future__ import annotations

import argparse
import importlib.util
import json
from pathlib import Path
import sys
import time


HERE = Path(__file__).resolve().parent
REPOSITORY_ROOT = HERE.parents[3]
SOURCE_ROOT = REPOSITORY_ROOT / "src"
VENV_PACKAGES = REPOSITORY_ROOT / ".venv" / "Lib" / "site-packages"
for entry in (VENV_PACKAGES, SOURCE_ROOT):
    if entry.exists() and str(entry) not in sys.path:
        sys.path.insert(0, str(entry))

from deck_rl_v2.algorithms import solve_with_algorithm
from deck_rl_v2.layout_input import compile_layout_input


IMPORT_ROOT = (
    REPOSITORY_ROOT
    / ".bawooha-docs"
    / "imports"
    / "static-deck-solver-7c4f1e1b"
)
DEFAULT_SOURCE = IMPORT_ROOT / "13ac_input.json"


def _archive_build(raw: dict, count: int) -> dict:
    spec = importlib.util.spec_from_file_location(
        "static_deck_archive_runner", IMPORT_ROOT / "run_static.py"
    )
    if spec is None or spec.loader is None:
        raise RuntimeError("cannot load the preserved archive runner")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module.build(raw, count)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--source", type=Path, default=DEFAULT_SOURCE)
    parser.add_argument("--size", type=int, choices=(1, 4, 6, 12, 13), default=1)
    parser.add_argument(
        "--algorithm",
        choices=("static_deck_v1", "static_deck_rl_v1"),
        default="static_deck_v1",
    )
    parser.add_argument("--policy", type=Path)
    parser.add_argument("--budget", type=float, default=180.0)
    parser.add_argument("--seed", type=int, default=7)
    parser.add_argument("--out", type=Path, default=HERE / "runs" / "smoke")
    args = parser.parse_args(argv)
    if args.algorithm == "static_deck_rl_v1" and args.policy is None:
        parser.error("--policy is required for static_deck_rl_v1")

    raw = json.loads(args.source.read_text(encoding="utf-8"))
    payload = _archive_build(raw, args.size)
    # The preserved archive runner resets postOrder but filters the old launch
    # list in its previous order.  Keep strict input validation and make the
    # generated launch list agree with the newly materialized postOrder.
    layout = payload["batches"][0]["layouts"][0]
    ordered = sorted(layout["aircrafts"], key=lambda item: item["postOrder"])
    payload["baseData"]["geometry"]["batch"]["launch_order"] = [
        item["sid"] for item in ordered
    ]
    args.out.mkdir(parents=True, exist_ok=True)
    input_path = args.out / f"{args.size}ac-input.json"
    input_path.write_text(
        json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    scene = compile_layout_input(input_path)
    started = time.perf_counter()
    options = {}
    if args.policy is not None:
        options["rl_policy_path"] = str(args.policy)
    report = solve_with_algorithm(
        scene,
        algorithm=args.algorithm,
        scenario_path=str(input_path),
        time_limit_seconds=args.budget,
        seed=args.seed,
        progress=lambda message: print(message, flush=True),
        **options,
    )
    summary = {
        "algorithm": args.algorithm,
        "size": args.size,
        "feasible": report.feasible,
        "allocation_status": report.allocation.status,
        "allocation_solver": report.allocation.solver,
        "makespan_min": report.allocation.makespan_min,
        "wall_seconds": time.perf_counter() - started,
        "execution": report.execution,
        "notes": list(report.notes),
    }
    (args.out / "summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    print(json.dumps(summary, ensure_ascii=False), flush=True)
    return 0 if report.feasible else 1


if __name__ == "__main__":
    raise SystemExit(main())
