"""Capture a desktop screenshot of the V2 GUI at a chosen replay time.

The GUI is the same viewer used for the demo; this tool exists so the
playback can be audited without manual clicking.  It runs one scenario, picks
the middle of the first requested movement kind (or an explicit time) and
saves the window bitmap.

Example:
    py tools/capture_v2_gui.py --scenario 4 --kind relocating \
        --output output/v2/audit_shots/gui_4ac_relocating.png
"""

from __future__ import annotations

import argparse
import sys
import tkinter as tk

from PIL import ImageGrab

from deck_rl_v2.gui import SCENARIOS, DeckDemoGUI

_MOVEMENT_KIND = {
    "recovering": "recovery",
    "relocating": "relocate",
    "launch_taxi": "launch",
    "recovery": "recovery",
    "relocate": "relocate",
    "launch": "launch",
}


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--scenario", default="4")
    parser.add_argument("--kind", default="relocating")
    parser.add_argument("--time", type=float)
    parser.add_argument("--time-limit", type=float, default=10.0)
    parser.add_argument("--deck", action="append", default=[])
    parser.add_argument("--show-deck-dialog", action="store_true")
    parser.add_argument("--output", required=True)
    args = parser.parse_args()

    name = next(
        (key for key in SCENARIOS if key.startswith(args.scenario)),
        None,
    )
    if name is None:
        raise SystemExit(f"unknown scenario {args.scenario}")

    root = tk.Tk()
    gui = DeckDemoGUI(root)
    gui.scenario_var.set(name)
    gui.time_limit_var.set(str(args.time_limit))
    deck_entries = []
    for spec in args.deck:
        parts = spec.split(":")
        if len(parts) != 4:
            raise SystemExit(
                f"--deck expects id:type:slot:folded|unfolded, got {spec!r}"
            )
        deck_entries.append(
            {
                "id": parts[0],
                "type": parts[1],
                "slot": parts[2],
                "wings": parts[3],
                "movable": False,
            }
        )
    gui.deck_aircraft = deck_entries
    if deck_entries:
        gui.deck_button.configure(text=f"甲板已有飞机（{len(deck_entries)}）")
    gui._run()

    state = {"target": args.time}

    def choose_time() -> float:
        if state["target"] is not None:
            return float(state["target"])
        plan = gui.report.plan
        movement_kind = _MOVEMENT_KIND.get(args.kind, args.kind)
        for movement in plan.movements.values():
            if movement.kind == movement_kind:
                return 0.5 * (movement.start_min + movement.end_min)
        return 0.5 * plan.makespan_min

    def _grab(widget) -> None:
        widget.update_idletasks()
        widget.update()
        x = widget.winfo_rootx()
        y = widget.winfo_rooty()
        width = max(1, widget.winfo_width())
        height = max(1, widget.winfo_height())
        image = ImageGrab.grab(bbox=(x, y, x + width, y + height))
        image.save(args.output)
        print(args.output)
        root.destroy()

    def capture_dialog() -> None:
        dialog = gui.deck_dialog
        if dialog is None:
            _grab(root)
            return
        dialog.lift()
        dialog.attributes("-topmost", True)
        dialog.update_idletasks()
        dialog.update()
        _grab(dialog)

    def capture() -> None:
        target = float(state["target"])
        gui._set_time(target)
        root.lift()
        root.attributes("-topmost", True)
        root.update_idletasks()
        root.update()
        frame = gui.simulator.frame_at(target)
        moving = [
            f"{aircraft_id}:{item.state}@({item.x:.1f},{item.y:.1f})"
            for aircraft_id, item in frame.aircraft.items()
            if item.x is not None
        ]
        print(f"target {target:.2f} min: " + ", ".join(moving))
        if args.show_deck_dialog:
            gui._open_deck_dialog()
            root.update_idletasks()
            root.update()
            root.after(900, capture_dialog)
            return
        _grab(root)

    def poll() -> None:
        if not gui.running:
            if gui.report is None:
                print("no report", file=sys.stderr)
                root.destroy()
                return
            state["target"] = choose_time()
            gui._set_time(state["target"])
            root.update_idletasks()
            root.update()
            root.after(1200, capture)
            return
        root.after(500, poll)

    root.after(500, poll)
    root.mainloop()


if __name__ == "__main__":
    main()
