from __future__ import annotations

import pytest

from deck_rl_v2.gui import prepare_gui_execution_scenario, projection_for, render_aircraft_rgba
from deck_rl_v2.scenario import load_scenario_v2

CONFIGS = __import__("pathlib").Path(__file__).resolve().parents[1] / "configs"


def test_projection_keeps_the_deck_inside_the_canvas() -> None:
    scenario = load_scenario_v2(CONFIGS / "deck_v2_15ac.yaml")
    projection = projection_for(scenario, 1200, 600, margin=20)

    xs = [projection.px(x) for x, _ in scenario.deck_polygon]
    ys = [projection.py(y) for _, y in scenario.deck_polygon]

    assert 20.0 <= min(xs) <= max(xs) <= 1180.0
    assert 20.0 <= min(ys) <= max(ys) <= 580.0
    assert projection.scale > 0.0


def test_projection_preserves_world_aspect_ratio() -> None:
    scenario = load_scenario_v2(CONFIGS / "deck_v2_4ac.yaml")
    projection = projection_for(scenario, 1000, 500, margin=10)

    assert projection.px(100.0) - projection.px(0.0) == pytest.approx(
        100.0 * projection.scale
    )
    assert projection.py(0.0) - projection.py(100.0) == pytest.approx(
        100.0 * projection.scale
    )


@pytest.mark.parametrize("algorithm", ("static_deck_v1", "static_deck_rl_v1"))
def test_static_deck_gui_keeps_the_full_declared_slot_catalogue(algorithm: str) -> None:
    """Static scheduling must receive the same untrimmed scene as the CLI."""

    scenario = load_scenario_v2(CONFIGS / "deck_v2_15ac.yaml")
    prepared, projection = prepare_gui_execution_scenario(scenario, algorithm)

    assert prepared is scenario
    assert projection is None


def test_gui_picture_is_clipped_to_the_folded_outline(scenario_4) -> None:
    scale = 8.0
    for type_name, aircraft_type in scenario_4.aircraft_types.items():
        image = render_aircraft_rgba(type_name, 0.0, scale, aircraft_type)
        assert image is not None, type_name
        bbox = image.getchannel("A").getbbox()
        assert bbox is not None, type_name
        width_px = bbox[2] - bbox[0]
        height_px = bbox[3] - bbox[1]
        # At heading 0 the nose points right: the picture's long axis is the
        # folded outline length, its short axis the folded outline width.
        assert width_px == pytest.approx(
            aircraft_type.outline_length_m * scale, rel=0.1
        ), type_name
        assert height_px <= aircraft_type.outline_width_m * scale * 1.12, type_name
        alpha = image.getchannel("A")
        assert alpha.getpixel((image.width // 2, image.height // 2)) > 0


def test_applied_deck_aircraft_appear_on_the_deck_immediately(monkeypatch) -> None:
    """Applying the dialog must redraw the deck, not wait for a solve."""

    tk = pytest.importorskip("tkinter")
    from deck_rl_v2.gui import DeckDemoGUI, HISTORICAL_SCENARIOS, SCENARIOS
    from tkinter import messagebox
    def unexpected_error(title, message, **kwargs):
        pytest.fail(f"unexpected GUI error: {title}: {message}")
    monkeypatch.setattr(messagebox, "showerror", unexpected_error)
    # Directory discovery exposes only that directory's inputs. Register the
    # legacy fixture explicitly so this test exercises the historical dialog.
    legacy_label = "历史 YAML · 4 机（4ac）"

    try:
        root = tk.Tk()
    except tk.TclError:  # pragma: no cover - no display available
        pytest.skip("Tk display unavailable")
    root.withdraw()
    try:
        app = DeckDemoGUI(root)
        monkeypatch.setitem(SCENARIOS, legacy_label, HISTORICAL_SCENARIOS[legacy_label])
        # This regression exercises the historical dialog's R105 slot. New
        # sessions default to the unified 29-slot input instead of this YAML.
        app.scenario_var.set(legacy_label)
        root.update()
        app._preview()
        root.update()
        assert app._static_drawn
        assert app.canvas.find_withtag("occupant") == ()

        app._apply_deck_entries(
            [
                {
                    "id": "D01",
                    "type": "F35C",
                    "slot": "R105",
                    "wings": "folded",
                    "movable": False,
                }
            ]
        )
        root.update()
        # One polygon plus one text label carry the occupant tag.
        assert len(app.canvas.find_withtag("occupant")) == 2
        assert "1" in app.deck_button.cget("text")
    finally:
        root.destroy()
