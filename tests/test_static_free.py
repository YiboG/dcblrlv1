"""Unit tests for the free-point/tractor-body helpers added for 12/13 aircraft."""

from types import SimpleNamespace

from shapely.geometry import Polygon

from deck_rl.domain import Pose
from deck_rl_v2.static_free import (
    TRACTOR_LENGTH_M,
    TRACTOR_WIDTH_M,
    tractor_body_at,
    tractor_body_for_aircraft,
    tractor_clear_of,
)


def test_tractor_body_dimensions_and_centering():
    body = tractor_body_at(Pose(10.0, 20.0, 0.0))
    assert TRACTOR_LENGTH_M == 6.0
    assert TRACTOR_WIDTH_M == 2.5
    assert abs(body.area - 15.0) < 1e-9
    minx, miny, maxx, maxy = body.bounds
    assert abs(minx - 7.0) < 1e-9
    assert abs(maxx - 13.0) < 1e-9
    assert abs(miny - 18.75) < 1e-9
    assert abs(maxy - 21.25) < 1e-9
    assert abs(body.centroid.x - 10.0) < 1e-9
    assert abs(body.centroid.y - 20.0) < 1e-9


def test_attached_tractor_body_is_centered_on_aircraft_nose():
    aircraft_type = SimpleNamespace(outline_length_m=20.0)
    body = tractor_body_for_aircraft(aircraft_type, Pose(0.0, 0.0, 0.0))
    # Aircraft nose is at x=10 for a 20 m aircraft facing +x.
    assert abs(body.centroid.x - 10.0) < 1e-9
    assert abs(body.centroid.y) < 1e-9
    assert abs(body.bounds[0] - 7.0) < 1e-9
    assert abs(body.bounds[2] - 13.0) < 1e-9


def test_tractor_clear_of_accepts_clear_pose_and_rejects_deck_edge():
    deck = Polygon([(0.0, -50.0), (100.0, -50.0), (100.0, 50.0), (0.0, 50.0)])
    island = Polygon([(40.0, -2.0), (45.0, -2.0), (45.0, 2.0), (40.0, 2.0)])
    clear_body = tractor_body_at(Pose(10.0, 0.0, 0.0))
    assert tractor_clear_of(clear_body, deck=deck, island=island,
                            obstacles=(), clearance_m=1.0)
    edge_body = tractor_body_at(Pose(1.0, 0.0, 0.0))
    assert not tractor_clear_of(edge_body, deck=deck, island=island,
                                obstacles=(), clearance_m=1.0)


def test_tractor_clear_of_rejects_obstacle_within_clearance():
    deck = Polygon([(0.0, -50.0), (100.0, -50.0), (100.0, 50.0), (0.0, 50.0)])
    island = Polygon([(40.0, -2.0), (45.0, -2.0), (45.0, 2.0), (40.0, 2.0)])
    body = tractor_body_at(Pose(10.0, 0.0, 0.0))
    touching = Polygon([(13.0, -1.0), (13.1, -1.0), (13.1, 1.0), (13.0, 1.0)])
    assert not tractor_clear_of(body, deck=deck, island=island,
                                obstacles=(touching,), clearance_m=1.0)
    far = Polygon([(30.0, -1.0), (30.1, -1.0), (30.1, 1.0), (30.0, 1.0)])
    assert tractor_clear_of(body, deck=deck, island=island,
                            obstacles=(far,), clearance_m=1.0)
