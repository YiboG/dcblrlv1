"""Recovery-stage parking rules shared by planning and execution checks."""

FIXED_PARKING_LIMIT = 12
FREE_RECOVERY_ROLE = "free_recovery"
FREE_RECOVERY_ROW = "__free_recovery__"


def recovery_boundary_x(scene):
    return next(point.pose.x for point in scene.keypoints if point.id == "recovery_entry")


def right_of_recovery_entry(scene, pose):
    return pose.x > recovery_boundary_x(scene)


def recovery_parking_allowed(scene, pose, *, free=False):
    if not (not free or free_recovery_parking_allowed(scene)):
        return False
    spec = scene.metadata.get("static_schedule_v1")
    if spec is not None:
        if spec.get("recovery_right_of_entry") and not right_of_recovery_entry(scene, pose):
            return False
        from shapely.geometry import Point

        from .static_deck import restricted_region

        region = restricted_region(scene, spec)
        return region is None or not region.contains(Point(pose.x, pose.y))
    return pose.x >= recovery_boundary_x(scene)


def free_recovery_parking_allowed(scene):
    return len(scene.fleet) > FIXED_PARKING_LIMIT


def is_free_recovery_site(slot):
    return FREE_RECOVERY_ROLE in slot.roles


def has_free_recovery_sites(scene):
    return any(is_free_recovery_site(slot) for slot in scene.slots)


def continuous_free_recovery(scene):
    settings = scene.metadata.get('batch', {}).get('free_recovery_parking', {})
    return settings.get('mode') == 'continuous' and free_recovery_parking_allowed(scene)


def uses_support_visits(scene):
    return bool(scene.metadata.get("batch", {}).get("multi_site_support")) or has_free_recovery_sites(scene)


def sample_continuous_free_recovery(scene, rng, *, count=12, guide_poses=()):
    """Materialize bounded, independent pose proposals on the legal half of the deck."""
    from dataclasses import replace
    import math

    from shapely.prepared import prep

    from deck_rl.domain import Pose
    from .geometry import aircraft_polygon, deck_polygon, island_polygon
    from .scenario import SlotRowV2, SlotV2

    if not continuous_free_recovery(scene) or has_free_recovery_sites(scene):
        return scene
    if FREE_RECOVERY_ROW in scene.row_by_id or any(slot.id.startswith(FREE_RECOVERY_ROW + ':') for slot in scene.slots):
        raise ValueError('continuous free recovery identifiers conflict with declared slots or rows')
    fence = recovery_boundary_x(scene)
    deck = deck_polygon(scene)
    _, bottom, right, top = deck.bounds
    if fence >= right:
        return scene
    inset = prep(deck.buffer(-.5 * scene.clearance_m))
    island = prep(island_polygon(scene).buffer(scene.clearance_m + .1))
    fixed = [aircraft_polygon(scene.aircraft_types[a.type_name], scene.slot_by_id[a.slot_id].pose, form=a.wings)
             for a in scene.deck_aircraft]
    kinds = {a.type_name: scene.aircraft_types[a.type_name] for a in scene.fleet}
    length = max(max(a.outline_length_for(form) for form in ('folded', 'unfolded')) for a in kinds.values())
    span = max(max(a.outline_width_for(form) for form in ('folded', 'unfolded')) for a in kinds.values())
    slots = []
    for attempt in range(count * 16):
        if len(slots) >= count:
            break
        if guide_poses and attempt < min(count // 2, 6):
            x, y, heading = guide_poses[attempt % len(guide_poses)]
            spread = .10 * (attempt + 1)
            pose = Pose(x + rng.uniform(-spread, spread), y + rng.uniform(-spread, spread),
                        (heading + rng.uniform(-5*spread, 5*spread)) % 360)
        else:
            pose = Pose(rng.uniform(fence, right), rng.uniform(bottom, top), rng.uniform(0, 360))
        if pose.x < fence or any(math.hypot(slot.pose.x-pose.x, slot.pose.y-pose.y) < 1e-6 for slot in scene.slots):
            continue
        supported = []
        for name, aircraft in kinds.items():
            shape = aircraft_polygon(aircraft, pose, form='transition')
            if (inset.covers(shape) and not island.intersects(shape)
                    and all(shape.distance(parked) >= scene.clearance_m + .1 for parked in fixed)):
                supported.append(name)
        if supported:
            index = len(slots)
            slots.append(SlotV2(f'{FREE_RECOVERY_ROW}:{index+1}', 'bow', FREE_RECOVERY_ROW, index, pose,
                                tuple(supported), (FREE_RECOVERY_ROLE,), length, span))
    if not slots:
        return scene
    entry = next(point.pose for point in scene.keypoints if point.id == 'recovery_entry')
    row = SlotRowV2(FREE_RECOVERY_ROW, 'bow', tuple(slot.id for slot in slots), entry)
    return replace(scene, slots=scene.slots + tuple(slots), rows=scene.rows + (row,))


def append_free_recovery_slots(spec, config, boundary, deck, slots, rows, types):
    from math import floor
    from shapely.geometry import Point, Polygon

    left, bottom, right, top = config["box_m"]
    dx, dy = config["spacing_m"]
    headings = tuple(dict.fromkeys(angle % 360 for angle in config["headings_deg"]))
    if left >= right or bottom >= top or left < boundary[0]:
        raise ValueError("free recovery region must be a nonempty box on or right of recovery_entry")
    physical_deck = Polygon(deck)
    if right > physical_deck.bounds[2]:
        raise ValueError("free recovery region extends beyond the deck's forward bound")
    nx, ny = floor((right-left)/dx)+1, floor((top-bottom)/dy)+1
    if nx * ny * len(headings) > 64:
        raise ValueError("free recovery grid has more than 64 poses; coarsen spacing or headings")
    if FREE_RECOVERY_ROW in {row["id"] for row in rows}:
        raise ValueError("free recovery row conflicts with an existing row")
    existing = {slot["id"] for slot in slots}
    centers = {(slot["pose"][0], slot["pose"][1]) for slot in slots}
    identifiers = []
    for column in range(nx):
        for line in range(ny):
            x, y = left + column * dx, bottom + line * dy
            if not physical_deck.covers(Point(x, y)) or (x, y) in centers:
                continue
            for heading in headings:
                key = f"{FREE_RECOVERY_ROW}:{len(identifiers)+1}"
                if key in existing:
                    raise ValueError("free recovery ID conflicts with a fixed site")
                identifiers.append(key)
                slots.append(dict(id=key, zone="bow", row=FREE_RECOVERY_ROW, index=len(identifiers)-1,
                                  pose=[x, y, heading], supported_types=sorted(types),
                                  roles=[FREE_RECOVERY_ROLE], envelope_length_m=max(item["length_m"] for item in types.values()),
                                  envelope_width_m=max(item.get("unfolded_span_m", item["width_m"]) for item in types.values())))
    if not identifiers:
        raise ValueError(f"{spec}: free recovery grid produced no on-deck positions")
    rows.append(dict(id=FREE_RECOVERY_ROW, zone="bow", slot_ids=identifiers, entrance_pose=boundary))
