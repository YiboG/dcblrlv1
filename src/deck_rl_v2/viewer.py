"""Self-contained HTML playback for one V2 mission plan.

The page embeds the final layout SVG and a fixed-step frame table.  It needs
no server or CDN.  The background SVG carries the deck, slots and paths; a
dynamic layer inside the same SVG draws every aircraft at its replayed pose,
so pictures, folded silhouettes and the tractor all move together with the
time slider.  Static final-slot pictures painted by the layout figure are
hidden in the playback page to avoid a second, stuck copy.
"""

from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Any


from .figure import aircraft_image_box, aircraft_image_manifest, write_layout_svg
from .labels import STATE_LABELS, TASK_LABELS
from .pipeline import ScenarioReport, _record_work
from .simulator import DeckSimulatorV2
from .geometry import display_form_for_state

_AIRCRAFT_COLORS = [
    "#dc2626", "#2563eb", "#16a34a", "#ea580c", "#7c3aed",
    "#9333ea", "#0e7490", "#b45309", "#be123c", "#1d4ed8",
    "#15803d", "#c2410c", "#6d28d9", "#a21caf", "#0f766e",
]

_MOVING_STATES = {
    "recovering",
    "landing_approach",
    "landing_roll",
    "relocating",
    "launch_taxi",
    "takeoff_roll",
    "climb_out",
}


def _has_mobile_display(plan):
    if plan is None:
        return False
    mode = plan.scenario.metadata.get('layout_input', {}).get('source_payload', {}).get('baseData', {}).get('geometry', {}).get('simulation', {}).get('scheduling_mode')
    return bool(plan.mobile_tracks or mode == 'rolling_serial')


def _frame_times(report: ScenarioReport, dt_min: float | None):
    plan = report.plan
    if plan is None:
        return []
    step = report.scenario.dt_min if dt_min is None else dt_min
    if dt_min is None and _has_mobile_display(plan) and not plan.mobile_tracks:
        step = max(step, .25)
    times = []
    time_min = 0.
    while time_min <= plan.makespan_min + 1e-9:
        times.append(time_min)
        time_min += step
    # Preserve the display's rounded comparison, including a duplicate final time.
    if not times or round(times[-1], 4) < plan.makespan_min - 1e-6:
        times.append(plan.makespan_min)
    return times


def _shared_display_frames(report, *, csv_dt_min=None, dt_min=None):
    from .pipeline import _frame_times as csv_times
    if report.plan is not None and csv_times(report, csv_dt_min) == _frame_times(report, dt_min):
        return []
    return None


def _display_frame(report, time_min, frame, simulator):
    scenario, plan = report.scenario, report.plan
    mobile = {}
    if _has_mobile_display(plan):
        from .mobile_dispatch import mobile_resource_states, mobile_resource_footprint
        for rid,state in mobile_resource_states(plan,time_min,simulator=simulator,frame=frame).items():
            pose=state['pose']
            mobile[rid]={'x':pose.x,'y':pose.y,'h':pose.heading_deg,
                'kind':state['kind'],'aircraftID':state['aircraftID'],
                'outline':[[round(x,5),round(y,5)] for x,y in mobile_resource_footprint(scenario,pose).exterior.coords[:-1]]}
    return (
        {
            "t": round(time_min, 4),
            "mobile": mobile,
            "aircraft": {
                aircraft_id: {
                    "state": item.state,
                    "x": None if item.x is None else round(item.x, 3),
                    "y": None if item.y is None else round(item.y, 3),
                    "h": None if item.heading_deg is None else round(item.heading_deg, 3),
                    "slot": item.slot_id,
                    "runway": item.runway_id,
                    "task": item.task,
                    "wings": item.wings,
                    "display_wings": display_form_for_state(item.state, scenario.collision_wings, wings=item.wings)
                    if scenario.collision_wings == "stateful" and item.x is not None else None,
                    "wing_progress": getattr(item, 'wing_progress', None),
                }
                for aircraft_id, item in frame.aircraft.items()
            },
        }
    )


def _frames(report: ScenarioReport, dt_min: float | None, *, _components=None) -> tuple[list[dict], float]:
    if report.plan is None:
        return [], 0.
    simulator = DeckSimulatorV2(report.plan)
    frames = []
    for time_min in _frame_times(report, dt_min):
        started = time.perf_counter() if _components is not None else 0.
        frame = simulator.frame_at(time_min, include_min_separation=False)
        _record_work(_components, 'html_frame_generation', started)
        started = time.perf_counter() if _components is not None else 0.
        frames.append(_display_frame(report, time_min, frame, simulator))
        _record_work(_components, 'html_display_projection', started)
    return frames, report.plan.makespan_min


def _outline_for(aircraft_type, form: str):
    outline = list(aircraft_type.outline_points(form))
    if outline:
        return outline
    half_l = 0.5 * aircraft_type.length_m
    half_w = 0.5 * (
        aircraft_type.unfolded_span_m
        if form == "unfolded" and aircraft_type.unfolded_span_m
        else aircraft_type.width_m
    )
    return [(half_l, half_w), (half_l, -half_w), (-half_l, -half_w), (-half_l, half_w)]


def _type_assets(report: ScenarioReport) -> dict[str, dict[str, Any]]:
    """Picture data and folded/unfolded silhouettes for each type."""

    images = aircraft_image_manifest()
    assets: dict[str, dict[str, Any]] = {}
    for type_name, aircraft_type in report.scenario.aircraft_types.items():
        image = images.get(type_name) or {
            'href': '', 'aspect_width_over_height': aircraft_type.width_m / aircraft_type.length_m,
        }
        height_m, width_m = aircraft_image_box(
            aircraft_type, image, form="folded"
        )
        _, unfolded_width_m = aircraft_image_box(
            aircraft_type, image, form="unfolded"
        )
        folded = _outline_for(aircraft_type, "folded")
        unfolded = _outline_for(aircraft_type, "unfolded")
        assets[type_name] = {
            "href": image["href"],
            "href_folded": image["href"],
            "href_unfolded": image.get("href_unfolded", image["href"]),
            "aspect": float(image["aspect_width_over_height"]),
            "length_m": height_m,
            "width_m": width_m,
            "width_unfolded_m": unfolded_width_m,
            "nose_offset_m": 0.5 * height_m,
            "outline": [
                [round(float(x), 5), round(float(y), 5)] for x, y in folded
            ],
            "outline_folded": [
                [round(float(x), 5), round(float(y), 5)] for x, y in folded
            ],
            "outline_unfolded": [
                [round(float(x), 5), round(float(y), 5)] for x, y in unfolded
            ],
            # Folded outline expressed in the picture's own bounding box.
            "clip": [
                [
                    round(min(1.0, max(0.0, 0.5 - float(by) / width_m)), 5),
                    round(min(1.0, max(0.0, 0.5 - float(bx) / height_m)), 5),
                ]
                for bx, by in folded
            ],
        }
    return assets


def _insert_dynamic_layer(svg_text: str) -> str:
    head, separator, tail = svg_text.rpartition("</svg>")
    if not separator:
        return svg_text
    return (
        head
        + '<g id="dynamic-layer" pointer-events="none"></g>\n'
        + separator
        + tail
    )


def write_viewer(
    report: ScenarioReport,
    path: str | Path,
    *,
    svg_path: str | Path | None = None,
    dt_min: float | None = None,
    _display_frames=None,
    _components=None,
) -> Path:
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    if svg_path is None:
        svg_path = target.with_suffix(".svg")
        write_layout_svg(report, svg_path)
    svg_text = Path(svg_path).read_text(encoding="utf-8")
    if _display_frames is not None:
        frames, makespan = _display_frames, report.plan.makespan_min
    elif _components is not None:
        frames, makespan = _frames(report, dt_min, _components=_components)
    else:
        frames, makespan = _frames(report, dt_min)
    format_started = time.perf_counter() if _components is not None else 0.

    scenario = report.scenario
    deck = scenario.deck_polygon
    minx = min(x for x, _ in deck)
    maxx = max(x for x, _ in deck)
    maxy = max(y for _, y in deck)
    scale = (1320.0 - 2 * 24.0) / (maxx - minx)
    aircraft_ids = [aircraft.id for aircraft in scenario.fleet] + [
        occupant.id for occupant in scenario.deck_aircraft
    ]
    colors = {
        aircraft_id: _AIRCRAFT_COLORS[index % len(_AIRCRAFT_COLORS)]
        for index, aircraft_id in enumerate(aircraft_ids)
    }
    from .algorithms import execution_record, execution_label
    payload = {
        "execution": execution_record(report),
        "execution_label": execution_label(report),
        "stateful_wings": scenario.collision_wings == 'stateful',
        "batch_context": report.plan.batch_context if report.plan else {},
        "scenario": scenario.name,
        "makespan_min": makespan,
        "minx": minx,
        "maxy": maxy,
        "scale": scale,
        "margin": 24.0,
        "colors": colors,
        "aircraft": aircraft_ids,
        "fleet": [aircraft.id for aircraft in scenario.fleet],
        "launch_required": [
            aircraft.id for aircraft in scenario.fleet if aircraft.launch_required
        ],
        "aircraft_types": {
            **{
                aircraft.id: aircraft.type_name
                for aircraft in scenario.fleet
            },
            **{
                occupant.id: occupant.type_name
                for occupant in scenario.deck_aircraft
            },
        },
        "static_forms": {
            occupant.id: occupant.wings
            for occupant in scenario.deck_aircraft
        },
        "types": _type_assets(report),
        "tow_radius_m": scenario.tow_collision_radius_m,
        "tow_shape": scenario.tow_collision_shape,
        "mobile_dispatch": _has_mobile_display(report.plan),
        "mobile_resources": [str(r['id']) for r in scenario.metadata.get('basedata',{}).get('moveres',[])
                             if r['type']=='R015'] if _has_mobile_display(report.plan) else [],
        "moving_states": sorted(_MOVING_STATES),
        "unfolded_states": [
            "recovering",
            "landing_approach",
            "landing_roll",
            "launch_taxi",
            "runway",
            "takeoff_roll",
            "climb_out",
            "launching",
        ] if scenario.collision_wings == 'unfolded' else [],
        "state_labels": STATE_LABELS,
        "task_labels": {**TASK_LABELS, **scenario.task_rules.names},
        "frames": frames,
    }
    data = json.dumps(payload, ensure_ascii=False, separators=(",", ":"))
    svg_text = _insert_dynamic_layer(svg_text)
    template = _TEMPLATE
    html = (
        template.replace("__TITLE__", f"{scenario.name} 回放")
        .replace("__NAME__", ('【失败诊断：未通过认证】' if not report.feasible else '') + scenario.name
                 + (' — ' + '；'.join(report.plan.issues) if report.plan and report.plan.diagnostic_only else ''))
        .replace("__SLIDER_MAX__", str(max(0, len(frames) - 1)))
        .replace("__SVG__", svg_text)
        .replace("__DATA__", data)
    )
    target.write_text(html, encoding="utf-8")
    _record_work(_components, 'html_format_write', format_started)
    return target


_TEMPLATE = """<!doctype html>
<html lang="zh-CN">
<head>
<meta charset="utf-8">
<title>__TITLE__</title>
<style>
  body { margin: 0; background: #f4f6f8; font-family: "Segoe UI", Arial, sans-serif; color: #111827; }
  header { padding: 10px 16px 4px; }
  h1 { font-size: 16px; margin: 0 0 4px; }
  .hint { font-size: 12px; color: #64748b; }
  .stage { position: relative; width: 1320px; margin: 8px 0 0 8px; }
  .stage svg { display: block; width: 1320px; height: auto; }
  /* The layout figure paints final-slot pictures and footprints; playback
     draws the current pose in the dynamic layer instead. */
  .stage svg [data-aircraft-image] { display: none; }
  .stage svg [data-final-footprint] { display: none; }
  .controls { position: sticky; top: 0; z-index: 5; background: rgba(244,246,248,.96);
               padding: 8px 16px; border-bottom: 1px solid #cbd5e1; display: flex;
               gap: 10px; align-items: center; flex-wrap: wrap; }
  button { padding: 4px 10px; border: 1px solid #94a3b8; background: #fff;
            border-radius: 4px; cursor: pointer; }
  input[type=range] { width: 420px; }
  #time { font-variant-numeric: tabular-nums; font-size: 12px; }
  #state { font-size: 12px; color: #334155; }
</style>
</head>
<body>
<header>
  <h1>__NAME__：最终布局与固定步长回放</h1>
  <div class="hint">背景是最终计划（阵位、轨迹、甘特图）。飞机按碰撞使用的折叠/展开轮廓绘制。
  有独立车辆调度时，所有牵引车（含空闲车辆）按真实位置、占用轮廓和空驶/接驳/牵引/脱离状态回放；
  历史结果无车辆轨迹时仅保留机鼻牵引占用示意。已放飞飞机不显示。</div>
</header>
<div class="hint" id="algorithmExecution"></div>
<div class="controls">
  <button id="play">播放</button>
  <button id="first">初始</button>
  <button id="last">最终</button>
  <input id="slider" type="range" min="0" max="__SLIDER_MAX__" value="0" step="1">
  <span id="time"></span>
  <span id="state"></span>
  <span id="summary"></span>
</div>
<div class="hint" id="landingStatus"></div>
<div class="stage">
__SVG__
</div>
<script>
const DATA = __DATA__;
const SVGNS = 'http://www.w3.org/2000/svg';
const slider = document.getElementById('slider');
const timeLabel = document.getElementById('time');
const stateLabel = document.getElementById('state');
const summaryLabel = document.getElementById('summary');
document.getElementById('algorithmExecution').textContent=DATA.execution_label;
const playButton = document.getElementById('play');
const dynamicLayer = document.getElementById('dynamic-layer');
const actors = {};
const mobileActors = {};

function node(name, attrs) {
  const element = document.createElementNS(SVGNS, name);
  if (attrs) {
    for (const key in attrs) element.setAttribute(key, attrs[key]);
  }
  return element;
}

const landingReservation=DATA.batch_context.landing_route;
const landingLayer=node('g',{'data-landing-reservation':'true'});
if (landingReservation) {
  for (const polygon of landingReservation.polygons) {
    landingLayer.appendChild(node('polygon', {
      points:polygon.map(([x,y])=>`${projectX(x)},${projectY(y)}`).join(' '),
      fill:'#fbbf24','fill-opacity':'0.22',stroke:'#d97706','stroke-dasharray':'4 2'
    }));
  }
}
dynamicLayer.appendChild(landingLayer);

for (const id of DATA.aircraft) {
  const typeName = DATA.aircraft_types[id] || '';
  const info = DATA.types[typeName];
  const group = node('g', {'data-dynamic-aircraft': id});
  const image = node('image', {'preserveAspectRatio': 'none'});
  if (info) image.setAttribute('href', info.href);
  const silhouette = node('polygon', {
    'fill': 'none', 'stroke-width': '1.3', 'stroke-linejoin': 'round'
  });
  const tractor = node('path', {
    'fill': '#f59e0b', 'fill-opacity': '0.9',
    'stroke': '#111827', 'stroke-width': '0.9'
  });
  const dot = node('circle', {'r': '2.2', 'stroke': '#ffffff', 'stroke-width': '0.8'});
  const label = node('text', {
    'font-size': '7', 'font-weight': '700', 'text-anchor': 'start',
    'stroke': '#fbfbfd', 'stroke-width': '2.4', 'paint-order': 'stroke'
  });
  const title = node('title');
  group.appendChild(tractor);
  group.appendChild(silhouette);
  group.appendChild(dot);
  group.appendChild(label);
  group.appendChild(title);
  dynamicLayer.appendChild(group);
  actors[id] = {group, image, silhouette, tractor, dot, label, title, info};
}

if (DATA.mobile_dispatch) {
  document.querySelectorAll('[data-resource-initial], [data-mobile-initial], [data-mobile-resource-initial]')
    .forEach(element => { element.style.display = 'none'; });
  for (const rid of DATA.mobile_resources) {
    const group = node('g', {'data-dynamic-mobile-resource': rid});
    const body = node('polygon', {'fill': '#f59e0b', 'fill-opacity': '0.9',
      'stroke': '#92400e', 'stroke-width': '1'});
    const label = node('text', {'font-size': '6', 'fill': '#92400e',
      'stroke': '#fff', 'stroke-width': '1.5', 'paint-order': 'stroke'});
    const title = node('title');
    group.appendChild(body); group.appendChild(label); group.appendChild(title);
    dynamicLayer.appendChild(group);
    mobileActors[rid] = {group, body, label, title};
  }
}

function projectX(x) { return DATA.margin + (x - DATA.minx) * DATA.scale; }
function projectY(y) { return DATA.margin + (DATA.maxy - y) * DATA.scale; }

function outlinePoints(outline, x, y, heading) {
  const theta = heading * Math.PI / 180.0;
  const cosT = Math.cos(theta), sinT = Math.sin(theta);
  const px = projectX(x), py = projectY(y);
  return outline.map(([bx, by]) => {
    const wx = bx * cosT - by * sinT;
    const wy = bx * sinT + by * cosT;
    return `${(px + wx * DATA.scale).toFixed(2)},${(py - wy * DATA.scale).toFixed(2)}`;
  }).join(' ');
}

function tractorShape(info, x, y, heading) {
  const theta = heading * Math.PI / 180.0;
  const px = projectX(x) + info.nose_offset_m * Math.cos(theta) * DATA.scale;
  const py = projectY(y) - info.nose_offset_m * Math.sin(theta) * DATA.scale;
  const r = Math.max(2.0, DATA.tow_radius_m * DATA.scale);
  if (DATA.tow_shape === 'square') {
    const points = [];
    for (const [lx, ly] of [[r, r], [r, -r], [-r, -r], [-r, r]]) {
      const wx = lx * Math.cos(theta) - ly * Math.sin(theta);
      const wy = lx * Math.sin(theta) + ly * Math.cos(theta);
      points.push([px + wx, py - wy]);
    }
    return 'M ' + points.map(([sx, sy]) => `${sx.toFixed(2)} ${sy.toFixed(2)}`).join(' L ') + ' Z';
  }
  const steps = 24;
  const points = [];
  for (let i = 0; i < steps; i += 1) {
    const angle = 2.0 * Math.PI * i / steps;
    points.push([px + r * Math.cos(angle), py + r * Math.sin(angle)]);
  }
  return 'M ' + points.map(([sx, sy]) => `${sx.toFixed(2)} ${sy.toFixed(2)}`).join(' L ') + ' Z';
}

function render(index) {
  const frame = DATA.frames[index];
  if (!frame) return;
  if (landingReservation) {
    const until=landingReservation.protected_until_min;
    const active=until===null || frame.t<until;
    landingLayer.style.display=active?'':'none';
    document.getElementById('landingStatus').textContent=(active?'着舰通道保留：禁止停放/保障及无关转场':'全批已着舰：通道已释放')+(until===null?'':`（释放时刻 ${until.toFixed(2)} 分钟）`);
  }

  timeLabel.textContent = `仿真时间 ${frame.t.toFixed(2)} / ${DATA.makespan_min.toFixed(2)} 分钟`;
  slider.value = String(index);
  stateLabel.textContent = '';
  let launched = 0;
  let onDeck = 0;
  for (const id of DATA.fleet) {
    const item = frame.aircraft[id];
    if (!item) continue;
    if (item.state === 'launched') launched += 1;
    else if (item.state !== 'off_deck') onDeck += 1;
  }
  summaryLabel.textContent = `已放飞 ${launched}/${DATA.launch_required.length}；在甲板 ${onDeck}`;
  for (const id of DATA.aircraft) {
    const actor = actors[id];
    const item = frame.aircraft[id];
    if (!item || item.x === null || item.y === null) {
      actor.group.style.display = 'none';
      continue;
    }
    actor.group.style.display = '';
    const color = DATA.colors[id] || '#334155';
    const heading = item.h || 0.0;
    const moving = DATA.moving_states.indexOf(item.state) >= 0;
    const staticForm = DATA.static_forms[id];
    const unfolded = DATA.stateful_wings ? item.display_wings === 'unfolded' : staticForm
      ? staticForm === 'unfolded'
      : DATA.unfolded_states.indexOf(item.state) >= 0;
    const px = projectX(item.x), py = projectY(item.y);
    if (actor.info) {
      const height = actor.info.length_m * DATA.scale;
      const width = (
        unfolded ? actor.info.width_unfolded_m : actor.info.width_m
      ) * DATA.scale;
      const outline = unfolded ? actor.info.outline_unfolded : actor.info.outline_folded;
      actor.image.setAttribute(
        'href', unfolded ? actor.info.href_unfolded : actor.info.href_folded
      );
      actor.image.setAttribute('x', (-0.5 * width).toFixed(2));
      actor.image.setAttribute('y', (-0.5 * height).toFixed(2));
      actor.image.setAttribute('width', width.toFixed(2));
      actor.image.setAttribute('height', height.toFixed(2));
      actor.image.setAttribute('transform',
        `translate(${px.toFixed(2)},${py.toFixed(2)}) rotate(${(90.0 - heading).toFixed(2)})`);
      actor.image.setAttribute('opacity', moving ? '0.80' : '0.95');
      actor.silhouette.setAttribute('points', outlinePoints(outline, item.x, item.y, heading));
      actor.silhouette.setAttribute('stroke', color);
      actor.silhouette.setAttribute('fill', color);
      actor.silhouette.setAttribute('fill-opacity', '0.8');
      actor.silhouette.setAttribute('stroke-width', moving ? '1.7' : '1.2');
      if (item.state === 'relocating' && !DATA.mobile_dispatch) {
        actor.tractor.setAttribute('d', tractorShape(actor.info, item.x, item.y, heading));
        actor.tractor.style.display = '';
      } else {
        actor.tractor.style.display = 'none';
      }
    }
    actor.dot.setAttribute('cx', px.toFixed(2));
    actor.dot.setAttribute('cy', py.toFixed(2));
    actor.dot.setAttribute('fill', color);
    actor.label.setAttribute('x', (px + 6).toFixed(2));
    actor.label.setAttribute('y', (py - 6).toFixed(2));
    actor.label.setAttribute('fill', color);
    actor.label.textContent = id;
    const task = DATA.task_labels[item.task] || item.task || '';
    const stateText = DATA.state_labels[item.state] || item.state;
    actor.title.textContent = `${id} ${stateText}${task ? ' ' + task : ''} ${item.slot || ''}`;
    if (moving) stateLabel.textContent = `${id} ${stateText}${task ? ' ' + task : ''}`;
  }
  const operationLabels = {idle: '空闲', empty: '空驶', couple: '接驳', tow: '牵引', uncouple: '脱离'};
  for (const rid of DATA.mobile_resources) {
    const actor = mobileActors[rid];
    const item = (frame.mobile || {})[rid];
    if (!item) { actor.group.style.display = 'none'; continue; }
    actor.group.style.display = '';
    actor.body.setAttribute('points', item.outline.map(([x,y]) =>
      `${projectX(x).toFixed(2)},${projectY(y).toFixed(2)}`).join(' '));
    actor.label.setAttribute('x', (projectX(item.x) + 5).toFixed(2));
    actor.label.setAttribute('y', (projectY(item.y) + 8).toFixed(2));
    const operation = operationLabels[item.kind] || item.kind;
    actor.label.textContent = `${rid} ${operation}`;
    actor.title.textContent = `牵引车 ${rid} ${operation}${item.aircraftID ? ' ' + item.aircraftID : ''}`;
    if (item.kind !== 'idle') stateLabel.textContent += `；${rid} ${operation}`;
  }
}

let timer = null;
function stop() {
  if (timer) { clearInterval(timer); timer = null; playButton.textContent = '播放'; }
}
playButton.addEventListener('click', () => {
  if (timer) { stop(); return; }
  playButton.textContent = '暂停';
  timer = setInterval(() => {
    let next = Number(slider.value) + 1;
    if (next >= DATA.frames.length) { stop(); return; }
    render(next);
  }, 80);
});
slider.addEventListener('input', () => { stop(); render(Number(slider.value)); });
document.getElementById('first').addEventListener('click', () => { stop(); render(0); });
document.getElementById('last').addEventListener('click', () => {
  stop(); render(Math.max(0, DATA.frames.length - 1));
});

function initialIndex() {
  const params = new URLSearchParams(window.location.search);
  if (params.get('t') === 'last') return Math.max(0, DATA.frames.length - 1);
  if (params.has('frame')) {
    const index = Number(params.get('frame'));
    if (Number.isFinite(index)) {
      return Math.max(0, Math.min(DATA.frames.length - 1, Math.round(index)));
    }
  }
  if (params.has('t')) {
    const target = Number(params.get('t'));
    if (Number.isFinite(target)) {
      let best = 0;
      for (let i = 0; i < DATA.frames.length; i += 1) {
        if (Math.abs(DATA.frames[i].t - target) < Math.abs(DATA.frames[best].t - target)) {
          best = i;
        }
      }
      return best;
    }
  }
  return 0;
}
render(initialIndex());
</script>
</body>
</html>
"""
