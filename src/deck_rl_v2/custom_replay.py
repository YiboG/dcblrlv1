"""Time-indexed document-model replay, preserving both articulated headings."""
from __future__ import annotations

import math
from dataclasses import dataclass

from deck_rl.domain import Pose
from .document_dynamics import DocumentTrace


@dataclass
class DocumentPoseTrack:
    trace: DocumentTrace
    component: str
    body_offset_m: tuple[float, float]

    @classmethod
    def from_packet(cls, packet: dict):
        if not isinstance(packet, dict) or set(packet) != {'trace', 'component', 'body_offset_m'}:
            raise ValueError('自定义轨迹必须包含trace、component和body_offset_m')
        trace = DocumentTrace.from_dict(packet['trace'])
        component = packet['component']
        if component not in {'aircraft', 'tractor'}:
            raise ValueError('Unknown document trace component')
        offset = tuple(packet['body_offset_m'])
        if len(offset) != 2 or not all(isinstance(v, (float, int)) and math.isfinite(v) for v in offset):
            raise ValueError('Invalid body-reference offset')
        return cls(trace, component, offset)

    def pose_at_seconds(self, seconds: float) -> Pose:
        state = self.trace.sample(max(0., min(float(seconds), self.trace.duration_s)))
        start = 3 if len(state) == 6 and self.component == 'aircraft' else 0
        x, y, angle = state[start:start+3]
        dx, dy = self.body_offset_m
        return Pose(x + dx*math.cos(angle)-dy*math.sin(angle),
                    y + dx*math.sin(angle)+dy*math.cos(angle), math.degrees(angle) % 360.)


def is_document_scene(scene) -> bool:
    return scene.metadata.get('motion_backend') == 'document_custom_v1'
