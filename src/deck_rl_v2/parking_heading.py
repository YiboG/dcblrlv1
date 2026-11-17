"""Physical parking headings are separate from site reference orientation."""
import math
from deck_rl.domain import Pose


def policy(scene):
    return scene.metadata.get('layout_input',{}).get('source_payload',{}).get('baseData',{}).get('geometry',{}).get('parking_heading',{})


def candidates(scene,pose):
    cfg=policy(scene)
    if not cfg:return (pose,)
    if cfg.get('mode')!='free':raise ValueError('parking_heading.mode目前仅支持free')
    step=float(cfg.get('candidate_step_deg',30.))
    if not math.isfinite(step) or not 0<step<=180:raise ValueError('停放朝向采样步长必须位于(0,180]')
    values=[pose.heading_deg,(pose.heading_deg+180)%360] if cfg.get('include_nominal_and_reverse',True) else []
    values.extend(i*step for i in range(math.ceil(360/step)))
    return tuple(Pose(pose.x,pose.y,h) for h in dict.fromkeys(round(v%360,9) for v in values))


def allowed(scene,actual,reference):
    if math.hypot(actual.x-reference.x,actual.y-reference.y)>1e-5:return False
    if policy(scene).get('mode')=='free':return math.isfinite(actual.heading_deg)
    return abs((actual.heading_deg-reference.heading_deg+180)%360-180)<1e-5
