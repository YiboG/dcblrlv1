"""Bounded control shooting and Hybrid A* for the document RK4 models.

Only document-model integrated controls are returned. Analytic car curves may
seed the steering/duration optimizer, but their poses and travel times are never
used as the executed trajectory. Failure to integrate, connect or clear the
checker returns None; there is no endpoint snapping or legacy-path fallback.

The point checker is evaluated at integrated samples and partial-step midpoints.
A caller can additionally supply ``interval_checker`` for conservative swept
geometry. Independent continuous collision certification remains the caller's
responsibility when only a point checker is provided.
"""
from __future__ import annotations

from dataclasses import dataclass
import heapq
import math
import time
from typing import Callable, Sequence

import numpy as np

from deck_rl.curves import dubins_path, reeds_shepp_path
from deck_rl.domain import Pose

from .document_dynamics import (
    Control, ControlSegment, DocumentDynamicsError, DocumentDynamicsProfile,
    DocumentTrace, State, _rhs, _state, integrate_controls, validate_control,
)


class _SearchDeadline(Exception):
    pass


def _wrap(angle):
    return math.atan2(math.sin(angle), math.cos(angle))


def _aircraft(state):
    return state[3:6] if len(state) == 6 else state[:3]


def _errors(state, goal, tractor_heading):
    x, y, theta = _aircraft(state)
    result = [x-goal[0], y-goal[1], _wrap(theta-goal[2])]
    if len(state) == 6 and tractor_heading is not None:
        result.append(_wrap(state[2]-tractor_heading))
    return result


def _at_goal(state, goal, tractor_heading, position_tolerance, heading_tolerance):
    error = _errors(state, goal, tractor_heading)
    return math.hypot(*error[:2]) <= position_tolerance and all(abs(x) <= heading_tolerance for x in error[2:])


def _check_deadline(deadline):
    if time.perf_counter() >= deadline:
        raise _SearchDeadline


def _fast_endpoint(initial, controls, profile, step_s, deadline):
    """Same six equations/RK4 as the public integrator, without trace allocation.

    This is an optimizer evaluation only. Every returned path is independently
    rebuilt with integrate_controls and validated using the public model.
    """
    values = tuple(initial)
    count_total = 0
    for segment in controls:
        count = max(1, math.ceil(segment.duration_s/step_s))
        dt = segment.duration_s/count
        u = segment.control
        for _ in range(count):
            count_total += 1
            if count_total % 32 == 0:
                _check_deadline(deadline)
            k1 = _rhs(values,u,profile)
            k2 = _rhs(tuple(a+dt*b*.5 for a,b in zip(values,k1)),u,profile)
            k3 = _rhs(tuple(a+dt*b*.5 for a,b in zip(values,k2)),u,profile)
            k4 = _rhs(tuple(a+dt*b for a,b in zip(values,k3)),u,profile)
            values = tuple(a+dt*(b+2*c+2*d+e)/6 for a,b,c,d,e in zip(values,k1,k2,k3,k4))
    if not all(math.isfinite(v) for v in values):
        raise DocumentDynamicsError('nonfinite document-model shooting evaluation')
    return values


def _segments(variables, signs, profile):
    size = len(signs)
    output = []
    for index, sign in enumerate(signs):
        distance = float(variables[size+index])
        if distance <= 1e-8:
            continue
        speed = profile.max_forward_speed_mps if sign > 0 else profile.max_reverse_speed_mps
        if speed <= 0:
            return None
        output.append(ControlSegment(distance/speed,Control(sign*speed,float(variables[index]))))
    return tuple(output)


def _guide_seeds(start, goal, profile, allow_reverse, tractor_heading):
    point = _aircraft(start)
    distance = math.hypot(goal[0]-point[0],goal[1]-point[1])
    if profile.max_steer_rad <= 0:
        return []
    radius = profile.L1_m/math.tan(profile.max_steer_rad)
    guide_goal = goal
    if len(start) == 6:
        angle = goal[2] if tractor_heading is None else tractor_heading
        guide_goal = (goal[0]+profile.L2_m*math.cos(goal[2]),
                      goal[1]+profile.L2_m*math.sin(goal[2]),angle)
    radii = [radius]
    if len(start) == 6:
        radii = [math.hypot(radius,profile.L2_m),radius]
    seeds = []
    for guide_radius in radii:
        makers = [dubins_path] + ([reeds_shepp_path] if allow_reverse and profile.max_reverse_speed_mps > 0 else [])
        for maker in makers:
            try:
                curve = maker(Pose(start[0],start[1],math.degrees(start[2])),
                              Pose(guide_goal[0],guide_goal[1],math.degrees(guide_goal[2])),
                              guide_radius,step_m=max(1.,distance/20.))
            except ValueError:
                continue
            segments = [segment for segment in curve.segments if abs(segment.length)>1e-8]
            if not segments:
                continue
            signs = tuple(1 if s.length>0 else -1 for s in segments)
            variables = [s.curvature_sign*math.atan(profile.L1_m/guide_radius) for s in segments]
            variables.extend(abs(s.length) for s in segments)
            seeds.append((signs,np.asarray(variables,dtype=float)))
    return seeds


def _shoot(initial, goal, profile, allow_reverse, tractor_heading, deadline,
           position_tolerance, heading_tolerance, max_length, seed_limit=12, iterations=22):
    """Finite-difference damped least-squares shooting, no optional scipy import."""
    start_pose = _aircraft(initial)
    distance = math.hypot(goal[0]-start_pose[0],goal[1]-start_pose[1])
    seeds = _guide_seeds(initial,goal,profile,allow_reverse,tractor_heading)
    if profile.max_forward_speed_mps > 0:
        base = max(distance,profile.L1_m*abs(_wrap(goal[2]-start_pose[2])),.1)
        for steering in ((0.,0.,0.),(.5,0.,-.5),(-.5,0.,.5),(1.,0.,1.),(-1.,0.,-1.)):
            variables = np.asarray([x*profile.max_steer_rad for x in steering]+[base/3]*3,dtype=float)
            seeds.append(((1,1,1),variables))
        if allow_reverse and profile.max_reverse_speed_mps > 0:
            seeds.append(((-1,-1,-1),np.asarray([0.,0.,0.]+[base/3]*3)))
    angle_scale = max(1.,profile.L2_m or profile.L1_m)
    best = []
    for signs,seed in seeds[:seed_limit]:
        _check_deadline(deadline)
        count = len(signs)
        if sum(seed[count:]) > max_length:
            continue
        x = seed.copy()
        lower = np.asarray([-profile.max_steer_rad]*count+[0.]*count)
        upper = np.asarray([profile.max_steer_rad]*count+[max_length]*count)
        x = np.clip(x,lower,upper)
        damping = .05

        def evaluate(values):
            _check_deadline(deadline)
            controls = _segments(values,signs,profile)
            if controls is None:
                return None,None,None
            end = _fast_endpoint(initial,controls,profile,.15,deadline)
            residual = np.asarray(_errors(end,goal,tractor_heading),dtype=float)
            residual[2:] *= angle_scale
            return end,residual,controls

        for _ in range(iterations):
            end,residual,controls = evaluate(x)
            if end is None:
                break
            if _at_goal(end,goal,tractor_heading,position_tolerance*.65,heading_tolerance*.65):
                if sum(x[count:]) <= max_length:
                    best.append((float(sum(x[count:])),controls))
                break
            jacobian = np.zeros((len(residual),len(x)))
            for index in range(len(x)):
                epsilon = 1e-3 if index<count else .025
                forward_room = upper[index]-x[index]
                backward_room = x[index]-lower[index]
                direction = min(epsilon,forward_room) if forward_room>1e-12 else -min(epsilon,backward_room)
                if abs(direction)<=1e-12:
                    continue
                trial = x.copy();trial[index] += direction
                _,other,_ = evaluate(trial)
                jacobian[:,index] = (other-residual)/direction
            try:
                delta = -jacobian.T @ np.linalg.solve(jacobian@jacobian.T+damping*np.eye(len(residual)),residual)
            except np.linalg.LinAlgError:
                break
            delta[:count] = np.clip(delta[:count],-.3,.3)
            delta[count:] = np.clip(delta[count:],-max(1.,distance*.4),max(1.,distance*.4))
            trial = np.clip(x+delta,lower,upper)
            if sum(trial[count:]) > max_length:
                trial[count:] *= max_length/sum(trial[count:])
            _,new_residual,_ = evaluate(trial)
            if float(new_residual@new_residual) < float(residual@residual):
                x = trial;damping=max(1e-6,damping*.35)
            else:
                damping=min(1e6,damping*8)
        if best:
            # Return the feasible control word before another seed consumes its
            # connection budget; collision-aware alternatives use the search.
            break
    return [controls for _,controls in sorted(best,key=lambda item:item[0])]


@dataclass
class _Node:
    state: State
    parent: int | None
    segment: ControlSegment | None
    cost: float
    direction: int


def plan_motion(start_state: Sequence[float], goal_aircraft_pose: Sequence[float],
                profile: DocumentDynamicsProfile, checker: Callable[[State],bool], *,
                allow_reverse: bool = False, time_limit_s: float = 5.,
                actor_profile_id: str | None = None, goal_tractor_heading_rad: float | None = None,
                position_tolerance_m: float = .05, heading_tolerance_rad: float = math.pi/180,
                integration_step_s: float = .05, max_articulation_rad: float | None = None,
                max_path_length_m: float | None = None, max_expansions: int = 1500,
                primitive_length_m: float = 1.5,
                interval_checker: Callable[[State,State,float],bool] | None = None) -> DocumentTrace | None:
    """Return a checked actual document-model trace, or None within search limits.

    Coordinates and headings refer to the document model reference points. For
    coupled states the goal belongs to x2/y2/theta2; theta1 can be constrained by
    goal_tractor_heading_rad. Neither the goal nor terminal state is snapped.
    An impossible/budget-limited bounded search is not a proof of global physical
    infeasibility. Input errors and checker errors are propagated to the caller.
    """
    start = _state(start_state)
    goal = _state(goal_aircraft_pose,3)
    if not isinstance(profile,DocumentDynamicsProfile) or not callable(checker):
        raise DocumentDynamicsError('plan_motion needs a document profile and a state checker')
    if not isinstance(allow_reverse,bool):
        raise DocumentDynamicsError('allow_reverse must be explicit boolean')
    for value,name in ((time_limit_s,'time_limit_s'),(position_tolerance_m,'position_tolerance_m'),
                       (heading_tolerance_rad,'heading_tolerance_rad'),(integration_step_s,'integration_step_s'),
                       (primitive_length_m,'primitive_length_m')):
        if isinstance(value,bool) or not isinstance(value,(int,float)) or not math.isfinite(value) or value<=0:
            raise DocumentDynamicsError(f'{name} must be positive and finite')
    if isinstance(max_expansions,bool) or not isinstance(max_expansions,int) or max_expansions<=0:
        raise DocumentDynamicsError('max_expansions must be a positive integer')
    if goal_tractor_heading_rad is not None and (len(start)!=6 or not math.isfinite(goal_tractor_heading_rad)):
        raise DocumentDynamicsError('tractor terminal heading requires a finite coupled-state angle')
    if max_articulation_rad is not None and (not math.isfinite(max_articulation_rad) or not 0<max_articulation_rad<math.pi):
        raise DocumentDynamicsError('max_articulation_rad must be in (0,pi)')
    actor_id = actor_profile_id or profile.profile_id
    # This validates initial geometry even when no movement is needed.
    initial_trace = integrate_controls(start,(),profile,actor_profile_id=actor_id,
                                       step_s=integration_step_s,allow_reverse=allow_reverse)
    deadline = time.perf_counter()+time_limit_s
    distance = math.hypot(goal[0]-_aircraft(start)[0],goal[1]-_aircraft(start)[1])
    radius = profile.L1_m/max(math.tan(profile.max_steer_rad),1e-9)
    if len(start)==6:
        radius = math.hypot(radius,profile.L2_m)
    max_length = max_path_length_m if max_path_length_m is not None else max(50.,4*distance+2*math.pi*min(radius,100.))
    if not math.isfinite(max_length) or max_length<=0:
        raise DocumentDynamicsError('max_path_length_m must be positive and finite')

    def point_clear(state):
        _check_deadline(deadline)
        if len(state)==6 and max_articulation_rad is not None and abs(_wrap(state[2]-state[5]))>max_articulation_rad+1e-10:
            return False
        return bool(checker(state))

    def checked(segments):
        _check_deadline(deadline)
        try:
            trace = integrate_controls(start,segments,profile,actor_profile_id=actor_id,
                                       step_s=integration_step_s,allow_reverse=allow_reverse,
                                       stop_check=lambda:_check_deadline(deadline))
        except DocumentDynamicsError as exc:
            if 'RK4 hitch residual' in str(exc):
                return None
            raise
        if not _at_goal(trace.states[-1],goal,goal_tractor_heading_rad,position_tolerance_m,heading_tolerance_rad):
            return None
        if sum(abs(s.control.v)*s.duration_s for s in segments)>max_length+1e-8:
            return None
        for index,state in enumerate(trace.states):
            if not point_clear(state):
                return None
            if index:
                dt = trace.times_s[index]-trace.times_s[index-1]
                if not point_clear(trace.sample((trace.times_s[index]+trace.times_s[index-1])*.5)):
                    return None
                if interval_checker is not None and not interval_checker(trace.states[index-1],state,dt):
                    return None
        return trace

    def prefix(nodes,index):
        result=[]
        while index is not None:
            node=nodes[index]
            if node.segment is not None:result.append(node.segment)
            index=node.parent
        return tuple(reversed(result))

    try:
        if not point_clear(start):
            return None
        if _at_goal(start,goal,goal_tractor_heading_rad,position_tolerance_m,heading_tolerance_rad):
            return initial_trace
        # Exact straight forward/backward control is cheap and covers common
        # movements without invoking any geometric car-curve construction.
        plane = _aircraft(start)
        projection = (goal[0]-plane[0])*math.cos(plane[2])+(goal[1]-plane[1])*math.sin(plane[2])
        directions = [1] + ([-1] if allow_reverse else [])
        for sign in directions:
            speed = profile.max_forward_speed_mps if sign>0 else profile.max_reverse_speed_mps
            aligned = len(start)==3 or abs(_wrap(start[2]-start[5]))<1e-12
            sideways = abs(-(goal[0]-plane[0])*math.sin(plane[2])+(goal[1]-plane[1])*math.cos(plane[2]))
            straight_possible = not aligned or (sideways<=position_tolerance_m
                and abs(_wrap(goal[2]-plane[2]))<=heading_tolerance_rad
                and (goal_tractor_heading_rad is None or abs(_wrap(goal_tractor_heading_rad-start[2]))<=heading_tolerance_rad))
            if speed>0 and sign*projection>0 and straight_possible:
                answer = checked((ControlSegment(abs(projection)/speed,Control(sign*speed,0.)),))
                if answer is not None:return answer
        shooting_deadline = min(deadline,time.perf_counter()+time_limit_s*.45)
        try:
            for segments in _shoot(start,goal,profile,allow_reverse,goal_tractor_heading_rad,shooting_deadline,
                    position_tolerance_m,heading_tolerance_rad,max_length):
                answer=checked(segments)
                if answer is not None:return answer
        except _SearchDeadline:
            pass

        def state_key(state,direction):
            x,y,theta=_aircraft(state);bin_angle=math.pi/12
            key=(round(x/(primitive_length_m*.7)),round(y/(primitive_length_m*.7)),round(_wrap(theta)/bin_angle),direction)
            return key+(round(_wrap(state[2]-state[5])/bin_angle),) if len(state)==6 else key

        def heuristic(state):
            error=_errors(state,goal,goal_tractor_heading_rad)
            return math.hypot(*error[:2])+min(radius,20.)*.5*sum(abs(v) for v in error[2:])

        nodes=[_Node(start,None,None,0.,0)]
        queue=[(heuristic(start),0)]
        costs={state_key(start,0):0.}
        steering=(-profile.max_steer_rad,-profile.max_steer_rad*.5,0.,profile.max_steer_rad*.5,profile.max_steer_rad)
        expansions=0
        while queue and expansions<max_expansions:
            _check_deadline(deadline)
            _,index=heapq.heappop(queue);node=nodes[index]
            if node.cost>costs.get(state_key(node.state,node.direction),math.inf)+1e-8:continue
            expansions+=1
            if _at_goal(node.state,goal,goal_tractor_heading_rad,position_tolerance_m,heading_tolerance_rad):
                answer=checked(prefix(nodes,index))
                if answer is not None:return answer
            if expansions%8==0 and heuristic(node.state)<max(15.,radius*1.5):
                local_deadline=min(deadline,time.perf_counter()+min(.35,time_limit_s*.12))
                try:
                    connections=_shoot(node.state,goal,profile,allow_reverse,goal_tractor_heading_rad,local_deadline,
                        position_tolerance_m,heading_tolerance_rad,max_length-node.cost,seed_limit=2,iterations=12)
                    for connection in connections:
                        answer=checked(prefix(nodes,index)+connection)
                        if answer is not None:return answer
                except _SearchDeadline:
                    pass
            for direction in directions:
                speed=profile.max_forward_speed_mps if direction>0 else profile.max_reverse_speed_mps
                if speed<=0:continue
                for delta in steering:
                    _check_deadline(deadline)
                    segment=ControlSegment(primitive_length_m/speed,Control(direction*speed,delta))
                    try:
                        edge=integrate_controls(node.state,(segment,),profile,actor_profile_id=actor_id,
                            step_s=min(.15,integration_step_s*2),allow_reverse=allow_reverse,
                            stop_check=lambda:_check_deadline(deadline))
                    except DocumentDynamicsError as exc:
                        if 'RK4 hitch residual' in str(exc):continue
                        raise
                    if not all(point_clear(s) for s in edge.states):continue
                    end=edge.states[-1]
                    cost=node.cost+primitive_length_m*(1 if direction>0 else 1.25)
                    if node.direction and direction!=node.direction:cost+=primitive_length_m*.25
                    if cost>max_length:continue
                    key=state_key(end,direction)
                    if cost>=costs.get(key,math.inf)-1e-8:continue
                    costs[key]=cost;nodes.append(_Node(end,index,segment,cost,direction))
                    heapq.heappush(queue,(cost+heuristic(end)*1.4,len(nodes)-1))
    except _SearchDeadline:
        return None
    return None
