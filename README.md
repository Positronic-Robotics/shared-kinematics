# shared-kinematics

Arm models (kinematics and collision shapes), the box and self-collision checks, a joint rate limiter, a press
cap, the closest-reachable-joints IK, and a tracker that joins them, which the Positronic arm drivers share.

The core is a header-only C++17 library on Eigen (`include/shared_kinematics`). A pybind11 module,
`shared_kinematics`, gives the same core to Python drivers. The core does not link a vendor library.

## What it does

A driver holds one `Guard` per arm. The guard knows the arm model, the box of the rig, and its limits.

- `clip(q_from, q_to, others, opening)` runs once per new target, at policy rate, after the driver's IK. It first keeps each
  joint of `q_to` `joint_limit_margin` (default 0) inside its joint limits, and names each joint that it moves in
  `joint_limit`. When a joint of `q_from` is already past that point, its target goes no further out than `q_from`:
  the joint can move back in, and cannot move further out. Then clip walks the straight
  joint move from `q_from` to that target and stops it at the first point where a part of the arm meets its floor: a
  side of the box, the self-collision clearance, or the clearance to another body. When a side or another body stops
  the move, one slide removes from the rest of the move its part along the binding checks, and walks again. The
  slid target keeps the same joint range. The result is the committed target.
- `speed_scale(q, dq_step, dt, others, opening)` runs once per tick of the fast loop. It gives one factor in [0, 1] on the
  whole joint step, so the step keeps its direction and stays on the straight joint line that clip checked.
- `slide_step(sent, read, next, dt, others, opening)` serves the same tick for an arm that must not stop at a side. It
  takes only the part toward a side out of the step from `sent` to `next`, and the rest of the step stays.
- `distances(q, others, opening)` gives each plane distance, each self-pair clearance and each clearance to another body, with
  its gradient in the joints. Use it for a summary and for the IK push terms. A plan check that reads no gradient
  uses `check_values` (C++ only), which gives the same values in the same order.

### The floors

- A side is a plane `(n, d)` in the rig frame: a point `x` is inside when `n . x + d >= 0`. Each arm reads the
  planes through its base pose `T_rig_base`.
- A part has a role. A `pad` may go past a side by the pad allowance of that side. A `rigid` part keeps a margin
  from every side. `Box` sets the allowances by the desk rule: a pad keeps `pad_margin` (default 0) from every side,
  and may go below a `surface` desk by the finger-bend travel of the gripper less `pad_margin`; every rigid part keeps
  `margin`. A pad meets the desk at most at the `touch_speed` of the box. `press_cap` is the most force with which a
  pad below the desk may press. The guard does not read it.
- A part meets a side at its capsule. A part with a hull meets a side at the lowest corner of the hull, so its plane
  distance is that of its mesh: `min(n . v) + d` over the corners `v`. The hull is the convex hull of the mesh
  vertices, inside the capsule. The self pairs and the other bodies take the capsule.
- A hull with `hull_offsets` moves with the gripper opening, from 0 (closed) to 1 (open): each row gives the offset of
  every corner at one opening, and the offset is linear between two rows. Each call takes an `Opening`: one opening,
  or the openings at the start and at the end of a gripper move. A part meets a side at its lowest corner over these
  openings: at the offset of each end and of each row between them. With no opening, a call takes every opening, from
  0 to 1.
- A `GripperReport(measured, commanded, at)` gives the `Opening` of a call. The check of a move takes
  `to_commanded(now)`: each opening from the measured to the commanded one, so a close command counts from its first
  tick. The deepest pass at the joints read takes `measured(now)`. With no report, or with one that is
  `FRESH_S` (0.25 s) old, both are every opening. A blocking move that a controller plans whole takes no opening: a
  gripper command can come on its way.
- The floor of each check is its limit, or its value at `q_from` less 1e-9 m (for rounding) when that is less. So a
  part that is already past its floor can move back in, and cannot move further out.
- Between two checked points of the walk, a check falls at most `path_tolerance` (1 mm) below its floor. The sample
  count comes from the per-joint rate bound of each check, with 16 samples at least, then 8 bisections. `clip`
  refuses a move whose count does not fit an `int`.

### speed_scale

Near a floor, each part moves toward it at most `approach_gain` times its distance to the floor (`k`, 2.0/s): each
end of its capsule, or each corner of its hull. Over a range of openings, a corner takes its fastest approach and its
least distance over the hull offsets of the range. A pad that may go below the desk meets the desk top at most at `touch_speed` (`v_touch`, 0.05 m/s); the limit falls
linearly to 0 at the pad floor. Above the desk top the limit is `v_touch + k * height`. Near another body the limit
is `k` times the distance to the floor that `clip` uses: `other_clearance`, or the least clearance to that body when
that is less. So a part inside the clearance can move back out, and cannot move further in.

### The side rule

`GuardParams.side_rule` says what a side takes from a step toward it. A `Box` sets it in its `side_rule` field, and
`guard` refuses `params` that ask for another rule than the box.

- `whole_step` (the default): the step slows as a whole, with `speed_scale`. The arm stays on the line that clip
  checked. But an arm that hangs below its reference can rest on a side while its reference is still over it. Then a
  step along the side stops too.
- `toward_part`: the step loses only its part toward the side. The arm goes on along the side, so its path bends there.
  This rule is for an arm of at most 8 joints.

A driver calls `speed_scale` with the first rule and `slide_step` with the second. `clip` and `GuardedStream` read the
rule themselves. Both rules give the same step, bit for bit, when no side, no other body and no self pair is in reach.

`slide_step` gives the step nearest to `next - sent` that meets all of these at once:

- **Speed:** at `sent` and at `read` (the joints that the arm reads), no point of a part goes toward a side faster than
  `speed_scale` lets it. Each point has its own bound, so several sides, a corner, and a pad beside a rigid part each
  take their own part of the step.
- **Floors:** over the whole line of the step, no part goes below the floor that `clip` keeps from `sent`. A part past a
  floor can go back and along, and not deeper.
- **Joint range:** each joint stays in the joint range of `clip`.
- **Joint step:** no joint turns farther than the fastest joint of `next - sent`.

Nearest is by the motion of the hand: the middle of the pads, with the turn of the hand as the motion of a point 3 m
away. So a step straight into a side gives no motion along it, and a push on one fingertip lifts the hand and does not
tilt it. A joint motion that hardly moves the hand has a weight of its own, so a slide does not swing the elbow of an
arm with seven joints.

A self pair and another body do not turn a step. They cut it on its line, as `speed_scale` and `clip` do. With
`GuardParams.self_slides`, a self pair turns it: the step loses only its part toward the limit of the pair, and the arm
goes on along its own link or away from it. `clip` does the same by its side rule, and `self_bound` still says that a
self pair stopped the move. Between two points of its check, the line of a slid step can dip below such a limit by less
than `path_tolerance`; its end does not. A clip that slides takes much more processor time than one that stops. `slid`
says that the step left its line, `part` is the factor of a step cut on it, and `slowest` names the side or the body.
When no step meets all the bounds, the step slows as a whole on its line: `slid` is then false, with a side in
`slowest`.

A slide gives a joint motion of another joint. With `bounds`, the `step_bounds` of a `RateLimiter` or a `JointStream`,
each joint also turns between its bound and rest, so the slide keeps its speed cap, its acceleration cap and its range
brake. Without `bounds`, the caller applies the speed caps again (`RateLimiter.step_scale`).

With `toward_part`, `clip` keeps the hand over its target in the same way: it gives the move nearest to the target, by
the motion of the hand, whose line keeps each floor. The slide of `whole_step` is the nearest by the joints, so the hand
ends away from its target along the side. When there is no such move, or it is no nearer than the stop at the side,
`clip` tries the slide by the joints.

### Not configured

`box=None`, or a box with an empty side list, is the state "not configured". With it, and an empty `others` list:

- `speed_scale` returns 1 and names no side;
- `distances` reports no plane;
- `clip` keeps the joint range and checks the self pairs. On the FR3, for a target inside the joint limits, its
  result is bit-equal to the walk of positronic-franka 0.12.3
  (`stop_before_self_collision`).

A driver maps an absent or disabled rig-config entry to `box=None` at start-up. A code change is not necessary.

### The rate limiter

`RateLimiter.step(q, dq, goal, dt)` gives the joints to send in one tick, from the joints `q` sent last at the speeds
`dq` toward `goal`. `dq` is the `dq` of the last step, or 0 when the arm stood still since then, for example after a
stall. The limiter keeps no state. Each joint has a speed cap `max_speed` and an acceleration cap `max_accel`.

- **Goal:** each joint of the goal goes inside the goal range `[goal_lower, goal_upper]`: the joint range
  `[lower, upper]` with no brake, and less the goal band with a brake (see "Joint range"). A joint past the goal range
  keeps its place on that side, so it can move back in, and cannot move further out. `joint_limit` names each joint
  that this changes.
- **Line:** the wanted speed is along the straight joint line to that goal. It is as high as the speed caps allow,
  and low enough that each joint can stop on the goal at its acceleration cap. One scale on the change of all joint
  speeds then keeps each acceleration cap. So from rest, every step stays on the line, and the joints stop on the
  goal with no overshoot.
- **Stop:** the stop speed `v` of a step of `dt` s solves `v^2 + 2 a dt v = 2 a d` for the rest `d`. After that step,
  the joint can still stop within the new rest at its cap for a next step of any length. So a shorter tick does not
  pass the goal. Near the goal, each step covers most of the rest, and the joints rest on the goal, bit for bit, a
  few steps later. `RateLimiter.stop_speed(distance, dt, accel)` gives this speed. It is 0 for a distance that is not
  above 0, and `inf` for an infinite distance.
- **Joint range:** each joint brakes toward each side of its range. With no `brake`, the brake is the stop at
  `max_accel`, so the joint can stop inside its range. A `RangeBrake` gives each joint a brake `accel` and an
  `offset`: toward a side `d` away, the joint moves at most `v`, with `(v + offset)^2 = 2 accel (d - v dt)`. `v` is 0
  in the rest band `d <= offset^2 / (2 accel)`. A brake at `max_accel` with offset 0 steps as no brake, bit for bit.
  - **Line:** a brake with an offset above 0 or an `accel` below `max_accel` can bind before the stop at
    `max_accel`. Then the wanted speed of the line also keeps that brake for each joint that moves toward a side. So
    the step stays on its line, and a joint near its limit slows the whole move. `joint_limit` names each joint whose
    brake sets the speed of the line.
  - **Backstop:** after the acceleration cap, each joint brakes alone. This brake passes the acceleration cap only
    when the input speed is too high, for example after a goal change near a limit. It skips a joint only when the
    acceleration cap did not cut the step and the brake of that joint set the speed of the line: then a rounding
    excess of one unit does not take the step off its line. `joint_limit` names each joint that this brake slows.
  - **Goal band:** with a brake, the goal range is `[lower + band, upper - band]`, with
    `band = offset^2 / (2 accel) + offset max_dt`. At the edge of the goal range the brake speed is above 0, so a step
    lands on a goal there in a finite count of steps and rests on it, bit for bit. A joint in the band does not move
    toward its side. A band that leaves no goal range is refused.
- **Late tick:** a step counts `min(dt, max_dt)` s, with `max_dt` the control period. A late tick does not catch up.
- **No time:** a step of `dt` 0 is a hold. `step` gives `q` at the speeds `dq` with `dt` 0, and `step_bounds` gives
  0 for each joint.
- **No acceleration cap:** a `max_accel` of `inf` is no acceleration cap for that joint. Its speed changes in one
  step, and it can stop at once, so its stop speed is `d / dt`. When no joint of the line has a cap, a step goes
  along the line with the farthest joint at its speed cap, and a goal within one step is reached in that step, bit
  for bit. A joint with no cap on a line with capped joints takes the one scale of the line, so the capped joints
  set its speed. `step_bounds` and `within_stop` give one step at the speed cap for that joint. A `TrackParams`
  takes the same `max_accel` for its limiter.

`RateLimiter.step_bounds(q, dq, dt)` gives the least and the most turn of each joint in one step toward any goal:
the speed between `dq` and the speed cap, within the acceleration cap, then the joint range brake. Each step of `step`
lies inside them. A turn inside them keeps the caps of that joint, so a check that changes a step, as
`ObstacleCheck.clear_step` does, can take them as its step range.

Two calls serve a check of the goal move. `RateLimiter.goal_within_range(q, goal)` gives the goal inside the goal
range, as `step` aims at it. In C++, `RateLimiter::within_stop(move, dq, dt)` gives the part of a move, along its line,
that the joints can travel from the speeds `dq` before they stop: one step up to the speed cap, then a brake at the
acceleration cap. A guard clip of that part checks the goal move as far as the next ticks can reach.

A driver that changes a step after the limiter, as the press cap does, calls `RateLimiter.step_scale(q, dq_step, dt)`:
one factor in [0, 1] on the joint step from rest that keeps the speed cap and the range brake.

### The maker's joint speed limit

A maker can limit the speed of a joint near its own joint range. `JointSpeedLimits` holds such a curve: toward a side
`d` rad away, a joint moves at most `min(max_speed, max(0, sqrt(2 accel d) - offset)) - tolerance`, with `accel` and
`offset` in its `brake`, and `d` from the maker's own `[lower, upper]`. `speed_limits_at(limits, q)` gives the curve
at the joints `q`. The `joint_speed` section of the `fr3` arm table holds the FR3 curve of libfranka 0.15.3
(`rate_limiting.h`), and `ArmTable.joint_speed.limits()` gives it to the core. The other arm tables have none.

`within_share(base, limits, share)` gives the `RateLimits` of `base` with each joint at or under `share` of the curve:
the speed cap `min(max_speed, share (limits.max_speed - tolerance))` and the range brake
`{share^2 accel, share (offset + tolerance)}`. The brake measures `d` from the range of `base`, so that range must lie
inside the curve range. A `base` with a brake and a `share` outside `(0, 1]` are refused.

`envelope_within_curve(limits, curve, share, points)` (C++ only) checks the `dt` 0 speed of a `RateLimits`, which
bounds the speed of each `dt`, against a maker curve, for example the speed limit that a robot reports. It takes
`points` grid points over each joint range. Both the speed and the curve rise with the distance to a side, so the
speed at a point must fit `share` of the curve at the next point toward that side; then the bound holds between the
points too. Where the curve is at or under 0, the speed must be 0. It refuses a curve that falls with the distance to
a side.

### The joint stream

`JointStream(limits, rest_after)` keeps the state of one stream of joint goals: the joints sent last, their speeds and
the time of that step. Each step goes through a `RateLimiter`, so every step keeps its caps and its brake.

- `reset(q, now)`: the arm holds `q` at rest at the time `now`. `reset(q, now, speeds)`: the arm is at `q` at the
  joint `speeds` of a step that another source sent, for example a servo.
- `step(goal, now)`: one step toward `goal`. It counts the time since the last step, up to `max_dt`; `RateStep.dt` is
  that time. After a gap longer than `rest_after`, the arm held the joints sent, so the step starts from rest.
- `step_bounds(now)`: the least and the most turn of each joint in a step at the time `now`, toward any goal
  (`RateLimiter::step_bounds` from the speeds that the step starts from). A check that cuts the step takes these
  bounds, so the step it keeps holds the caps.
- `commit(q_sent)`: the joints that the driver sent, when a check cut the last step. The next step starts from them.
- `set_limits(limits)`: the stream takes other limits from the next step on, and keeps the joints sent, their speeds
  and the time. A driver that turns an acceleration cap on and off keeps one stream.
- `travel_time(goal, dt, most=600)`: the time until the stream rests, from its state now, with a step toward `goal`
  each `dt` s, as `step` takes them: a `dt` past `rest_after` starts each step from rest. The joints rest where a
  step from rest keeps them. A driver takes it for the time of a move and its timeout. A stream that does not rest
  within `most` s gives infinity.

### The guarded stream

`GuardedStream(stream, guard, obstacles)` is a `JointStream` that the guard checks on each tick, and the
`ObstacleCheck` too when there are `obstacles` (`StreamObstacles{check, approach_rate}`). The guard can be absent. `tick(goal, q_read, now,
others, use)` gives a `StreamTick` in this order:

1. The guard clips the goal move from the joints sent, as far as the joints can travel before they stop
   (`RateLimiter::within_stop`). A clip of the whole move to a far goal is too slow for a tick; a later tick checks
   the rest. A cut goal is the goal of the stream.
2. The stream steps toward the goal.
3. With obstacles, `ObstacleCheck::clear_step` keeps the step clear at the joints sent and at the joints read, inside
   the `step_bounds` of the stream: a point moves toward a box at most `approach_rate` times its gap per second.
   Where the acceleration cap cannot slow the arm that much, the step is the slowest step inside the bounds. Only
   where that step does not keep the arm clear does the step stop sharper.
4. With the side rule `whole_step`, the guard cuts the step on its line: one part of the step, the least of the part
   inside the joint range of the guard (`Guard::range_part`), the part that the clip keeps, and the `speed_scale` at
   the joints sent and at the joints read. A cut keeps each joint within its speed cap, because no joint takes motion
   from another. With `toward_part`, the guard gives the `slide_step` inside the `step_bounds`. The stream commits a
   cut step. No step passes a guard cut; a cut step can stop a joint sharper than the acceleration cap.

With `GuardUse::kEnforce`, the step that a tick sends meets each of these invariants at once:

- **Speed:** each joint turns at most its speed cap times the step time. A stream at speeds above the cap, after a
  reset with speeds or a `set_limits` to a lower cap, slows to the cap within the acceleration cap first.
- **Acceleration:** each joint step is inside the `step_bounds` of the stream. A cut that stops a joint sharper (an
  obstacle stop or a guard cut) keeps it between those bounds and rest, and so does a slide along a side.
- **Joint range:** each joint stays in the range of the stream and in the clip range of the guard, or keeps its place
  on the side where it is past a range.
- **Guard:** no part passes a side, and no pair comes nearer than the guard allows.
- **Obstacles:** at the joints sent and at the joints read, no point goes deeper into its clearance, and to first
  order no point moves toward a box farther than its gap. A point moves toward a box at most `approach_rate` times
  its gap per second, unless the acceleration cap cannot slow the arm that much.
- **Line:** a guard cut with the side rule `whole_step` keeps the line of the step that it cuts.

No stage undoes the invariants of a stage before it. The obstacle stage slides the step along a box, inside the
`step_bounds`: the slide keeps the motion that stays clear. With `whole_step`, the guard stage does not slide: it cuts
the step on its line, so the arm keeps its path, and a part of a step inside the `step_bounds` stays between them and
rest. A part of a clear step keeps each first-order obstacle bound, but its pose can curve into a clearance. So the
obstacle check runs again on a step that the guard cut, with its range pinned to that step: the check keeps the step,
or shrinks it toward rest. A shorter step keeps the guard cut and the line too. A slide of `toward_part` goes through
the same check.

`goal` is the goal that the stream steps toward: with `GuardUse::kEnforce`, the clip of a cut goal. `goal_cut` says
that the guard or the goal range moves the goal, so the stream does not rest on it. `obstacle_cut` says that the
obstacle check moved the step, and `step_cut` that the guard cut it. `step_clip` is the guard clip of the step, and
`step_scale` the lower `speed_scale` of the step, at the joints sent or at the joints read: their sides and bodies
name what cuts or slows the step. With `GuardUse::kReport`, the tick
runs the same checks and reports their cuts, but sends the steps of the stream uncut: for a move that must end where
it aims. The caps and the range brake still hold.

A stream with no guard (`guard` is `None`, `std::nullopt` in C++) runs only the stream and the obstacle stage, for an
arm that has no box. `goal_clip` and `step_clip` then keep the whole move, `step_scale` is 1 and `step_cut` is false.
`goal_cut` still says that the goal range moves the goal. Such a tick refuses `others`, because only a guard checks
the other arms. The guard argument has no default, so a stream runs with no guard only where the caller says so.

### ReachSolver

`ReachSolver::solve(target, q_ref, opening)` finds the joints near `q_ref` that put a tool closest to a target pose. It
is the live-command IK of positronic-franka 0.12.7, for any number of joints. It never refuses a finite `q_ref` and a
rigid target: a target out of reach gives the closest joints and the miss.

- The tool is a pose `tool` fixed to the link `tool_link`. The target is a tool pose in the arm base frame.
- **Closest** is the least `|dp|^2 + (rotation_weight * dtheta)^2` over the joint box, from `q_ref`, by Gauss-Newton
  steps with a backtracking line search. The steps do not leave the posture of `q_ref` for another IK branch.
- **The joint box**: each joint stays within `window` of `q_ref`, and inside the joint range of the guard. A joint of
  `q_ref` more than `window` past its range takes the point of the window nearest the range, so it moves back by
  `window` on each solve.
- **Damping**: when the smallest singular value of the tool Jacobian at `q_ref` is below `damping_singular_value`, a
  cost on `q - q_ref` damps the move (Chiaverini's law).
- **Posture pull**: on an arm with more than 6 joints, a cost pulls the joints along the null space of the tool
  Jacobian toward `posture`, by `posture_pull` of the offset per solve. An empty `posture` turns it off.
- **Push terms**: a self pair less than `self_push_band` above its limit, and a bounded part less than
  `plane_push_band` above its floor at a side, add a cost that pushes them apart. 1 cm inside a band costs as much as
  `push_weight` cm of tool miss. `opening` places the hulls of the gripper, as for the `distances` of the guard: with
  no opening, a side holds the tool at the lowest corner over every opening. Give the solve and the clip of a command
  the same `opening`.
- A descent stops at a step below 1e-9 rad, or after `max_iterations` steps. When the full steps do not settle, a
  second descent backtracks each step until the cost falls.

The solve does not clip. `result.q` is in the joint box, and `result.start` is the point of the joint box nearest
`q_ref`. To get the result of positronic-franka 0.12.7, clip the move: `guard.clip(result.start, result.q)`. A slide
of that clip can leave the window.

`result.miss_m` and `result.miss_rad` are the distance and the angle of the tool at `result.q` from the target.
`result.bound_sides` and `result.self_bound` name what keeps the tool more than 1 mm short of the target (1 rad counts
as `rotation_weight` m): each side whose push, left out, lets the solve go on from `q`, and the self pairs by the same
rule. A target out of reach, or at a joint limit, names none. A solve that runs out of `max_iterations` while its
joints still move names none: `miss_m` and `miss_rad` show how far it is from the target, and a solve from `q` goes on
from there.

In C++, `solve(target, q_ref, model, opening)` takes the tool pose and its Jacobian from `model`, for an arm that
reports its own calibrated kinematics. The guard keeps the chain.

`ReachParams` in `include/shared_kinematics/reach.hpp` holds each setting and its default.

### HoldCount

`HoldCount` counts the commands that the box, or the arm itself, keeps short of their target: per side of the box, and
for the self pairs together. A driver calls `start_command()` for each new command and `hold(result)` for each
`ReachResult` and `ClipResult` of that command. A command counts once at a side, whether the push of the solver or
the clip of the guard holds it there, and on however many ticks. `hold_at(side)` counts a hold of another step of the
driver, such as a press limit.

A command is one call of a driver for a target, also with the same joints or pose as the last one. It is in force from
its `start_command()` to the next one, and only a hold of the command in force counts.

### Tracker

`Tracker::step(target, q_read, dt, others)` gives the joints to send in one tick for a streamed target. It joins the
reach solver and a `GuardedStream` with the caps of `TrackParams` and the guard. It never refuses a target, and it
does not change the posture of the arm. Nothing calls it yet.

- **Target:** a `PoseTarget` (a tool pose in the arm base frame) or a `JointTarget`. For a pose, the reach solver
  finds the goal from the joints sent last, with `TrackParams.reach` (8 steps, `rotation_weight` 0.1, `window` 0.5).
  For joints, the goal is the target inside the joint range of the limiter, and at most `window` from the joints
  sent, on the line to the target. A joint target past the joint range is a miss, as a pose out of reach is. A
  joint target in the goal band is no miss: the limiter stops the arm at the edge of the goal range.
- **Miss:** `miss_m` and `miss_rad` are the distance and the angle of the tool at the goal from the target, before the
  guard. `reach` holds when `sqrt(miss_m^2 + (rotation_weight * miss_rad)^2)` is above `reach_tolerance`.
- **On a miss:** `on_miss` sets what the goal does while the target is out of reach. With `OnMiss::kHold` (the
  default) the goal stays at the goal of the last tick, so the arm stops there and holds still. With
  `OnMiss::kFollow` the goal is the closest goal that the solve finds, at the edge of reach. A pose target is out of reach when the
  probe solve misses it too. The probe has no window, no damping and no push from a floor, so a far target, or a
  target that only the push of a side misses, is in reach. It starts from the joints sent and from where it stopped
  in the last tick, and keeps the nearer result, so it finds a far target in reach in a few ticks. A joint target is
  out of reach when it is past the joint range. The miss of a held tick is that of the held goal.
- **Slide:** each check of the guard (a side, a self pair, another body) less than `slide_band` above its floor at the
  joints sent or read adds a row `gradient . move >= -(distance above the floor)`. The move to the goal is the move
  nearest to the wanted move that keeps these rows. So an arm at a side slides along it, and does not stop at the
  first contact of a straight path that dips into the side. A check that bends the move holds the arm.
- **Tick:** a tick of the guarded stream takes the end of that move as its goal (see "The guarded stream"). The guard
  clips the goal move, the stream steps toward the goal from the joints sent last at the speeds of the last step, and
  the guard cuts the step by its side rule. The step counts `dt`, at most `max_dt`; the tracker sums the `dt` of each
  tick as the time of the stream. With no slide, a joint target inside the window steps as a `GuardedStream` with the
  same caps and guard.
- **Stall:** the joints sent stay within `standoff` of the joints read. When the joints sent last are farther, the
  arm was moved or did not follow: the tick starts from the nearest joints in the standoff, at rest. When the step
  would leave the standoff, one factor cuts it at the edge, on its line. Both are a stall. `reset(q_read)` starts from
  `q_read` at rest; call it at start, after a blocking move and after a fault. A tracker with no reset starts from the
  first `q_read`.
- **Other bodies:** the reach solver pushes only against the self pairs and the sides. The other bodies, for example
  the other arm of a pair, act in the slide and in the tick. So the miss is that of the arm alone, and `others` names
  each other body that stops or slows the arm. The same `others` serve each stage: give the capsules of the committed
  move of each other body (`swept_capsules`).

`held` names each reason that keeps the joints sent from the target (`Hold`: reach, joint limit, side, self, other,
speed, accel, stall). `sides` and `others` name the sides and the other bodies that bend, stop or slow the step. Each
tick keeps the speed cap. Each tick keeps the acceleration cap too, unless the guard cuts or slows the step, a stall
restarts it, or the limiter brakes at the joint range.

`TrackParams` in `include/shared_kinematics/tracker.hpp` holds each setting and its default. The tracker refuses a guard
with a side whose name starts with `other:`, because `speed_scale` names another body with that prefix.

### ObstacleCheck

`ObstacleCheck::clear_step(sent, measured, step, rate, low, high, within_farthest)` gives the joint step nearest to
`step` that keeps the points of an arm clear of fixed axis-aligned boxes (`Obstacle`). A driver calls it once per
command.

- **Points:** each link of the chain that keeps clear has points that stand for its mesh (`LinkPoints`). A point has
  a cover: how far the mesh near it reaches from it. The gap of a point is its distance to an obstacle less its cover
  and the clearance of its link. A clearance can be negative, so that a fingertip presses on a table.
- **Two poses:** the check reads each gap at the joints sent and at the joints read, so an arm that sags below its
  command keeps clear too.
- **Rate:** to first order in the step, a point moves toward an obstacle no farther than `rate` times its gap,
  unless the slowest step in `[low, high]` breaks that rate too (see Projection). `rate` is the approach rate times
  the time of the step. Along an obstacle, a point moves freely.
- **Curve:** a joint step turns a point on an arc. The joints that the step reaches hold each point no deeper in its
  clearance than at the start. A step that a pair curves into halves toward the slowest step, at most `halvings`
  times, then toward rest as many times, then the arm stops.
- **Projection:** the step that breaks a pair bound goes to the nearest step that keeps the bounds of the points that
  it breaks, `rounds` times. Then it shrinks toward the slowest step in `[low, high]` until it keeps the approach
  rate. The approach rate yields to the range: a caller can give the turns that its acceleration cap allows, and an
  arm cannot slow faster than that cap. So where no step between the slowest step and `step` keeps the rate, the
  slowest step stays if it keeps the gap law: to first order, no point moves toward an obstacle farther than its
  gap. The gap law does not yield: where the slowest step breaks it, the step shrinks toward rest until it keeps the
  approach rate, and can leave the range.
- **Spheres:** a sphere around the points of each link gives a lower limit of the gaps of the link and of its
  approach. A step that the spheres keep clear returns at once, bit for bit. Else the check finds the gap of a point
  only for a link and an obstacle whose sphere can come near. The constructor refuses a `reach` lower than the
  farthest that a sphere can be from a joint axis that turns it.
- **Range:** `step` is in `[low, high]`, and so is each joint of the result, unless the result shrinks toward rest
  (see Curve and Projection). With `within_farthest`, no joint of the result turns farther than the farthest joint of
  `step`.

`least_gap(q)` gives the least gap of any point to any obstacle at joints `q`. `ObstacleCheckParams` in
`include/shared_kinematics/obstacle_check.hpp` holds each setting and its default. One instance keeps its work arrays
between calls, so in C++ one thread uses it at a time; in Python two threads may share it, and their calls run in
turn.

The Python module builds with `-ffp-contract=off`, and the check does each sum and product in scalar steps, with no
Eigen product. So a CPU with fused multiply-add rounds each of them as a CPU with none, and an aarch64 wheel rounds as
an x86-64 wheel does. The sine and the cosine of a joint come from the C library of each machine. glibc on x86-64
can give another last bit for them on a CPU with no fused multiply-add, so two machines can give steps that differ in
the last bits.

### The press cap

A soft arm lags behind its reference, and the spring presses the arm on a side with the distance between them.
`cap_press(gradients, stiffness, q, ref, next, cap)` keeps this press at or below `cap` (N) while the arm slides along
the side. It takes the joint reference before (`ref`) and after (`next`) one step, the joint stiffness `K` (Nm/rad) of
the spring, and one row of `gradients` per contact: the gradient `g` in the joints of the distance of that contact from
its side. The caller chooses the contacts, for example the pads that are past a side. A row of zeros is no contact, so a
control loop can keep one row for each pad at each side: in C++, `cap_press_into` then takes no heap memory.

- The press on a contact is `g · (q - ref) / (gᵀ K⁺ g)`. A contact that the spring cannot press does not cut the step.
- The step loses only the part that presses a contact past the cap. A contact already past the cap goes no deeper.
  Its own press does not lift it, but the part that goes for another contact can. No contact goes deeper than `next`
  takes it. A step that no contact cuts comes back bit for bit.
- That part is along `K⁺ g`. With no friction, an arm on a rigid side then rests at the same place on the side as with
  no cap. A part along `g` would move the arm along the side.
- With more than one contact, `q` is the step nearest to the whole step, by the energy of the spring, that keeps each
  contact at its cap. `on_line` is the step cut short on its straight line, for a caller that must stay on that line.
- The energy `dqᵀ K dq` of the step does not grow, but one joint can turn further than in the whole step. The caller
  applies its joint speed caps again (`RateLimiter.step_scale`) and its other limits. A factor in [0, 1] on the step
  from `ref` keeps the press cap.

### The press limit of a stiff arm

An arm that holds its own position with stiff joints presses hard over a few millimetres, so a cut step is too late
for it. `PressLimit(stiffness)` (C++ only) tells its driver when to slow a pad, when to stop it, and where a target
that is too deep goes instead. The press is that of `cap_press`: `g · (q - ref) / (gᵀ K⁻¹ g)`, with the stiffness of
each joint of that arm.

- `read(guard, rows, q, ref, force, opening)` gives each pad that may pass its side, with its press. `force(n)` is the
  force that the arm measures along `-n`, or none for no data, with `n` in the base frame of the arm. The larger of the
  two counts. A reference less than 10 mm over the side does not go down with no data. `opening` is the gripper opening
  with which the caller measured `rows`. The driver gives it here only: `yield` and `raised` use the same one.
- `most_speed(pad, height, cap, touch_speed)` is how fast the pad may go down. It has no limit from 25 mm over the side.
  Lower, it is the touch speed up to 45% of the cap, and 0 from about 85%.
- `yield(guard, end, cap, scratch)` gives the height at which a too-deep target `end` keeps 80% of the cap, and
  `raised(guard, from, rise, scratch)` the joints there: up along the normal of the side, with the hand not turned.

The driver keeps its own part: how it reads the force, how it slows its motion, and how it frees a pad that is stuck.

### The wait for rest

`wait_for_rest(rule, read, now, sleep)` waits until an arm is at rest. Each driver gives its own `RestRule`:
`max_speed` (rad/s), `readings`, `period` (s) and `timeout` (s). The wait calls `read` for the speed of each joint. A
reading is slow when each joint moves slower than `max_speed`; a speed that is not finite is not slow. The arm is at
rest after `readings` slow readings in a row. The wait checks the timeout after each reading, then sleeps `period`
s. At `timeout` s after its start it stops, and the arm is not at rest. The `RestWait` result gives the count of
readings and of slow readings, the longest run of slow readings, and the top speed of the last, the slowest and the
fastest reading, so that a driver can tell why an arm is not at rest. An exception of `read`, `now` or `sleep` leaves
the wait.

## Python API

```python
import shared_kinematics as sk

model = sk.load_arm(urdf, sk.arm_table('fr3'), sk.gripper_table('robotiq_2f85'), attachments=(), base_pose=None)
box = sk.Box(
    sides=[
        sk.Side(name='desk', kind='surface', n=(0, 0, 1), d=0.0),
        sk.Side(name='front', kind='surface', n=(-1, 0, 0), d=0.8),
        sk.Side(name='back', kind='virtual', n=(1, 0, 0), d=0.3),
    ],
    finger_bend_travel=0.0,
    margin=0.005,
)
guard = sk.guard(model, box)  # box=None: not configured

# opening: a float in [0, 1] (0 closed), or sk.Opening(start, end) for a gripper move; none: every opening
result = guard.clip(q_from, q_to, others=[], opening=sk.Opening(measured, commanded))  # -> ClipResult
scale = guard.speed_scale(q, dq_step, dt, others=[], opening=sk.Opening(measured, commanded))  # -> ScaleResult
step = guard.slide_step(sent, measured_q, next_q, dt, others=[], opening=sk.Opening(measured, commanded))  # -> SideStep
rows = guard.distances(q, others=[], opening=measured)  # -> Distances
deepest = sk.deepest_per_side(rows)  # -> dict[side, PlaneDistance]

# Two arms: each driver publishes its committed move; the other driver clips against it.
committed = guard.swept_capsules(q_now, result.q)  # list[WorldCapsule], rig frame
now = guard.capsules_at(q)  # list[WorldCapsule], rig frame, for speed_scale
rows = guard.capsule_rows_at(q)  # the same capsules as an ndarray[N, 7], for a check in each tick

limiter = sk.RateLimiter(sk.RateLimits(max_speed=v, max_accel=a, lower=lower, upper=upper, max_dt=0.01))
step = limiter.step(q, dq, goal, dt)  # -> RateStep

solver = sk.ReachSolver(guard, tool_link, tool=np.eye(4), params=sk.ReachParams())
opening = sk.Opening(measured, commanded)
reach = solver.solve(target, q_ref, opening=opening)  # -> ReachResult; target: a 4x4 tool pose in the arm base frame
step = guard.clip(reach.start, reach.q, opening=opening)  # the caller clips the move

tracker = sk.Tracker(guard, tool_link, tool=np.eye(4), params=sk.TrackParams(max_speed=v, max_accel=a, max_dt=0.01))
tracker.reset(q_read)  # at start, after a blocking move, after a fault
step = tracker.step(sk.PoseTarget(target), q_read, dt, others=[])  # -> TrackStep; or sk.JointTarget(q)

check = sk.ObstacleCheck(
    chain,
    [sk.LinkPoints(link, points, cover, clearance)],
    [sk.Obstacle(lower, upper)],
    base_pose=np.eye(4),
    params=sk.ObstacleCheckParams(),
)
step = check.clear_step(sent, measured, step, rate, low, high, within_farthest=True)  # -> ndarray
gap = check.least_gap(q)  # -> float, inf with no obstacle
```

| Name | Signature |
|---|---|
| `load_arm` | `(urdf: str, arm: ArmTable, gripper: GripperTable \| None = None, attachments: Sequence[Attachment] = (), base_pose: ndarray[4, 4] \| None = None, gripper_self_pairs: bool = False) -> ArmModel` |
| `arm_table`, `gripper_table` | `(name: str) -> ArmTable`, `(name: str, *, hulls: bool \| None = None) -> GripperTable`: the bundled tables, for example `fr3`, `yam`, `wxai`, `robotiq_2f85`, `linear_4310` and `wxai_v0_follower`; `ArmTable.joint_speed` is a `JointSpeedTable` (`limits() -> JointSpeedLimits`) or `None`; `GripperTable.without_hulls() -> GripperTable` is the table with no hull |
| `guard` | `(model: ArmModel, box: Box \| None = None, params: GuardParams \| None = None) -> Guard`: with a box, the guard takes the `touch_speed` and the `side_rule` of the box |
| `others` | the other bodies of a call: each one is a `list[WorldCapsule]`, or an `ndarray[N, 7]` with one row `[ax, ay, az, bx, by, bz, r]` per capsule. The two forms give the same bits, and the array takes much less processor time |
| `Guard.clip` | `(q_from, q_to, others: list[list[WorldCapsule]] = []) -> ClipResult` |
| `Guard.speed_scale` | `(q, dq_step, dt: float, others: list[list[WorldCapsule]] = []) -> ScaleResult` |
| `Guard.slide_step` | `(sent, read, next, dt: float, others: list[list[WorldCapsule]] = [], opening: Opening \| float = Opening(), bounds: StepBounds \| None = None) -> SideStep`: at most 8 joints |
| `Guard.distances` | `(q, others = []) -> Distances` |
| `Guard.swept_capsules` | `(q_from, q_to) -> list[WorldCapsule]` |
| `Guard.capsules_at` | `(q) -> list[WorldCapsule]` |
| `Guard.capsule_rows_at` | `(q) -> ndarray[N, 7]`: `capsules_at` as an array, in the form that `others` takes |
| `Guard.self_pair_limit` | `(pair: int) -> float`: the clearance limit of that self pair (`clip` keeps the pair at it, or at the start clearance when that is lower) |
| `ClipResult` | `q`, `fraction`, `bound_sides: list[str]`, `self_bound: bool`, `others_bound: list[int]`, `slid: bool`, `joint_limit: list[int]` (the joints that clip kept inside the joint range), `bound: bool` |
| `ScaleResult` | `s: float`, `slowest: str \| None` (a side name, or `other:<index>`) |
| `SideStep` | `q` (the joints to send), `slowest: str \| None` (as in `ScaleResult`), `slid: bool` (the step left its line), `part: float` |
| `Distances` | `planes: list[PlaneDistance]`, `pairs: list[PairDistance]`, `others: list[OtherDistance]`; each row has its gradient |
| `GuardParams` | `path_tolerance=0.001`, `least_samples=16`, `bisections=8`, `approach_gain=2.0`, `touch_speed=0.05`, `other_clearance=0.05`, `swept_spacing=0.01`, `max_swept_samples=64`, `gripper_clearance=0.01`, `joint_limit_margin=0.0` (rad), `side_rule=SideRule.WHOLE_STEP`, `self_slides=False` |
| `Box` | `sides: list[Side]`, `finger_bend_travel: float = 0.0`, `margin: float = 0.005`, `pad_margin: float = 0.0`, `touch_speed: float = 0.05` (m/s), `press_cap: float = 10.0` (N), `side_rule: 'whole_step' \| 'toward_part' = 'whole_step'` |
| `Side` | `name: str`, `kind: 'surface' \| 'virtual'`, `n: (x, y, z)`, `d: float` |
| `RateLimiter` | `(limits: RateLimits)`; `step(q, dq, goal, dt: float) -> RateStep`; `step_bounds(q, dq, dt: float) -> StepBounds`; `step_scale(q, dq_step, dt: float) -> float`; `goal_within_range(q, goal) -> ndarray`; static `stop_speed(distance, dt, accel, offset=0.0) -> float` (each argument a number or an array; arrays give an array; `dt` 0 gives `sqrt(2 accel distance) - offset`, the most speed of any `dt`) |
| `RateLimits` | `max_speed`, `max_accel`, `lower`, `upper`: one entry per joint (rad/s, rad/s², rad); `inf` in `max_accel` is no acceleration cap; `max_dt: float`: the control period (s); `brake: RangeBrake \| None = None` (none: the brake at `max_accel` with offset 0) |
| `RangeBrake` | `(accel, offset)`: one entry per joint. Toward a side `d` rad away, a joint moves at most `v`, with `(v + offset)^2 = 2 accel (d - v dt)`, and 0 when `d <= offset^2 / (2 accel)`. `accel` (rad/s²) is above 0 and at most `max_accel`; `inf` needs `offset` 0. `offset` (rad/s) is 0 or more |
| `JointSpeedLimits` | `(max_speed, brake: RangeBrake, tolerance: float = 0.0, lower, upper)`: a maker's joint speed limit near its own joint range, one entry per joint (rad/s, rad/s², rad); `accel` is half the `k` of `sqrt(k d)` |
| `speed_limits_at` | `(limits: JointSpeedLimits, q) -> (down, up)`: the most speed toward lower (0 or less) and toward upper at `q` |
| `within_share` | `(base: RateLimits, limits: JointSpeedLimits, share: float) -> RateLimits`: `base` capped at `share` of the curve |
| `cap_press` | `(*, gradients, stiffness, q, ref, next, cap: float) -> PressStep`: `gradients` has a row per contact and a column per joint, at most 8 joints; `cap` (N) is above 0, and `inf` is no cap |
| `PressStep` | `q`, `on_line`: the reference after the step (rad); `press`: per contact, before the step (N), below 0 when the spring pulls it off its side; `contact: int \| None`: the row that cuts the step most |
| `RestRule` | `(max_speed: float, readings: int, period: float, timeout: float)`: `max_speed` (rad/s) is above 0, `readings` is 1 or more, `period` and `timeout` (s) are 0 or more |
| `wait_for_rest` | `(rule: RestRule, read: Callable[[], ArrayLike], now: Callable[[], float], sleep: Callable[[float], None]) -> RestWait`: `read` gives the speed of each joint (rad/s), `now` the time (s) |
| `RestWait` | `at_rest: bool`, `readings`, `slow`, `longest_run: int`, `last`, `lowest`, `highest: float`: the top speed of the last reading (NaN when a speed is not finite), and the least and the most finite top speed |
| `RateStep` | `q`, `dq`, `accel_bound: bool` (the acceleration cap cut the change of speed), `joint_limit: list[int]`, `dt: float` (the time that the step counts) |
| `StepBounds` | `least`, `most`: the least and the most turn of each joint in one step (rad) |
| `JointStream` | `(limits: RateLimits, rest_after: float)`; `reset(q, now: float, speeds)` (`speeds` optional, rest when absent); `step(goal, now: float) -> RateStep`; `step_bounds(now: float) -> StepBounds`; `commit(q_sent)`; `set_limits(limits: RateLimits)`; `travel_time(goal, dt: float, most: float = 600.0) -> float`; `sent`, `speeds` (copies), `started`, `limits`, `rest_after` |
| `GuardedStream` | `(stream: JointStream, guard: Guard \| None, obstacles: StreamObstacles \| None = None)`; `reset(q, now: float, speeds)` (`speeds` optional); `tick(goal, q_read, now: float, others: list[list[WorldCapsule]] = [], use: GuardUse = GuardUse.ENFORCE) -> StreamTick`; `step_bounds(now: float) -> StepBounds`; `commit(q_sent)`; `set_limits(limits: RateLimits)`; `travel_time(goal, dt: float, most: float = 600.0) -> float`; `sent`, `speeds` (copies), `started`, `guard` (`None` with no guard). Two threads may share a stream: their calls run in turn |
| `StreamTick` | `step: RateStep`, `goal`, `goal_clip: ClipResult`, `step_clip: ClipResult`, `step_scale: ScaleResult`, `goal_cut: bool`, `obstacle_cut: bool`, `step_cut: bool` |
| `StreamObstacles` | `(check: ObstacleCheck, approach_rate: float)`: the stream takes a copy of the check; `approach_rate` (1/s) is above 0 |
| `GuardUse` | `ENFORCE` (send the goal and the steps as the guard cuts them), `REPORT` (report the cuts, send the steps uncut) |
| `Attachment` | `name`, `mount_type`, `link`, `a`, `b`, `radius`, `pairs_with: list[str] \| None = None`, `self_clearance: float \| None = None` |
| `ReachSolver` | `(guard: Guard, tool_link: int, tool: ndarray[4, 4] = eye(4), params: ReachParams = ReachParams())`; `solve(target: ndarray[4, 4], q_ref, opening: Opening \| float = Opening()) -> ReachResult`; `tool_pose(q) -> ndarray[4, 4]` |
| `ReachResult` | `q`, `start` (the point of the joint box nearest `q_ref`), `miss_m: float`, `miss_rad: float`, `bound_sides: list[str]` (the sides whose push keeps the tool short), `self_bound: bool` (the self pairs do) |
| `HoldCount` | `(sides: list[str])`; `start_command()`; `hold(result: ReachResult \| ClipResult)`; `hold_at(side: str)`; `sides: dict[str, int]`, `self_pairs: int` |
| `Tracker` | `(guard: Guard, tool_link: int, tool: ndarray[4, 4] = eye(4), params: TrackParams)`; `reset(q_read)`; `step(target: PoseTarget \| JointTarget, q_read, dt: float, others: list[list[WorldCapsule]] = []) -> TrackStep`; `sent` (the joints sent last, or `None`). Two threads may share a tracker: their steps run in turn |
| `TrackParams` | `max_speed`, `max_accel`: one entry per joint; `max_dt: float`; `brake: RangeBrake \| None = None`; `standoff=0.4` (rad), `slide_band=0.02` (m), `reach_tolerance=0.001`, `reach=ReachParams(max_iterations=8, rotation_weight=0.1)`, `on_miss=OnMiss.HOLD` |
| `OnMiss` | `FOLLOW` (the goal follows the target to the edge of reach), `HOLD` (the goal stays at the goal of the last tick) |
| `PoseTarget`, `JointTarget` | `(pose: ndarray[4, 4])`: a tool pose in the arm base frame; `(q)`: the joints |
| `TrackStep` | `q`, `dq`, `goal`, `miss_m: float`, `miss_rad: float`, `held: list[Hold]`, `sides: list[str]`, `others: list[int]` |
| `Hold` | `REACH`, `JOINT_LIMIT`, `SIDE`, `SELF`, `OTHER`, `SPEED`, `ACCEL`, `STALL` |
| `ObstacleCheck` | `(chain: Chain, links: list[LinkPoints], obstacles: list[Obstacle], base_pose: ndarray[4, 4] = eye(4), params: ObstacleCheckParams = ObstacleCheckParams())`; `clear_step(sent, measured, step, rate: float, low, high, within_farthest: bool) -> ndarray`; `least_gap(q) -> float` |
| `LinkPoints` | `(link: int, points: ndarray[n, 3], cover: ndarray[n], clearance: float)`: points in the link axes |
| `Obstacle` | `(lower: (x, y, z), upper: (x, y, z))`: an axis-aligned box in the world frame |
| `ObstacleCheckParams` | `rounding=1e-9` (m), `reach=1.0` (m), `rounds=3`, `halvings=4`, `passes=8` |
| `ReachParams` | `window=0.5` (rad, can be infinite), `max_iterations=60`, `rotation_weight=1.0` (m per rad), `damping_singular_value=0.1`, `posture` (empty: no pull), `posture_pull=0.02`, `posture_weight=0.1`, `self_push_band=0.01`, `plane_push_band=0.01`, `push_weight=20.0` |

Joint vectors are numpy arrays in the joint order of the arm table. Lengths are in metres, angles in radians.

Each numeric input must be finite. A length, a radius, a clearance, a speed and a gain must also be 0 or more, and
`path_tolerance`, `swept_spacing` and `dt` above 0 (a `dt` of 0 is a hold in `RateLimiter.step`, `step_bounds` and
`stop_speed`). An index must name an item that exists, and a link joint is -1
(fixed) or more. A pose must be a rigid transform. A side offset and an allowance
keep their sign. A joint limit may be infinite: then that side has no limit. The reach `window` may be infinite too,
`max_iterations` is 1 or more, and `rotation_weight`, `standoff` and `approach_rate` are above 0. The core raises
`ValueError` (C++: `std::invalid_argument`) that names the input; the tables raise a pydantic `ValidationError`.

## C++ API

`#include "shared_kinematics/shared_kinematics.hpp"`. The CMake target is `shared_kinematics::shared_kinematics`. The
wheel holds the headers too, in `shared_kinematics/include`.

```cpp
shared_kinematics::Chain chain(std::vector<Link> links);
shared_kinematics::ArmModel model{chain, bodies, self_collision, T_rig_base};
shared_kinematics::Guard guard(model, planes, GuardParams{});
ClipResult clip(const VectorXd& q_from, const VectorXd& q_to, const std::vector<OtherBody>& others = {}) const;
ScaleResult speed_scale(const VectorXd& q, const VectorXd& dq_step, double dt,
                        const std::vector<OtherBody>& others = {}) const;
SideStep slide_step(const VectorXd& sent, const VectorXd& read, const VectorXd& next, double dt,
                    const std::vector<OtherBody>& others = {}, const Opening& opening = {},
                    const StepBounds* bounds = nullptr) const;
Distances distances(const VectorXd& q, const std::vector<OtherBody>& others = {}) const;
// The values of distances() in its order (pairs, planes, others), with no gradient.
std::vector<double> check_values(const VectorXd& q, const std::vector<OtherBody>& others = {}) const;
OtherBody swept_capsules(const VectorXd& q_from, const VectorXd& q_to) const;
OtherBody capsules_at(const VectorXd& q) const;
double self_pair_limit(int pair) const;
const VectorXd& joint_lower() const;  // the joint range of clip: joint_limit_margin inside the chain limits
const VectorXd& joint_upper() const;

// distances, check_values, speed_scale and slide_step in a Guard::Scratch and into outputs that the caller keeps. After
// the first call with a guard, a call with that guard takes no heap memory; the first slide_step sizes storage of its
// own. A Scratch that moves to a guard with another joint count takes heap memory again on that call. One Scratch serves
// one call at a time; the Guard keeps no work storage, so one Guard serves many threads. JointsRef is
// Eigen::Ref<const VectorXd>: it reads a VectorXd, a fixed-size vector or a map with no copy.
void distances(const JointsRef& q, Guard::Scratch& scratch, Distances& out,
               const std::vector<OtherBody>& others = {}) const;
// A plane distance of `below` or more may be that of the capsule, a lower bound of the hull distance.
void check_values(const JointsRef& q, Guard::Scratch& scratch, std::vector<double>& out,
                  const std::vector<OtherBody>& others = {}, const Opening& opening = {},
                  double below = infinity) const;
// ScaleBound: s, and slowest: a Slowest (kind kSide or kOther, and its index), none when s is 1. name_of(slowest)
// gives the name that ScaleResult holds.
ScaleBound speed_scale(const JointsRef& q, const JointsRef& dq_step, double dt, Guard::Scratch& scratch,
                       const std::vector<OtherBody>& others = {}) const;
void slide_step(const JointsRef& sent, const JointsRef& read, const JointsRef& next, double dt, Guard::Scratch& scratch,
                SideStep& out, const std::vector<OtherBody>& others = {}, const Opening& opening = {},
                const StepBounds* bounds = nullptr) const;

// RateCaps: max_speed, max_accel, max_dt, brake (a RangeBrake{accel, offset}, or none). RateLimits and TrackParams hold
// one as `caps`.
shared_kinematics::RateLimiter limiter(RateLimits{RateCaps{max_speed, max_accel, max_dt, brake}, lower, upper});
RateStep step(const VectorXd& q, const VectorXd& dq, const VectorXd& goal, double dt) const;
StepBounds step_bounds(const VectorXd& q, const VectorXd& dq, double dt) const;  // least, most
VectorXd goal_within_range(const VectorXd& q, const VectorXd& goal) const;  // the goal in range_from(q, goal range)
// step and goal_within_range into caller storage, for a control loop: after the first call with this joint count,
// no heap memory. RateStep(n) holds n joints, so that also the first call takes none. `out` must not share memory
// with q, dq or goal; step_into refuses a RateStep that does.
void step_into(const JointsRef& q, const JointsRef& dq, const JointsRef& goal, double dt, RateStep& out) const;
double step_scale(const JointsRef& q, const JointsRef& dq_step, double dt) const;  // no heap memory
void goal_within_range_into(const JointsRef& q, const JointsRef& goal, Ref<VectorXd> out) const;
// The time until steps of dt s from q at dq toward goal rest; with rest_each_step, each step starts from rest.
double travel_time(const JointsRef& q, const JointsRef& dq, const JointsRef& goal, double dt, double most,
                   bool rest_each_step) const;
const VectorXd& goal_lower() const;  // the goal range: [lower + band, upper - band], band 0 with no brake
const VectorXd& goal_upper() const;
VectorXd within_stop(const VectorXd& move, const VectorXd& dq, double dt) const;
static double stop_speed(double distance, double dt, double accel, double offset = 0.0);  // rad/s
// The joint range from q, [min(lower, q), max(upper, q)], into caller storage of the length of q: the one rule of
// goal_within_range and of the joint range of Guard::clip and Guard::range_part. The form of one joint gives a
// JointRange{lowest, highest}.
void range_from(const JointsRef& q, const JointsRef& lower, const JointsRef& upper, Ref<VectorXd> lowest,
                Ref<VectorXd> highest);
JointRange range_from(double q, double lower, double upper);

// JointSpeedLimits: max_speed, brake, tolerance, lower, upper. EnvelopeCheck: within, worst_down, worst_up.
void speed_limits_at(const JointSpeedLimits& limits, const JointsRef& q, Eigen::Ref<VectorXd> down,
                     Eigen::Ref<VectorXd> up);
RateLimits within_share(RateLimits base, const JointSpeedLimits& limits, double share);
// curve(q, down, up) writes the maker's curve at q.
template <class Curve>
EnvelopeCheck envelope_within_curve(const RateLimits& limits, const Curve& curve, double share, int points);

// PressStep: q, on_line, press, contact. The form with PressScratch takes no heap memory when the
// counts of rows and joints are those of its last call.
PressStep cap_press(const MatrixXd& gradients, const MatrixXd& stiffness, const VectorXd& q, const VectorXd& ref,
                    const VectorXd& next, double cap);
void cap_press_into(const Ref<const MatrixXd>& gradients, const Ref<const MatrixXd>& stiffness, const JointsRef& q,
                    const JointsRef& ref, const JointsRef& next, double cap, PressScratch& scratch, PressStep& out);

// PressParams: zone, needs_reading_below, stop_share, yield_share, hold_share, release_share. One instance per arm.
shared_kinematics::PressLimit limit(stiffness, PressParams{});
const std::vector<PadPress>& read(const Guard& guard, const std::vector<PlaneDistance>& rows, const JointsRef& q,
                                  const JointsRef& ref, const Force& force,  // force(n) -> optional<double>, N
                                  const Opening& opening = {});  // of rows; yield and raised use it too
double most_speed(const PadPress& pad, double height, double cap, double touch_speed) const;  // m/s
std::optional<PadRise> yield(const Guard& guard, const JointsRef& end, double cap, Guard::Scratch& scratch);
const VectorXd& raised(const Guard& guard, const JointsRef& from, const PadRise& to, Guard::Scratch& scratch);

// RestRule: max_speed, readings, period, timeout. RestWait: at_rest, readings, slow, longest_run, last, lowest,
// highest. read() gives a VectorXd of joint speeds, now() a double, sleep(double) waits.
template <class Read, class Now, class Sleep>
RestWait wait_for_rest(const RestRule& rule, Read&& read, Now&& now, Sleep&& sleep);

shared_kinematics::JointStream stream(RateLimits{...}, rest_after);  // reset(q, now), step(goal, now), commit(q_sent)
StepBounds step_bounds(double now) const;  // least, most
double travel_time(const VectorXd& goal, double dt, double most = 600.0) const;  // RateLimiter::travel_time
void set_limits(RateLimits limits);  // the same joint count; the state stays

shared_kinematics::GuardedStream guarded(JointStream{...}, guard, StreamObstacles{check, approach_rate});
StreamTick tick(const VectorXd& goal, const VectorXd& q_read, double now, const std::vector<OtherBody>& others = {},
                GuardUse use = GuardUse::kEnforce);

shared_kinematics::ReachSolver solver(guard, tool_link, tool = Isometry3d::Identity(), ReachParams{});
// ReachResult: q, start, miss_m, miss_rad, bound_sides, self_bound
ReachResult solve(const Isometry3d& target, const VectorXd& q_ref, const Opening& opening = {}) const;
ReachResult solve(const Isometry3d& target, const VectorXd& q_ref, const ToolModel& model,
                  const Opening& opening = {}) const;
Isometry3d tool_pose(const VectorXd& q) const;
ToolState tool_state(const VectorXd& q) const;  // pose, jacobian: what a ToolModel returns

shared_kinematics::HoldCount count(sides);  // the names of the sides
void start_command();
void hold(const Result& result);  // a ReachResult or a ClipResult
void hold_at(std::string_view side);
void hold_at_self();
std::map<std::string, std::uint64_t> sides() const;
std::uint64_t self_pairs() const;

shared_kinematics::Tracker tracker(guard, tool_link, tool, TrackParams{RateCaps{...}});
void reset(const VectorXd& q_read);
TrackStep step(const PoseTarget& target, const VectorXd& q_read, double dt, const std::vector<OtherBody>& others = {});
TrackStep step(const JointTarget& target, const VectorXd& q_read, double dt, const std::vector<OtherBody>& others = {});
// TrackStep: q, dq, goal, miss_m, miss_rad, held, sides, others

shared_kinematics::ObstacleCheck check(chain, links, obstacles, T_world_base, ObstacleCheckParams{});
VectorXd clear_step(const VectorXd& sent, const VectorXd& measured, const VectorXd& step, double rate,
                    const VectorXd& low, const VectorXd& high, bool within_farthest);
double least_gap(const VectorXd& q);
```

The C++ side has no URDF parser. Python reads the URDF and builds the chain (`chain_from_urdf`).

## The arm model

- **Chain**: a tree of links with revolute joints, read from the URDF that the driver reports. A moving joint that
  the arm table does not name (for example a gripper finger) drops its links.
- **Arm table** (`python/shared_kinematics/arms/<arm>.json`): the joint names, the flange link, the capsules that hold
  the link meshes, and the self-collision model. `tools/fit_capsules.py` fits the capsules once, offline, from the
  collision meshes in `data/meshes`; a test checks that the capsules of each link cover its mesh. The self-collision
  model has its clearance, and optionally its own capsules and link pairs. With no capsules, it uses the arm
  capsules; with no pairs, it checks every link pair two or more joints apart.
- **FR3**: the self-collision model is the capsule set and the SRDF link pairs of franka_description, at 0.09 m, as
  positronic-franka 0.12.3 checks them, with its test for parallel axes (`parallel_test: franka32`). Every other
  self pair, an attachment pair too, tests parallel axes by their angle. The fitted capsules hold the link meshes for
  the box, the other bodies and the attachment pairs.
  `link0` is fixed to the mount and stays out of the plane checks. `link1` turns with joint 1, so the box bounds it.
- **Gripper table** (`grippers/<gripper>.json`): capsules in the flange axes that hold the gripper over its whole grip
  range. `robotiq_2f85`: one rigid capsule for the housing (to 110 mm from the flange), and on each side one capsule for
  the finger linkage, one for its knuckle (the far end of the linkage) and one for the finger. The finger bends against
  a desk, so it is a pad. The knuckle is a pad too: at a tilt it is almost as low as the fingertip, and a rigid knuckle
  would keep the fingers off a desk. The linkage is rigid at its hull, and keeps the margin of the housing. Its capsule
  reaches 42 mm past the hull, so without the hulls it is a pad (`role_without_hull`). The linkage capsule also holds
  the knuckle mesh, so the knuckle joins no self pair
  (`in_self_pairs: false`). Each part has a `hull`; the knuckle and finger hulls move on the arc of the fingers. At the
  opening of the gripper, the lowest hull corner is at the mesh for a tilt of up to 45 degrees, and at most 11 mm below
  it for each tilt up to 90 degrees. `linear_4310` (the YAM gripper): one
  rigid capsule for the housing and one pad capsule per finger over the whole slide. Each part also has a `hull`
  (`tools/fit_capsules.py` finds it from the same meshes): the housing mesh, and each finger mesh closed. The
  `hull_offsets` of a finger move it along its slide: 0 closed, and 47.5 mm at opening 1. `wxai_v0_follower` (the Trossen
  WidowX AI gripper): one rigid capsule for the housing with both carriages, one for the RealSense D405 mount, one for
  the D405 (the collision box of the URDF), and one pad capsule per finger over the whole slide. Each part has a
  `hull` at its mesh, and a finger hull moves 44 mm along its slide. The hulls of these two grippers leave out each
  corner that lies less than 0.05 mm past the others. `GripperTable.without_hulls()` gives the capsules alone, without
  the knuckles. `gripper_table(name)` gives the hulls of `linear_4310`, and the capsules alone of the other two.
  `gripper_table(name, hulls=True)` gives the hulls: use them only with a box that was measured with them, because at a
  side that was measured with the capsules the fingers go past the surface. The gripper capsules
  join the plane checks. With `gripper_self_pairs=True`, they also join the self pairs as the group `gripper`, as an
  attachment does. A gripper table with `self_capsules` gives those in their place. The `linear_4310` has eight, which
  are closer to its mesh: two for the housing, and three for each finger over the whole slide. The group pairs against
  the groups in `gripper_pairs` of the arm table, or else each link two or more joints from the flange. These pairs keep
  `GuardParams.gripper_clearance` (0.01 m); an attachment pair keeps the clearance of the attachment, and the other
  self pairs keep the clearance of the arm table. The default is off, so the self pairs stay those of the arm table and
  its attachments. A rig turns it on in its config.
- **YAM**: the capsules hold the i2rt meshes of `data/meshes/yam`. The self pairs are the link pairs that keep more
  than the clearance (0.01 m) at the park pose (all joints 0) and at the start pose. The other pairs overlap there in
  the capsule model, so a check of them would stop the park. The gripper pairs with `base`, `link1`, `link2` and
  `link3`; it overlaps `link4` in each pose.
- **WidowX AI** (`wxai`): the capsules hold the Trossen meshes of `data/meshes/wxai`. The self pairs are the link
  pairs that keep more than the clearance (0.01 m) at the rest pose (all joints 0, the arm folded) and at the home
  pose (`0, 1.571, 1.178, 0, 0, 0`): `base_link` with `link_3`, `link_4` and `link_5`. The gripper pairs with
  `base_link`, `link_1`, `link_2` and `link_3`; it overlaps `link_4` in each pose.
- **Attachments**: rigid parts such as wrist cameras, one entry per mount type. Each joins the plane checks, and the
  self pairs with each link and each earlier attachment two or more joints away (or the groups in `pairs_with`).
  These pairs keep `self_clearance` of the attachment from the arm capsules of each link, which hold the link mesh.
  They do not use the self-collision capsules of the arm table: on the FR3 these are thin cores, and the link5 mesh
  lies up to 101 mm outside them. With no `self_clearance`, they keep the clearance of the arm table, so an attachment
  with no measured clearance stays strict. A pair of two attachments keeps the larger clearance.

## Build and test

```bash
uv venv && uv pip install . pytest pytest-xdist trimesh scipy
.venv/bin/python -m pytest -n 4 python
```

The build finds Eigen 3.3 or later as a CMake package, or at `EIGEN3_INCLUDE_DIR`; else it fetches Eigen 3.4.0.

A release builds wheels for CPython 3.11 to 3.13 on Linux (x86-64 and aarch64, manylinux_2_28) and on macOS 11 or
later (arm64 and x86-64). Another platform builds the module from the sdist, with a C++17 compiler.

C++ tests and the timing run:

```bash
g++ -std=c++17 -O2 -Wall -Wextra -Werror -I include -I tests -isystem /usr/include/eigen3 tests/test_guard.cpp -o test_guard
./test_guard
g++ -std=c++17 -O2 -Wall -Wextra -Werror -I include -I tests -isystem /usr/include/eigen3 tests/test_hull_offsets.cpp \
  -o test_hull_offsets
./test_hull_offsets
g++ -std=c++17 -O2 -Wall -Wextra -Werror -I include -I tests -isystem /usr/include/eigen3 tests/test_nearest_step.cpp \
  -o test_nearest_step
./test_nearest_step
g++ -std=c++17 -O2 -Wall -Wextra -Werror -I include -I tests -isystem /usr/include/eigen3 tests/test_slide_step.cpp \
  -o test_slide_step
./test_slide_step
g++ -std=c++17 -O2 -Wall -Wextra -Werror -I include -I tests -isystem /usr/include/eigen3 tests/test_reach.cpp -o test_reach
./test_reach
g++ -std=c++17 -O2 -DNDEBUG -I include -I tests -isystem /usr/include/eigen3 tests/bench_guard.cpp -o bench_guard
./bench_guard
g++ -std=c++17 -O2 -Wall -Wextra -Werror -I include -I tests -isystem /usr/include/eigen3 tests/test_rate_limiter.cpp \
  -o test_rate_limiter
./test_rate_limiter
g++ -std=c++17 -O2 -Wall -Wextra -Werror -I include -I tests -isystem /usr/include/eigen3 tests/test_hold_count.cpp \
  -o test_hold_count
./test_hold_count
g++ -std=c++17 -O2 -Wall -Wextra -Werror -I include -I tests -isystem /usr/include/eigen3 tests/test_joint_stream.cpp \
  -o test_joint_stream
./test_joint_stream
g++ -std=c++17 -O2 -DNDEBUG -I include -I tests -isystem /usr/include/eigen3 tests/bench_reach.cpp -o bench_reach
./bench_reach
g++ -std=c++17 -O2 -Wall -Wextra -Werror -I include -I tests -isystem /usr/include/eigen3 tests/test_tracker.cpp -o test_tracker
./test_tracker
g++ -std=c++17 -O2 -DNDEBUG -I include -I tests -isystem /usr/include/eigen3 tests/bench_tracker.cpp -o bench_tracker
./bench_tracker
g++ -std=c++17 -O2 -Wall -Wextra -Werror -I include -I tests -isystem /usr/include/eigen3 tests/test_obstacle_check.cpp \
  -o test_obstacle_check
./test_obstacle_check
g++ -std=c++17 -O2 -Wall -Wextra -Werror -I include -I tests -isystem /usr/include/eigen3 tests/test_speed_limits.cpp \
  -o test_speed_limits
./test_speed_limits
g++ -std=c++17 -O2 -Wall -Wextra -Werror -I include -I tests -isystem /usr/include/eigen3 tests/test_press_cap.cpp -o test_press_cap
./test_press_cap
.github/scripts/fetch-libfranka-header.sh  # franka/rate_limiting.h of libfranka 0.15.3
g++ -std=c++17 -O2 -Wall -Wextra -Werror -I include -I tests -isystem /usr/include/eigen3 -isystem libfranka/include \
  tests/test_fr3_brake.cpp -o test_fr3_brake
./test_fr3_brake
```

`tests/fr3_speed_limits.hpp` holds the FR3 curve of the arm table for the C++ tests. After a change of the table, run
`.venv/bin/python tests/gen_fr3_speed_limits.py` (it reads the table with the installed module); a Python test fails
while the header differs.

### Parity

`tests/reference/positronic_franka_32.hpp` is a copy of the FR3 walk of positronic-franka 0.12.3. The C++ tests
compare `clip` to it on synthetic moves, with an empty box. `SK_PARITY_TRIPLES` names an optional file of recorded
walks: one line per walk, a label, then `from[7] to[7] result[7]`. The C++ and the Python tests then compare `clip`
to each recorded result.

`tests/rate_cases.txt` holds rate limiter steps with the result of the C++ core. The C++ test and the Python test
compare the result of each step to it. After a change to the limiter, write the file again and review its diff:

```bash
g++ -std=c++17 -O2 -I include -I tests -isystem /usr/include/eigen3 tests/make_rate_cases.cpp -o make_rate_cases
./make_rate_cases tests/rate_cases.txt
```

`data/yam_obstacle_cases.npz` holds the YAM model, points and obstacles of the positronic YAM driver, and recorded
calls of its numpy obstacle check with the step of each. The Python test compares `ObstacleCheck.clear_step` to each
step, to 1e-9 rad. `tools/yam_obstacle_cases.py` writes the file again from a positronic checkout.

`tests/reference/positronic_franka_0_12_7_ik.hpp` is a copy of the live-command IK of positronic-franka 0.12.7.
The C++ tests compare `ReachSolver`, with the clip, to it on a seeded FR3 corpus; `tests/test_reach.cpp` states the
tolerances and why.

### Fuzzing

`tests/fuzz/fuzz_clip.cpp` is a libFuzzer target on `Guard::clip` for the FR3. Two oracles check each result: O1
checks it with no geometry, and O2 walks the committed move with its own FK and its own arm model. O2 does not read
the arm model of the guard. It reads the self capsules, the self pairs and the FK from franka_description
(`data/franka_description`, written by `tools/franka_description_fr3.py`), and the self clearance and the test
gripper from a hand-checked table in `tests/fuzz/oracle.hpp`. O2 checks every pair of parts two or more joints apart
on its own: a pair that the SRDF does not skip keeps 0.09 m, a pair with the gripper keeps `gripper_clearance`, and a
skipped pair keeps 0 from a start inside the joint limits. The target runs the test model with the gripper self pairs on, as a rig runs it. For a second arm, O2 places that arm with its own FK
along its move, at most 1 mm of travel apart, and checks that one capsule of `swept_capsules` holds each body at each
sample. It skips a sample only where a bound on the travel shows that each body stays in the capsule that held it. The input picks one of four parameter sets, and can set `joint_limit_margin`, `gripper_clearance`,
`approach_gain` and `touch_speed` on top, valid or not. The check P1 asks the guard to take each valid set and to
refuse each other one with `std::invalid_argument`. The PR job runs the target for 90 s. A local build needs clang:

```bash
clang++ -std=c++17 -O1 -g -fsanitize=fuzzer,address,undefined -I include -I tests -isystem /usr/include/eigen3 \
  -DSK_FUZZ_URDF="\"$PWD/data/fr3.urdf\"" tests/fuzz/fuzz_clip.cpp -o fuzz_clip
clang++ -std=c++17 -O2 -I include -I tests -isystem /usr/include/eigen3 tests/fuzz/make_seeds.cpp -o make_seeds
mkdir -p corpus seeds && ./make_seeds seeds && ./fuzz_clip -max_len=2048 corpus tests/fuzz/corpus/clip seeds
```

A second target, `tests/fuzz/fuzz_scale.cpp`, calls `speed_scale`, `distances` and `capsules_at` on the scenes of
the same input codec. `tests/fuzz/scale_oracle.hpp` checks the properties that this README states for them:

- S1-S3: the factor is in [0, 1]; `slowest` is set exactly when the factor is below 1, and names a side or
  `other:<k>`.
- S4: half the step gives min(1, 2 × factor). S5: a zero step gives 1.
- S6: a part past a side that moves further out gets the factor 0.
- D1-D4: each distance is finite, and equals the distance of the capsules that `capsules_at` gives (the scenes have no
  hull): to each side, with
  the floor `-allowance`, within each self pair, and to each other body.
- C1: `capsules_at` gives one capsule per body, with its radius and its length.

`tests/test_fuzz_scale.cpp` checks that each property finds a result that breaks it.

Each fuzz run starts from three sets of inputs:

- the seeds that `tests/fuzz/make_seeds.cpp` writes, for both targets;
- the committed corpus `tests/fuzz/corpus/<target>`, a small set of found inputs that keeps the coverage of a long
  run;
- the cached corpus `<target>-corpus-*`, which a run on `main` saves and which grows from run to run.

The ASan job of a PR loads each start input before it fuzzes, so it starts from the seeds and 50 inputs of the two
corpora at random.

The C++ job replays the committed corpus of each target, so a change to the core that breaks a found input fails the
PR.

To refresh the committed corpus, keep the least set of inputs that gives the same coverage. Use a build with no
sanitizer: `-timeout=5` then drops an input that runs longer than 5 s, so the PR replay stays short. The seeds go into
the new set first and come out after, because `make_seeds` writes them on each run.

```bash
clang++ -std=c++17 -O2 -g -fsanitize=fuzzer -I include -I tests -isystem /usr/include/eigen3 \
  -DSK_FUZZ_URDF="\"$PWD/data/fr3.urdf\"" tests/fuzz/fuzz_clip.cpp -o fuzz_clip_plain
mkdir -p minimal && cp seeds/* minimal/
./fuzz_clip_plain -set_cover_merge=1 -max_len=2048 -timeout=5 minimal corpus tests/fuzz/corpus/clip
(cd seeds && rm -f $(printf '../minimal/%s ' *))
rm -r tests/fuzz/corpus/clip && mv minimal tests/fuzz/corpus/clip
```

For the scale target, use `fuzz_scale.cpp` and `tests/fuzz/corpus/scale`. A change to the input codec in
`tests/fuzz/clip_case.hpp` gives each saved input another meaning: after such a change, refresh both committed corpora
from a new run.

With g++, build `fuzz_clip.cpp` with `tests/fuzz/replay_main.cpp` to replay saved inputs.

The nightly workflow `.github/workflows/fuzz-nightly.yaml` runs each target for one hour in two jobs: under ASan and
UBSan, and with no sanitizer at -O2, which runs more inputs per second. A merge job per target joins the corpora of
its two jobs and saves the result as the next cached corpus `<target>-corpus-*`. It uploads a set-cover corpus to commit and a coverage
report of the core. A crash, a leak, a timeout or an out-of-memory input fails the run and is uploaded. To start a run
by hand: `gh workflow run fuzz-nightly.yaml -f minutes=60`.
