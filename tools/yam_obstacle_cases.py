"""Write data/yam_obstacle_cases.npz: the YAM model, points and obstacles of the positronic YAM driver, and calls of its
obstacle check with the step that its numpy check gives for each. The tests of ObstacleCheck read it.

Run it again when the YAM model, its points or the numpy check of positronic changes, then review and commit the file:

    uv run --project <positronic> --extra yam python tools/yam_obstacle_cases.py <positronic> <calls.npz>

`<calls.npz>` holds the inputs of recorded calls of `_Arm._kept_clear` of the positronic YAM driver: `sent`,
`measured`, `step` (calls x 6), `since` and `cap_elapsed` (s, NaN for a call with no acceleration cap), `cap_speed`
(calls x 6), `base` (the translation of the arm base, calls x 3), `lower`, `upper` (calls x 6) and `accel` (rad/s^2).
"""

import argparse
import sys
from pathlib import Path

import numpy as np

OUT = Path(__file__).resolve().parents[1] / 'data' / 'yam_obstacle_cases.npz'
CHANGED, KEPT, EARLY, POSES = 400, 150, 50, 200  # calls of each kind, and poses of the least gap


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument('positronic', type=Path)
    ap.add_argument('calls', type=Path)
    args = ap.parse_args()
    sys.path.insert(0, str(args.positronic))
    import mujoco as mj  # noqa: PLC0415
    import positronic.cfg.hardware.roboarm as roboarm_cfg  # noqa: PLC0415
    from positronic import geom  # noqa: PLC0415
    from positronic.drivers.roboarm.obstacles import box_distances  # noqa: PLC0415
    from positronic.drivers.roboarm.yam import driver as yam  # noqa: PLC0415
    from positronic.drivers.roboarm.yam.kinematics import YamKinematics  # noqa: PLC0415

    kin = YamKinematics()
    m = kin._model
    obstacles = roboarm_cfg.yambox_obstacles.instantiate()
    arm_joint = {m.joint(name).id: i for i, name in enumerate(yam.YAM_JOINT_NAMES)}
    origin, joint, axis = np.tile(np.eye(4), (m.nbody, 1, 1)), np.full(m.nbody, -1), np.zeros((m.nbody, 3))
    for b in range(m.nbody):
        mj.mju_quat2Mat(rotation := np.empty(9), m.body_quat[b])
        origin[b, :3, :3], origin[b, :3, 3] = rotation.reshape(3, 3), m.body_pos[b]
    for j in range(m.njnt):
        b = m.jnt_bodyid[j]
        assert not np.any(m.jnt_pos[j]), 'each joint is at the origin of its body'
        if j in arm_joint:
            joint[b], axis[b] = arm_joint[j], m.jnt_axis[j]
        else:  # a finger: its slide joint stands open
            origin[b, :3, 3] += origin[b, :3, :3] @ m.jnt_axis[j] * kin._open_fingers[m.jnt_qposadr[j]]
    shapes = kin.clear_shapes
    model = {
        'link_parent': np.array(m.body_parentid) - (np.arange(m.nbody) == 0),
        'link_origin': origin,
        'link_joint': joint,
        'link_axis': axis,
        'point_link': np.array(kin._clear_body_ids),
        'first': np.cumsum([0] + [len(s.points) for s in shapes]),
        'points': np.concatenate([s.points for s in shapes]),
        'cover': np.concatenate([s.cover_m for s in shapes]),
        'clearance': np.array([
            obstacles.fingertip_clearance_m if s.fingertip else obstacles.link_clearance_m for s in shapes
        ]),
        'lower': np.array([b.lower for b in obstacles.boxes], float),
        'upper': np.array([b.upper for b in obstacles.boxes], float),
    }

    r = dict(np.load(args.calls))
    bases = np.unique(r['base'], axis=0)

    class Stream:
        max_joint_accel_rad_s2 = float(r['accel'][0])

    def arm_at(base: np.ndarray) -> yam._Arm:
        arm = object.__new__(yam._Arm)
        arm._kin, arm._obstacles, arm._stream = kin, obstacles, Stream()
        arm._base_pose = geom.Transform3D(base)
        arm.__dict__['_joint_range'] = (r['lower'][0].copy(), r['upper'][0].copy())
        arm._scene = yam._Scene(kin, obstacles, arm._base_pose)
        return arm

    arms = [arm_at(b) for b in bases]
    rng = np.random.default_rng(0)
    rows = []
    for i in range(len(r['sent'])):
        arm = arms[int(np.flatnonzero(np.all(bases == r['base'][i], axis=1))[0])]
        capped = not np.isnan(r['cap_elapsed'][i])
        cap = yam._Cap(r['cap_speed'][i].copy(), float(r['cap_elapsed'][i])) if capped else None
        since = float(r['since'][i])
        arm._measured_joints = r['measured'][i].copy()
        arm._since_sent = lambda since=since: since
        sent, step = r['sent'][i].copy(), r['step'][i].copy()
        rate = obstacles.approach_rate_per_s * (cap.elapsed if capped else since)
        low, high = arm._step_range(sent, step, cap)
        gaps = yam._Gaps(arm._scene, sent, arm._measured_joints)
        early = yam._Arm._spheres_keep_clear(gaps.least, rate, step)
        out = arm._kept_clear(sent, step, cap)
        rows.append((arms.index(arm), sent, arm._measured_joints, step, rate, low, high, not capped, out, early))
    kinds = {
        'changed': [i for i, row in enumerate(rows) if np.any(row[8] != row[3])],
        'kept': [i for i, row in enumerate(rows) if np.all(row[8] == row[3]) and not row[9]],
        'early': [i for i, row in enumerate(rows) if row[9]],
    }
    print({k: len(v) for k, v in kinds.items()})
    picked = np.sort(
        np.concatenate([
            rng.choice(kinds['changed'], CHANGED, replace=False),
            rng.choice(kinds['kept'], KEPT, replace=False),
            rng.choice(kinds['early'], EARLY, replace=False),
        ])
    )
    calls = {
        name: np.array([rows[i][f] for i in picked])
        for f, name in enumerate(['arm', 'sent', 'measured', 'step', 'rate', 'low', 'high', 'within_farthest', 'out'])
    }

    # The least gap of each point at a pose, over every point and obstacle
    pose_rows = rng.choice(len(rows), POSES, replace=False)
    pose_arm = np.array([rows[i][0] for i in pose_rows])
    poses = np.array([rows[i][1] for i in pose_rows])
    least = []
    for a, q in zip(pose_arm, poses, strict=True):
        scene = arms[a]._scene
        frames = kin.clear_bodies(q)
        rotations = scene.rotation @ frames.rotations
        origins = frames.origins @ scene.rotation.T + scene.shift
        body = np.repeat(np.arange(len(shapes)), np.diff(model['first']))
        world = np.einsum('nij,nj->ni', rotations[body], model['points']) + origins[body]
        distance = box_distances(world[:, None, :], model['lower'], model['upper'])[0]
        least.append(float(np.min(distance - (model['cover'] + model['clearance'][body])[:, None])))
    base_pose = np.tile(np.eye(4), (len(bases), 1, 1))
    base_pose[:, :3, 3] = bases
    np.savez_compressed(
        OUT, **model, base_pose=base_pose, **calls, pose_arm=pose_arm, pose_q=poses, pose_least_gap=np.array(least)
    )
    print('wrote', OUT, OUT.stat().st_size, 'bytes')


if __name__ == '__main__':
    main()
