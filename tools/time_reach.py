"""Time ReachSolver.solve through the Python module on the YAM with a linear 4310 gripper, in a box.

uv run python tools/time_reach.py
"""

from functools import partial
from pathlib import Path

import numpy as np
import shared_kinematics as sk
from time_guard import report

ROOT = Path(__file__).resolve().parents[1]
HOME = np.array([0.0, 1.0, 1.0, 0.0, 0.0, 0.0])
BOX = sk.Box(
    sides=[
        sk.Side(name='desk', kind='surface', n=(0, 0, 1), d=0.0),
        sk.Side(name='front', kind='surface', n=(-1, 0, 0), d=0.6),
        sk.Side(name='left', kind='surface', n=(0, -1, 0), d=0.5),
        sk.Side(name='right', kind='surface', n=(0, 1, 0), d=0.5),
    ]
)


def main() -> None:
    model = sk.load_arm((ROOT / 'data' / 'yam.urdf').read_text(), sk.arm_table('yam'), sk.gripper_table('linear_4310'))
    flange = next(i for i, link in enumerate(model.chain.links) if link.name == 'link6')
    rng = np.random.default_rng(7)
    q_refs = HOME + rng.normal(0, 0.3, (2000, 6))
    for iterations in (60, 8):
        solver = sk.ReachSolver(sk.guard(model, BOX), flange, params=sk.ReachParams(max_iterations=iterations))
        ticks = [solver.tool_pose(q + rng.normal(0, 0.002, 6)) for q in q_refs]
        far = [solver.tool_pose(q + rng.normal(0, 0.5, 6)) for q in q_refs]
        out = [solver.tool_pose(q) for q in q_refs]
        for pose in out:
            pose[:3, 3] += rng.normal(0, 1.0, 3)
        for what, targets in (('tick target', ticks), ('joints 0.5 rad away', far), ('target about 1 m away', out)):
            report(
                f'{iterations} steps, {what}',
                [partial(solver.solve, t, q) for t, q in zip(targets, q_refs, strict=True)],
            )


if __name__ == '__main__':
    main()
