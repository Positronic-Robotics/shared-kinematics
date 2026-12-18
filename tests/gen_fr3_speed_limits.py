"""Writes tests/fr3_speed_limits.hpp from the joint_speed section of the fr3 arm table.

Run: python tests/gen_fr3_speed_limits.py. test_tables.py fails when the committed header differs from this output.
"""

import json
from pathlib import Path

from shared_kinematics.tables import ArmTable, JointSpeedTable

ROOT = Path(__file__).resolve().parent.parent
TABLE = ROOT / 'python' / 'shared_kinematics' / 'arms' / 'fr3.json'
HEADER = ROOT / 'tests' / 'fr3_speed_limits.hpp'


def fr3_joint_speed() -> JointSpeedTable:
    """The joint_speed section of the fr3 table in this checkout."""
    return ArmTable.model_validate(json.loads(TABLE.read_text())).joint_speed


def header(table: JointSpeedTable) -> str:
    """The C++ header that gives the FR3 JointSpeedLimits of `table`."""

    def column(values: list[float]) -> str:
        return f'(Eigen::VectorXd({len(values)}) << {", ".join(repr(float(v)) for v in values)}).finished()'

    joints = table.joints
    return f"""// Written by tests/gen_fr3_speed_limits.py from python/shared_kinematics/arms/fr3.json. Do not edit.
#pragma once

#include <Eigen/Core>

#include "shared_kinematics/speed_limits.hpp"

// {table.source}
inline shared_kinematics::JointSpeedLimits fr3_speed_limits() {{
  return {{{column([j.max_speed for j in joints])},
          {{{column([j.accel for j in joints])},
           {column([j.offset for j in joints])}}},
          {float(table.tolerance)!r},
          {column([j.lower for j in joints])},
          {column([j.upper for j in joints])}}};
}}
"""


def main() -> None:
    HEADER.write_text(header(fr3_joint_speed()))


if __name__ == '__main__':
    main()
