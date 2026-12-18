"""Writes tests/fr3_speed_limits.hpp from the joint_speed section of the fr3 arm table.

Run: python tests/gen_fr3_speed_limits.py. test_tables.py fails when the committed header differs from this output.
"""

import json
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
TABLE = ROOT / 'python' / 'shared_kinematics' / 'arms' / 'fr3.json'
HEADER = ROOT / 'tests' / 'fr3_speed_limits.hpp'


def header(joint_speed: dict) -> str:
    """The C++ header that gives the FR3 JointSpeedLimits of `joint_speed`, a table section."""

    def column(name: str) -> str:
        values = ', '.join(repr(float(j[name])) for j in joint_speed['joints'])
        return f'(Eigen::VectorXd({len(joint_speed["joints"])}) << {values}).finished()'

    return f"""// Written by tests/gen_fr3_speed_limits.py from python/shared_kinematics/arms/fr3.json. Do not edit.
#pragma once

#include <Eigen/Core>

#include "shared_kinematics/speed_limits.hpp"

// {joint_speed['source']}
inline shared_kinematics::JointSpeedLimits fr3_speed_limits() {{
  return {{{column('max_speed')},
          {{{column('accel')},
           {column('offset')}}},
          {float(joint_speed['tolerance'])!r},
          {column('lower')},
          {column('upper')}}};
}}
"""


def main() -> None:
    HEADER.write_text(header(json.loads(TABLE.read_text())['joint_speed']))


if __name__ == '__main__':
    main()
