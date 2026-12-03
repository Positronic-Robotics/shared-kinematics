"""Write the FR3 self-collision files of franka_description that the clip fuzz oracle O2 reads.

O2 takes its arm model from these files, not from the core. Run it again when franka_description changes, then
review and commit the two files and the commit in data/franka_description/NOTICE:

    git clone https://github.com/frankaemika/franka_description /tmp/franka_description
    uv run --with xacro python tools/franka_description_fr3.py /tmp/franka_description

- `fr3_sc.urdf`: the macro `franka_arm` of `robots/common/franka_arm.xacro` with `with_sc` and a `safety_distance`
  of 0. Each `<link>_sc` link holds the self-collision capsules of its link, as a cylinder and two end spheres, at
  their own radius. (`robots/fr3/fr3.urdf.xacro` adds 0.03 m to each radius.)
- `fr3.srdf`: `robots/fr3/fr3.srdf.xacro` with no hand. Its `disable_collisions` rows name the link pairs that the
  self-collision check skips.
"""

import argparse
import shutil
import subprocess
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / 'data' / 'franka_description'
PACKAGE = 'franka_description'

ARM = """<?xml version="1.0"?>
<robot xmlns:xacro="http://www.ros.org/wiki/xacro" name="fr3">
  <xacro:include filename="$(find franka_description)/robots/common/utils.xacro"/>
  <xacro:include filename="$(find franka_description)/robots/common/franka_arm.xacro"/>
  <xacro:franka_arm robot_type="fr3" no_prefix="true" with_sc="true" safety_distance="0"/>
</robot>
"""


def xacro(work: Path, source: str, *args: str) -> str:
    """The xacro output of `source`, a path in `work`, with `$(find franka_description)` read as `work`."""
    out = subprocess.run(['xacro', source, *args], cwd=work, check=True, capture_output=True, text=True).stdout
    return out.replace(str(work), f'$(find {PACKAGE})')


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument('checkout', type=Path, help='a clone of github.com/frankaemika/franka_description')
    checkout = parser.parse_args().checkout.resolve()
    commit = subprocess.run(
        ['git', 'rev-parse', 'HEAD'], cwd=checkout, check=True, capture_output=True, text=True
    ).stdout.strip()
    with tempfile.TemporaryDirectory() as tmp:
        work = Path(tmp)
        shutil.copytree(checkout / 'robots', work / 'robots')
        shutil.copytree(checkout / 'end_effectors', work / 'end_effectors')
        # xacro finds a package through ROS; here the package root is the work directory.
        for path in work.rglob('*.xacro'):
            path.write_text(path.read_text().replace(f'$(find {PACKAGE})', str(work)))
        (work / 'fr3_sc.urdf.xacro').write_text(ARM.replace(f'$(find {PACKAGE})', str(work)))
        urdf = xacro(work, 'fr3_sc.urdf.xacro')
        srdf = xacro(work, 'robots/fr3/fr3.srdf.xacro', 'hand:=false', 'no_prefix:=true')
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / 'fr3_sc.urdf').write_text(urdf)
    (OUT / 'fr3.srdf').write_text(srdf)
    print(f'franka_description {commit}')


if __name__ == '__main__':
    main()
