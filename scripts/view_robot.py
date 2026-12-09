import argparse
import time

import mujoco
import mujoco.viewer

from humodiff.data.loader import (
    ROOT,
    load_config,
    load_motion,
)
from humodiff.simulation.joint_mapping import JointMapping
from humodiff.simulation.robot import load_robot


def main():

    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--file",
        default="dance1_subject1.csv",
    )

    parser.add_argument(
        "--frame",
        type=int,
        default=0,
    )

    args = parser.parse_args()

    config = load_config()

    path = ROOT / config["path"] / args.file

    motion = load_motion(path)

    if not 0 <= args.frame < len(motion):
        raise ValueError("Frame index out of range")

    model, data = load_robot()

    mapping = JointMapping(model)

    data.qpos[:] = mapping.frame_to_qpos(motion[args.frame])

    data.qvel[:] = 0

    mujoco.mj_forward(model, data)

    print(f"Motion: {args.file}")
    print(f"Frame : {args.frame}")

    with mujoco.viewer.launch_passive(model, data) as viewer:

        with viewer.lock():
            viewer.cam.lookat[:] = data.qpos[:3]
            viewer.cam.distance = 2.5

        try:
            while viewer.is_running():

                viewer.sync()

                time.sleep(1 / 60)

        except KeyboardInterrupt:
            pass


if __name__ == "__main__":
    main()
