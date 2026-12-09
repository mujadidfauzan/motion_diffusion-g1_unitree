import numpy as np

from humodiff.simulation.joint_mapping import JointMapping
from humodiff.simulation.robot import load_robot


def main():

    model, data = load_robot()
    mapping = JointMapping(model)

    print("\n=== ROBOT INFORMATION ===")

    print(f"nq        : {model.nq}")
    print(f"nv        : {model.nv}")
    print(f"nu        : {model.nu}")
    print(f"Joints    : {model.njnt}")
    print(f"Bodies    : {model.nbody}")
    print(f"Timestep  : {model.opt.timestep}")
    print(f"Root addr : {mapping.root_address}")

    print("\n=== JOINT MAPPING ===")

    for i, name in enumerate(mapping.joint_names):

        joint_id = mapping.joint_ids[i]
        address = mapping.qpos_addresses[i]

        lower, upper = np.rad2deg(model.jnt_range[joint_id])

        print(
            f"{name:28s} | "
            f"CSV: {i + 7:2d} | "
            f"ID: {joint_id:2d} | "
            f"qpos: {address:2d} | "
            f"Range: [{lower:7.2f}, {upper:7.2f}]"
        )

    assert model.nq == 36
    assert model.nv == 35
    assert model.nu == 29
    assert model.njnt == 30

    print("\n[PASS] Robot configuration validated")


if __name__ == "__main__":
    main()
