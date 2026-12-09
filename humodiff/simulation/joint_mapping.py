import mujoco
import numpy as np

from humodiff.data.loader import load_config


class JointMapping:

    def __init__(self, model):

        self.model = model

        config = load_config()
        self.joint_names = config["joint_names"]

        free_joints = np.flatnonzero(model.jnt_type == mujoco.mjtJoint.mjJNT_FREE)

        if len(free_joints) != 1:
            raise ValueError("Expected exactly one floating base")

        self.root_id = int(free_joints[0])

        self.root_address = int(model.jnt_qposadr[self.root_id])

        self.joint_ids = []
        self.qpos_addresses = []

        for name in self.joint_names:

            joint_id = mujoco.mj_name2id(
                model,
                mujoco.mjtObj.mjOBJ_JOINT,
                name,
            )

            if joint_id == -1:
                raise ValueError(f"Missing joint: {name}")

            if model.jnt_type[joint_id] != mujoco.mjtJoint.mjJNT_HINGE:
                raise ValueError(f"Not a hinge joint: {name}")

            address = model.jnt_qposadr[joint_id]

            self.joint_ids.append(joint_id)
            self.qpos_addresses.append(address)

        self.joint_ids = np.array(self.joint_ids, dtype=int)

        self.qpos_addresses = np.array(self.qpos_addresses, dtype=int)

        if len(set(self.qpos_addresses)) != 29:
            raise ValueError("Invalid joint mapping")

    def frame_to_qpos(self, frame):

        frame = np.asarray(frame, dtype=np.float64)

        if frame.shape != (36,):
            raise ValueError("Expected 36 features")

        if not np.isfinite(frame).all():
            raise ValueError("Non-finite motion frame")

        qpos = self.model.qpos0.copy()

        root = self.root_address

        # Root position
        qpos[root : root + 3] = frame[:3]

        # Quaternion: XYZW -> WXYZ
        quat = frame[[6, 3, 4, 5]]

        norm = np.linalg.norm(quat)

        if norm < 1e-8:
            raise ValueError("Invalid quaternion")

        qpos[root + 3 : root + 7] = quat / norm

        # Map 29 articulated joints
        qpos[self.qpos_addresses] = frame[7:]

        return qpos
