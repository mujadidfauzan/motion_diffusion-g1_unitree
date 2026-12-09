import time

import mujoco
import mujoco.viewer
import numpy as np

from humodiff.data.quaternion import ensure_continuity
from humodiff.simulation.joint_mapping import JointMapping
from humodiff.simulation.robot import load_robot


class MotionPlayer:

    def __init__(self, motion, fps=30):

        self.model, self.data = load_robot()
        self.mapping = JointMapping(self.model)

        self.motion = motion.copy()
        self.fps = fps
        self.num_frames = len(motion)

        self.motion[:, 3:7] = ensure_continuity(self.motion[:, 3:7])

        self.qpos_sequence = np.stack(
            [self.mapping.frame_to_qpos(frame) for frame in self.motion]
        )

    def set_frame(self, index):

        self.data.qpos[:] = self.qpos_sequence[index]
        self.data.qvel[:] = 0

        mujoco.mj_forward(self.model, self.data)

    def play(self, speed=1.0, loop=True, follow=True):

        if not np.isfinite(speed) or speed <= 0:
            raise ValueError("Speed must be positive and finite")

        self.set_frame(0)

        with mujoco.viewer.launch_passive(self.model, self.data) as viewer:

            root = self.mapping.root_address

            with viewer.lock():
                viewer.cam.lookat[:] = self.data.qpos[root : root + 3]
                viewer.cam.distance = 3.0
                viewer.cam.azimuth = 135
                viewer.cam.elevation = -15

            start_time = time.perf_counter()

            try:
                while viewer.is_running():

                    elapsed = time.perf_counter() - start_time

                    index = int(elapsed * self.fps * speed)

                    if loop:
                        index %= self.num_frames
                    elif index >= self.num_frames:
                        break

                    with viewer.lock():

                        self.set_frame(index)

                        if follow:
                            viewer.cam.lookat[:] = self.data.qpos[root : root + 3]

                    viewer.sync()

                    time.sleep(1 / 60)

            except KeyboardInterrupt:
                pass

        print("Playback finished.")
