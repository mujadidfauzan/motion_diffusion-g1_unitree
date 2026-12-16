import threading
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
        self.fps = fps
        self.set_motion(motion)

    def set_motion(self, motion):
        self.motion = motion.copy()
        self.num_frames = len(motion)

        self.motion[:, 3:7] = ensure_continuity(self.motion[:, 3:7])

        self.qpos_sequence = np.stack(
            [self.mapping.frame_to_qpos(frame) for frame in self.motion]
        )

    def set_frame(self, index):

        self.data.qpos[:] = self.qpos_sequence[index]
        self.data.qvel[:] = 0

        mujoco.mj_forward(self.model, self.data)

    def play_in_viewer(self, viewer, speed=1.0, loop=False, follow=True):
        if not np.isfinite(speed) or speed <= 0:
            raise ValueError("Speed must be positive and finite")

        root = self.mapping.root_address
        start_time = time.perf_counter()
        frame_period = min(1 / 60, 1 / (self.fps * speed))
        index = 0
        while viewer.is_running():
            with viewer.lock():
                self.set_frame(index)
                if follow:
                    viewer.cam.lookat[:] = self.data.qpos[root : root + 3]
            viewer.sync()

            if not loop and index == self.num_frames - 1:
                end_time = start_time + self.num_frames / (self.fps * speed)
                while viewer.is_running():
                    remaining = end_time - time.perf_counter()
                    if remaining <= 0:
                        break
                    time.sleep(min(1 / 60, remaining))
                return
            time.sleep(frame_period)
            elapsed = time.perf_counter() - start_time
            index = int(elapsed * self.fps * speed)
            index = index % self.num_frames if loop else min(index, self.num_frames - 1)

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

            try:
                self.play_in_viewer(viewer, speed, loop, follow)
            except KeyboardInterrupt:
                pass

        print("Playback finished.")


def play_sequence(clips, labels, fps, speed=1.0):
    """Play labeled kinematic clips sequentially in one passive viewer."""
    if not clips or len(clips) != len(labels):
        raise ValueError("Provide at least one clip and exactly one label per clip")
    if not np.isfinite(speed) or speed <= 0:
        raise ValueError("Speed must be positive and finite")

    player = MotionPlayer(clips[0], fps=fps)
    player.set_frame(0)
    existing_threads = set(threading.enumerate())
    viewer = mujoco.viewer.launch_passive(
        player.model, player.data, show_left_ui=False, show_right_ui=False,
    )
    viewer_threads = set(threading.enumerate()) - existing_threads
    try:
        with viewer:
            with viewer.lock():
                root = player.mapping.root_address
                viewer.cam.lookat[:] = player.data.qpos[root : root + 3]
                viewer.cam.distance = 3
                viewer.cam.azimuth = 135
                viewer.cam.elevation = -15
            for index, (label, clip) in enumerate(zip(labels, clips)):
                if not viewer.is_running():
                    break
                if index:
                    player.set_motion(clip)
                metadata = f"{index + 1}/{len(clips)} | {label} | {speed:g}x"
                print(metadata, flush=True)
                viewer.set_texts((None, None, f"{metadata}\nKinematic playback", ""))
                player.play_in_viewer(viewer, speed=speed)
    except KeyboardInterrupt:
        pass
    finally:
        # Join the passive viewer before GLFW shuts down at interpreter exit.
        for thread in viewer_threads:
            thread.join()
