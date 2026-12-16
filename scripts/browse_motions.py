import json
import time
from queue import Empty, Queue

import mujoco
import mujoco.viewer
import numpy as np

from humodiff.data.loader import (
    ROOT,
    list_motions,
    load_config,
    load_motion,
    parse_filename,
)
from humodiff.simulation.joint_mapping import JointMapping
from humodiff.simulation.robot import load_robot


class MotionBrowser:

    def __init__(self):

        self.files = list_motions()
        self.fps = load_config()["fps"]

        self.model, self.data = load_robot()
        self.mapping = JointMapping(self.model)

        self.file_index = 0
        self.position = 0.0
        self.speed = 1.0
        self.paused = False
        self.follow = True

        self.keys = Queue()

        self.output = ROOT / "results/dataset/motion_annotations.jsonl"

        self.output.parent.mkdir(parents=True, exist_ok=True)

        self.load_sequence()

    def load_sequence(self):

        self.path = self.files[self.file_index]
        self.motion = load_motion(self.path)

        self.qpos = np.stack(
            [self.mapping.frame_to_qpos(frame) for frame in self.motion]
        )

        self.position = 0.0

        print("\n" + "=" * 50)
        print(f"Motion: {self.file_index + 1}/{len(self.files)}")
        print(f"File: {self.path.name}")
        print(f"Frames: {len(self.motion)}")
        print(f"Duration: {len(self.motion)/self.fps:.2f} s")
        print("=" * 50)

    def current_frame(self):

        return min(
            max(int(self.position), 0),
            len(self.motion) - 1,
        )

    def key_callback(self, key):

        self.keys.put(key)

    def annotate(self):

        frame = self.current_frame()

        annotation = {
            "file": self.path.name,
            "category": parse_filename(self.path)["category"],
            "frame": frame,
            "timestamp": frame / self.fps,
            "event": "manual_marker",
        }

        with self.output.open("a") as file:
            file.write(json.dumps(annotation) + "\n")

        print("\nMarker saved:", annotation)

    def process_keys(self):

        while True:

            try:
                key = self.keys.get_nowait()
            except Empty:
                break

            if key == 32:
                self.paused = not self.paused

            elif key == ord("N"):
                self.file_index = (self.file_index + 1) % len(self.files)

                self.load_sequence()

            elif key == ord("P"):
                self.file_index = (self.file_index - 1) % len(self.files)

                self.load_sequence()

            elif key == ord("A"):
                self.position -= 5 * self.fps

            elif key == ord("D"):
                self.position += 5 * self.fps

            elif key == ord("J"):
                self.paused = True
                self.position = self.current_frame() - 1

            elif key == ord("K"):
                self.paused = True
                self.position = self.current_frame() + 1

            elif key in map(ord, "1234"):
                self.speed = {
                    ord("1"): 0.25,
                    ord("2"): 0.5,
                    ord("3"): 1.0,
                    ord("4"): 2.0,
                }[key]

            elif key == ord("R"):
                self.position = 0

            elif key == ord("C"):
                self.follow = not self.follow

            elif key == ord("M"):
                self.paused = True
                self.annotate()

            self.position = np.clip(
                self.position,
                0,
                len(self.motion) - 1,
            )

    def run(self):

        root = self.mapping.root_address

        self.data.qpos[:] = self.qpos[0]
        mujoco.mj_forward(self.model, self.data)

        with mujoco.viewer.launch_passive(
            self.model,
            self.data,
            key_callback=self.key_callback,
        ) as viewer:

            with viewer.lock():
                viewer.cam.distance = 3.0
                viewer.cam.azimuth = 135
                viewer.cam.elevation = -15

            previous = time.perf_counter()
            last_print = 0.0

            try:
                while viewer.is_running():

                    now = time.perf_counter()
                    dt = now - previous
                    previous = now

                    if not self.paused:
                        self.position += dt * self.fps * self.speed

                        self.position %= len(self.motion)

                    self.process_keys()

                    frame = self.current_frame()

                    with viewer.lock():

                        self.data.qpos[:] = self.qpos[frame]
                        self.data.qvel[:] = 0

                        mujoco.mj_forward(self.model, self.data)

                        if self.follow:
                            viewer.cam.lookat[:] = self.data.qpos[root : root + 3]

                    viewer.sync()

                    if now - last_print >= 0.2:

                        status = "PAUSED" if self.paused else "PLAYING"

                        print(
                            f"\r{status:7s} | "
                            f"{frame/self.fps:7.2f} / "
                            f"{len(self.motion)/self.fps:.2f} s | "
                            f"Frame: {frame:5d} | "
                            f"Speed: {self.speed:.2f}x",
                            end="",
                            flush=True,
                        )

                        last_print = now

                    time.sleep(1 / 60)

            except KeyboardInterrupt:
                pass

        print("\nBrowser closed.")


if __name__ == "__main__":
    MotionBrowser().run()
