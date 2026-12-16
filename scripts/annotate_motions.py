import argparse
import threading
import time
from pathlib import Path
from queue import Empty, Queue

import glfw
import mujoco
import mujoco.viewer

from humodiff.annotation_session import DEFAULT_OUTPUT, AnnotationSession
from humodiff.annotation_session import annotation_sources as annotation_sources

LABEL_KEYS = {glfw.KEY_6: "walk", glfw.KEY_7: "jump", glfw.KEY_8: "run"}
SPEEDS = (1.0, 0.5, 0.25)
CONTROLS = (
    "F8/F9  Previous/next CSV\n"
    "Space  Play/pause   Left/Right  1 frame   Down/Up  5 s\n"
    "F10/F11  Start/end   6/7/8  Walk/Jump/Run   9  Speed\n"
    "Insert  Preview   Enter  Save   F12  Undo last addition\n"
    "Page Down  Edit saved segment   Delete  Delete selected\n"
    "Home/End  Start/EOF   .  Toggle file reviewed"
)


class MotionAnnotator(AnnotationSession):
    def __init__(self, output, start_file=None):
        super().__init__(output, start_file)
        self.keys = Queue()
        self.speed_index = 0

    def advance(self, elapsed):
        super().advance(elapsed, SPEEDS[self.speed_index])

    def save_segment(self):
        self.selection_length()
        if self.class_name is None:
            raise ValueError("Choose Walk, Jump, or Run before saving")
        segment = self.store.save(
            self.source_file, self.class_name, self.start_frame,
            self.end_frame, self.editing_id,
        )
        self.clear_selection()
        self.show_segment_status("Saved", segment)

    def show_segment_status(self, action, segment):
        self.status = (
            f"{action} {segment.class_name}: {segment.source_file} "
            f"[{segment.start_frame}, {segment.end_frame})"
        )
        print(self.status, flush=True)

    def select_saved_segment(self):
        segments = sorted(
            (item for item in self.store.segments if item.source_file == self.source_file),
            key=lambda item: item.start_frame,
        )
        if not segments:
            raise ValueError("No saved segments in this CSV")
        current = next(
            (index for index, item in enumerate(segments) if item.segment_id == self.editing_id), -1
        )
        segment = segments[(current + 1) % len(segments)]
        self.editing_id = segment.segment_id
        self.class_name = segment.class_name
        self.start_frame = segment.start_frame
        self.end_frame = segment.end_frame
        self.seek(segment.start_frame)
        self.status = f"Editing segment {(current + 1) % len(segments) + 1}/{len(segments)}"

    def delete_segment(self, undo=False):
        if undo:
            segment = self.store.undo_last()
        else:
            if self.editing_id is None:
                raise ValueError("Select a saved segment with Page Down before deleting")
            segment = self.store.delete(self.editing_id)
        if self.editing_id == segment.segment_id:
            self.clear_selection()
        self.show_segment_status("Undid" if undo else "Deleted", segment)

    def toggle_reviewed(self):
        reviewed = self.reviewed ^ {self.source_file}
        self.save_progress(reviewed)
        self.status = "Marked reviewed" if self.source_file in reviewed else "Marked unreviewed"
        print(f"{self.status}: {self.source_file}", flush=True)

    def handle_key(self, key):
        if key == glfw.KEY_SPACE:
            if self.paused and self.position == self.num_frames:
                self.status = "End of file. Home to restart."
            else:
                self.paused = not self.paused
        elif key == glfw.KEY_F8:
            self.load_source((self.file_index - 1) % len(self.files))
        elif key == glfw.KEY_F9:
            self.load_source((self.file_index + 1) % len(self.files))
        elif key == glfw.KEY_LEFT:
            self.seek(int(self.position) - 1)
        elif key == glfw.KEY_RIGHT:
            self.seek(int(self.position) + 1)
        elif key == glfw.KEY_DOWN:
            self.seek(int(self.position) - 5 * self.fps)
        elif key == glfw.KEY_UP:
            self.seek(int(self.position) + 5 * self.fps)
        elif key == glfw.KEY_F10:
            self.mark_boundary(start=True)
        elif key == glfw.KEY_F11:
            self.mark_boundary(start=False)
        elif key in LABEL_KEYS:
            self.class_name = LABEL_KEYS[key]
        elif key == glfw.KEY_9:
            self.speed_index = (self.speed_index + 1) % len(SPEEDS)
        elif key == glfw.KEY_INSERT:
            self.preview()
        elif key == glfw.KEY_ENTER:
            self.save_segment()
        elif key == glfw.KEY_F12:
            self.delete_segment(undo=True)
        elif key == glfw.KEY_PAGE_DOWN:
            self.select_saved_segment()
        elif key == glfw.KEY_DELETE:
            self.delete_segment()
        elif key == glfw.KEY_HOME:
            self.seek(0)
            self.status = "Start of file"
        elif key == glfw.KEY_END:
            self.seek(self.num_frames)
            self.status = "End of file"
        elif key == glfw.KEY_PERIOD:
            self.toggle_reviewed()
        else:
            return False
        return True

    def process_keys(self):
        handled = False
        while True:
            try:
                key = self.keys.get_nowait()
            except Empty:
                return handled
            try:
                handled = self.handle_key(key) or handled
            except (OSError, ValueError) as error:
                self.status = str(error)
                print(self.status, flush=True)
                handled = True

    def overlay(self):
        state = "Paused" if self.paused else "Playing"
        if self.preview_end is not None:
            state += " preview"
        position = "EOF" if self.position == self.num_frames else str(self.frame)
        start = "-" if self.start_frame is None else str(self.start_frame)
        end = "-" if self.end_frame is None else str(self.end_frame)
        duration = "-"
        if self.start_frame is not None and self.end_frame is not None:
            if self.end_frame > self.start_frame:
                duration = f"{(self.end_frame - self.start_frame) / self.fps:.2f} s"
        review = "Reviewed" if self.source_file in self.reviewed else "Unreviewed"
        data = (
            f"{self.source_file}  ({self.file_index + 1}/{len(self.files)})  {review}\n"
            f"{state}  {SPEEDS[self.speed_index]:g}x  frame {position}/{self.num_frames}  "
            f"{int(self.position) / self.fps:.2f}/{self.num_frames / self.fps:.2f} s\n"
            f"Selection [{start}, {end})  {self.class_name or '-'}  {duration}\n"
            f"{self.status}"
        )
        return [
            (mujoco.mjtFontScale.mjFONTSCALE_100, mujoco.mjtGridPos.mjGRID_TOPLEFT, data, ""),
            (mujoco.mjtFontScale.mjFONTSCALE_100, mujoco.mjtGridPos.mjGRID_BOTTOMLEFT, CONTROLS, ""),
        ]

    def run(self):
        self.data.qpos[:] = self.qpos[self.frame]
        mujoco.mj_forward(self.model, self.data)
        existing_threads = set(threading.enumerate())
        viewer = mujoco.viewer.launch_passive(
            self.model, self.data, key_callback=self.keys.put,
            show_left_ui=False, show_right_ui=False,
        )
        viewer_threads = set(threading.enumerate()) - existing_threads
        try:
            with viewer:
                self.run_viewer(viewer)
        except KeyboardInterrupt:
            pass
        finally:
            # Let the native viewer finish before GLFW's interpreter-exit cleanup.
            for thread in viewer_threads:
                thread.join()
            self.save_progress(self.reviewed)

    def run_viewer(self, viewer):
        root = self.mapping.root_address
        with viewer.lock():
            viewer.cam.lookat[:] = self.data.qpos[root : root + 3]
            viewer.cam.distance = 3.0
            viewer.cam.azimuth = 135
            viewer.cam.elevation = -15
        previous = time.perf_counter()
        last_overlay = None
        while viewer.is_running():
            now = time.perf_counter()
            # Markers use the displayed frame, before any playback advance.
            if not self.process_keys():
                self.advance(now - previous)
            previous = now
            with viewer.lock():
                self.data.qpos[:] = self.qpos[self.frame]
                self.data.qvel[:] = 0
                mujoco.mj_forward(self.model, self.data)
                viewer.cam.lookat[:] = self.data.qpos[root : root + 3]
            overlay = self.overlay()
            if overlay != last_overlay:
                viewer.set_texts(overlay)
                last_overlay = overlay
            viewer.sync()
            time.sleep(1 / 60)


def main():
    parser = argparse.ArgumentParser(
        description="Annotate Walk, Jump, and Run intervals in MuJoCo.",
        epilog=CONTROLS,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT, help="Segment JSON path")
    parser.add_argument("--file", help="Open this source CSV at frame zero")
    args = parser.parse_args()
    try:
        MotionAnnotator(args.output, args.file).run()
    except (OSError, ValueError, mujoco.FatalError) as error:
        parser.exit(1, f"Annotation error: {error}\n")


if __name__ == "__main__":
    main()
