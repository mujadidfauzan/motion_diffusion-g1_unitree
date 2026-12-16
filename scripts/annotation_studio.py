import argparse
import os
import sys
from pathlib import Path


def main():
    parser = argparse.ArgumentParser(description="Open HUMODIFF Motion Annotation Studio.")
    parser.add_argument(
        "--output", type=Path,
        help="Segment JSON path (defaults to data/annotations/motion_segments.json)",
    )
    parser.add_argument("--file", help="Open this source CSV at frame zero")
    args = parser.parse_args()

    # Select the offscreen context before importing MuJoCo.
    if sys.platform.startswith("linux"):
        os.environ.setdefault("MUJOCO_GL", "egl")
    try:
        from PySide6.QtWidgets import QApplication, QMessageBox
    except ModuleNotFoundError as error:
        if error.name != "PySide6":
            raise
        parser.exit(1, "Install Studio dependencies with: python -m pip install -e '.[studio]'\n")

    import mujoco

    from humodiff.annotation_session import DEFAULT_OUTPUT, AnnotationSession
    from humodiff.annotation_studio import AnnotationStudio

    app = QApplication([])
    app.setApplicationName("HUMODIFF Motion Annotation Studio")
    try:
        session = AnnotationSession(args.output or DEFAULT_OUTPUT, args.file)
        window = AnnotationStudio(session)
    except (OSError, ValueError, RuntimeError, ImportError, mujoco.FatalError) as error:
        print(f"Studio error: {error}", file=sys.stderr)
        QMessageBox.critical(None, "Studio could not open", str(error))
        return 1
    window.show()
    return app.exec()


if __name__ == "__main__":
    sys.exit(main())
