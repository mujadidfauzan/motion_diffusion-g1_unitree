import argparse

from humodiff.data.loader import (
    ROOT,
    load_config,
    load_motion,
)
from humodiff.simulation.playback import MotionPlayer


def main():

    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--file",
        default="dance1_subject1.csv",
    )

    parser.add_argument(
        "--speed",
        type=float,
        default=1.0,
    )

    parser.add_argument(
        "--no-loop",
        action="store_true",
    )

    parser.add_argument(
        "--fixed-camera",
        action="store_true",
    )

    args = parser.parse_args()

    config = load_config()

    path = ROOT / config["path"] / args.file

    motion = load_motion(path)

    print("\n=== MOTION PLAYBACK ===")
    print(f"File     : {args.file}")
    print(f"Frames   : {len(motion)}")
    print(f"FPS      : {config['fps']}")
    print(f"Duration : {len(motion) / config['fps']:.2f} s")
    print(f"Speed    : {args.speed}x")
    print(f"Loop     : {not args.no_loop}")

    player = MotionPlayer(
        motion,
        fps=config["fps"],
    )

    player.play(
        speed=args.speed,
        loop=not args.no_loop,
        follow=not args.fixed_camera,
    )


if __name__ == "__main__":
    main()
