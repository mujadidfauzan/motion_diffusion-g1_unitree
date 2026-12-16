import argparse
from pathlib import Path

import mujoco

from humodiff.data.annotation import review_path, write_json_atomic
from humodiff.data.loader import list_motions, load_config
from humodiff.data.verification import (
    DEFAULT_ANNOTATIONS,
    DEFAULT_MANIFEST,
    DEFAULT_REPORT_DIR,
    verify_dataset,
    write_versioned_manifest,
)
from humodiff.simulation.joint_mapping import JointMapping
from humodiff.simulation.robot import load_robot


def main():
    parser = argparse.ArgumentParser(description="Verify annotated G1 segments and freeze a dataset snapshot.")
    parser.add_argument("--annotations", type=Path, default=DEFAULT_ANNOTATIONS)
    parser.add_argument("--review-status", type=Path, help="Defaults to the annotations' review sidecar")
    parser.add_argument("--manifest", type=Path, default=DEFAULT_MANIFEST)
    parser.add_argument("--report-dir", type=Path, default=DEFAULT_REPORT_DIR)
    args = parser.parse_args()
    try:
        config = load_config()
        paths = {path.name: path for path in list_motions()}
        model, _ = load_robot()
        report, manifest = verify_dataset(
            args.annotations, args.review_status or review_path(args.annotations),
            paths, config, JointMapping(model),
        )
        if manifest is None:
            failure_path = args.report_dir / "failed_verification.json"
            write_json_atomic(failure_path, report)
            for issue in report["errors"]:
                print(issue)
            parser.exit(1, f"Verification failed. See {failure_path}\n")
        created = write_versioned_manifest(args.manifest, manifest)
        report_path = args.report_dir / "verification_report.json"
        write_json_atomic(report_path, report)
    except (OSError, ValueError, mujoco.FatalError) as error:
        parser.exit(1, f"Verification error: {error}\n")

    total = report["statistics"]["total"]
    print(f"{report['status']}: {total['segments']} segments, {total['frames']:,} frames, "
          f"{total['reviewed_sources']} reviewed sources, {len(report['warnings'])} warnings")
    for name, stats in report["statistics"]["by_class"].items():
        print(f"{name}: {stats['segments']} segments / {stats['frames']:,} frames")
    print(f"Manifest {'created' if created else 'already matches'}: {args.manifest}")
    print(f"Report: {report_path}")


if __name__ == "__main__":
    main()
