import argparse
from pathlib import Path

import yaml

from humodiff.data.annotation import write_json_atomic
from humodiff.data.dataloader import DEFAULT_DATALOADER_CONFIG, load_dataloader_config
from humodiff.data.dataset import DEFAULT_PROCESSED_DIR
from humodiff.data.loader import ROOT
from humodiff.data.processed_verification import verify_processed_dataset
from humodiff.data.verification import DEFAULT_MANIFEST, DEFAULT_REPORT_DIR

DEFAULT_REPORT = DEFAULT_REPORT_DIR / "phase2/verification.json"


def main():
    parser = argparse.ArgumentParser(description="Verify the processed motion windows and PyTorch batches on CPU.")
    parser.add_argument("--dataset", type=Path, default=DEFAULT_PROCESSED_DIR)
    parser.add_argument("--manifest", type=Path, default=DEFAULT_MANIFEST)
    parser.add_argument("--config", type=Path, default=DEFAULT_DATALOADER_CONFIG)
    parser.add_argument("--report", type=Path, default=DEFAULT_REPORT)
    args = parser.parse_args()
    try:
        report_path = args.report.resolve()
        if (
            args.dataset.resolve() in report_path.parents
            or (ROOT / "data").resolve() in report_path.parents
            or report_path == args.manifest.resolve()
        ):
            raise ValueError("Write the verification report outside dataset and annotation directories")
        report = verify_processed_dataset(args.dataset, args.manifest, load_dataloader_config(args.config))
        write_json_atomic(report_path, report)
    except (OSError, KeyError, TypeError, ValueError, yaml.YAMLError) as error:
        parser.exit(1, f"Processed dataset verification failed: {error}\n")

    for split, details in report["splits"].items():
        print(f"{split}: {details['windows_checked']} windows, {details['batches']['batches']} batches, "
              f"peak world reconstruction errors {details['world_reconstruction_max_errors']}")
    for limitation in report["limitations"]:
        print(f"Limitation: {limitation}")
    print(f"Verification passed. Report: {report_path}")


if __name__ == "__main__":
    main()
