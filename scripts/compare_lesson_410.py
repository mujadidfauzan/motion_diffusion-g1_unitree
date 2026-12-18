"""Write a versioned comparison of the analytical controls and learned models."""

import argparse
import math
import sys

from humodiff.data.annotation import write_json_atomic
from humodiff.evaluation.common import OUTPUT_ROOT, stage_output, write_csv
from humodiff.evaluation.experiment_comparison import experiment_row, validation_row
from humodiff.training.config import new_run_directory


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-id", required=True)
    parser.add_argument("--residual-run", default="analytical_skip_512_seed42")
    parser.add_argument("--divergence-rms", type=float, default=1000)
    args = parser.parse_args()
    if not math.isfinite(args.divergence_rms) or args.divergence_rms <= 0:
        parser.error("--divergence-rms must be finite and positive")
    if not args.residual_run or any(c not in "abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789_.-"
                                    for c in args.residual_run) or args.residual_run.startswith("."):
        parser.error("--residual-run must be a simple run ID")
    try:
        ids = ("baseline_epoch495", "mlp_2048", "mlp_4096", "analytical_only", args.residual_run)
        experiments = [experiment_row(name, args.divergence_rms) for name in ids]
        fingerprints = {row["dataset_fingerprint"] for row in experiments if row["status"] == "measured"}
        if len(fingerprints) > 1:
            raise ValueError("Comparison requires the same processed dataset fingerprint")
        protocols = [row["sampling_protocol"] for row in experiments if row["status"] == "measured"]
        if protocols and any(protocol != protocols[0] for protocol in protocols[1:]):
            raise ValueError("Comparison requires matching sampling protocols")
        experiments.append(validation_row(experiments, args.divergence_rms))
        out = new_run_directory(OUTPUT_ROOT, args.run_id)
        with stage_output(out, "comparison") as stage:
            write_json_atomic(stage / "summary.json", {
                "final_normalized_rms_divergence_threshold": args.divergence_rms,
                "notes": [
                    "Missing experiments are pending and missing measurements are null.",
                    "Analytical-only metrics use five independent draws. Labels reuse the same trajectory per seed.",
                    "Completed training budget and selected checkpoint step are reported separately.",
                    "Finite divergence counts use final RMS. Trace records separately show earlier crossings.",
                    "Extreme finite samples remain in the distributions and do not establish motion diversity.",
                ],
                "experiments": experiments,
            })
            rows = []
            for entry in experiments:
                row = {key: value for key, value in entry.items() if not isinstance(value, (list, dict))}
                for key, value in entry.items():
                    if isinstance(value, dict) and "median" in value:
                        row[f"{key}_median"] = value["median"]
                        row[f"{key}_max"] = value["max"]
                rows.append(row)
            write_csv(stage / "summary.csv", rows)
        print(out / "comparison/summary.json")
    except (OSError, ValueError, KeyError, TypeError) as error:
        print(f"Comparison failed: {error}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
