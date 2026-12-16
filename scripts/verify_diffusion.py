import argparse
import hashlib
from pathlib import Path

import yaml

from humodiff.data.annotation import write_json_atomic
from humodiff.data.loader import ROOT
from humodiff.diffusion import DDPMScheduler, load_diffusion_config
from humodiff.diffusion.scheduler import DEFAULT_DIFFUSION_CONFIG
from humodiff.diffusion.verification import verify_diffusion

RESULTS_DIR = ROOT / "results/diffusion/v0.1"


def check_preservation(path):
    snapshot = path.read_bytes()
    lines = snapshot.decode("utf-8").splitlines()
    if not lines:
        raise ValueError("Expected a nonempty SHA-256 snapshot")
    for line in lines:
        expected, filename = line.split("  ", maxsplit=1)
        digest = hashlib.sha256((ROOT / filename).read_bytes()).hexdigest()
        if digest != expected:
            raise ValueError(f"Protected file checksum changed: {filename}")
    return {
        "status": "matched", "files_checked": len(lines),
        "snapshot_sha256": hashlib.sha256(snapshot).hexdigest(),
    }


def main():
    parser = argparse.ArgumentParser(description="Verify HUMODIFF's DDPM scheduler on CPU.")
    parser.add_argument("--config", type=Path, default=DEFAULT_DIFFUSION_CONFIG)
    parser.add_argument("--checksums", type=Path, help="Verify a SHA-256 snapshot made before implementation")
    args = parser.parse_args()
    try:
        report = verify_diffusion(DDPMScheduler(load_diffusion_config(args.config)))
        checksums = args.checksums or RESULTS_DIR / "protected_files.sha256"
        if args.checksums is not None or checksums.is_file():
            report["protected_files"] = check_preservation(checksums)
        path = RESULTS_DIR / "verification_report.json"
        write_json_atomic(path, report)
    except (AssertionError, OSError, ValueError, yaml.YAMLError) as error:
        parser.exit(1, f"Diffusion verification failed: {error}\n")

    print("Schedule: passed; t=0 is clean and t=1 has zero posterior variance")
    mc = report["forward_monte_carlo"]
    print(f"Forward Monte Carlo: passed ({mc['samples_per_method']:,} samples per method)")
    for dtype, entry in report["known_noise_reconstruction"].items():
        peak = max(item["max_abs"] for row in entry["checkpoints"] for item in row["classes"].values())
        print(f"Known-noise reconstruction ({dtype}): max |error| {peak:.3e}")
    oracle = report["oracle_reverse"]
    final_error = max(value["max_abs"] for value in oracle["final_errors"].values())
    print(f"Oracle reverse: {oracle['transitions_checked_per_window']} transitions per clip; "
          f"max final |error| {final_error:.3e}")
    for split, details in report["dataloader_integration"].items():
        print(f"{split}: {details['batches']} batches, {details['windows']} windows, "
              f"batch shape {tuple(details['batch_shapes'][0])}, exact-epsilon MSE {details['exact_epsilon_mse']}")
    if "protected_files" in report:
        print(f"Protected SHA-256 checksums matched: {report['protected_files']['files_checked']}")
    print(f"Report: {path}")


if __name__ == "__main__":
    main()
