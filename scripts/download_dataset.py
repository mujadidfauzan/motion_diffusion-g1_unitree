import json
from pathlib import Path

from huggingface_hub import HfApi, snapshot_download

ROOT = Path(__file__).resolve().parents[1]

REPO_ID = "lvhaidong/LAFAN1_Retargeting_Dataset"

DATA_DIR = ROOT / "data/raw/lafan1_g1"


def main():

    DATA_DIR.mkdir(parents=True, exist_ok=True)

    api = HfApi()

    info = api.dataset_info(REPO_ID)
    revision = info.sha

    print(f"Dataset  : {REPO_ID}")
    print(f"Revision : {revision}")
    print(f"Location : {DATA_DIR}")

    snapshot_download(
        repo_id=REPO_ID,
        repo_type="dataset",
        revision=revision,
        local_dir=DATA_DIR,
        allow_patterns=[
            "g1/*",
            "meta_data/*",
            "robot_description/*g1*",
            "robot_description/g1/*",
            "README.md",
            "LICENSE",
            "dataset_infos.json",
        ],
    )

    csv_files = sorted((DATA_DIR / "g1").rglob("*.csv"))

    if not csv_files:
        raise RuntimeError("No G1 CSV files found")

    total_bytes = sum(file.stat().st_size for file in csv_files)

    manifest = {
        "repo_id": REPO_ID,
        "revision": revision,
        "robot": "Unitree G1",
        "fps": 30,
        "expected_columns": 36,
        "num_csv_files": len(csv_files),
        "total_csv_bytes": total_bytes,
        "files": [str(file.relative_to(DATA_DIR)) for file in csv_files],
    }

    manifest_path = DATA_DIR / "manifest.json"

    manifest_path.write_text(json.dumps(manifest, indent=4))

    print("\n=== DOWNLOAD SUMMARY ===")
    print(f"CSV files : {len(csv_files)}")
    print(f"Size      : {total_bytes / 1024**2:.2f} MiB")
    print(f"Manifest  : {manifest_path}")
    print("[PASS] Dataset download completed")


if __name__ == "__main__":
    main()
