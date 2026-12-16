import argparse
import json
from dataclasses import replace
from pathlib import Path

import yaml

from humodiff.data.dataloader import DEFAULT_DATALOADER_CONFIG, create_dataloaders, load_dataloader_config
from humodiff.data.dataset import DEFAULT_PROCESSED_DIR
from humodiff.data.processed_verification import inspect_sampling


def main():
    parser = argparse.ArgumentParser(description="Inspect processed batches and verify both training samplers on CPU.")
    parser.add_argument("--dataset", type=Path, default=DEFAULT_PROCESSED_DIR)
    parser.add_argument("--config", type=Path, default=DEFAULT_DATALOADER_CONFIG)
    parser.add_argument("--train-sampling", choices=("standard", "balanced"))
    parser.add_argument("--epochs", type=int, default=100)
    args = parser.parse_args()
    try:
        config = load_dataloader_config(args.config)
        if args.train_sampling is not None:
            config = replace(config, train_sampling=args.train_sampling)
        for loader in create_dataloaders(args.dataset, config):
            motion, labels = next(iter(loader))
            print(f"{loader.dataset.split}: {len(loader.dataset)} windows, {len(loader)} batches, "
                  f"first batch {tuple(motion.shape)} {motion.dtype}, labels {tuple(labels.shape)} {labels.dtype}")
        print(json.dumps(inspect_sampling(args.dataset, config, args.epochs), indent=2))
    except (OSError, TypeError, ValueError, yaml.YAMLError) as error:
        parser.exit(1, f"DataLoader inspection failed: {error}\n")


if __name__ == "__main__":
    main()
