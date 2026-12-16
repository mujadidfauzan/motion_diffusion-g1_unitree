"""Check manual CPU/CUDA allocation and compatibility with one processed window."""

import argparse
import json
import sys
from pathlib import Path

import torch
import yaml

from humodiff.data.dataset import DEFAULT_PROCESSED_DIR, MotionDataset
from humodiff.diffusion import DDPMScheduler, load_diffusion_config
from humodiff.models import ConditionalMLP, load_model_config
from humodiff.training.config import dataset_fingerprint, load_training_config, resolve_device, validate_dataset_contract
from humodiff.training.reproducibility import environment_info, make_generator, seed_everything
from humodiff.training.trainer import make_noisy_batch


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--dataset", type=Path, default=DEFAULT_PROCESSED_DIR)
    args = parser.parse_args()
    try:
        device = resolve_device(args.device)
        config = load_training_config(device=args.device)
        seed_everything(config.seed, device)
        model_config, diffusion = load_model_config(), load_diffusion_config()
        dataset = MotionDataset(args.dataset, split="train")
        validate_dataset_contract(dataset, model_config, diffusion, config)
        model = ConditionalMLP(model_config).to(device=device, dtype=torch.float32).eval()
        clean, class_id = dataset[0]
        clean, class_id = clean[None].to(device), class_id[None].to(device)
        with torch.no_grad():
            x_t, t, epsilon = make_noisy_batch(
                clean, DDPMScheduler(diffusion), make_generator(device, config.seed + 1),
                make_generator(device, config.seed + 2),
            )
            prediction = model(x_t, t, class_id)
        if prediction.device != device or prediction.shape != epsilon.shape or not torch.isfinite(prediction).all():
            raise ValueError("Allocation or model output on the requested device is invalid")
        print(json.dumps({
            "status": "PASS", "environment": environment_info(device),
            "dataset_fingerprint": dataset_fingerprint(args.dataset)["sha256"],
            "prediction_shape": list(prediction.shape), "dtype": str(prediction.dtype),
        }, indent=2))
    except (OSError, TypeError, KeyError, ValueError, RuntimeError, yaml.YAMLError) as error:
        print(f"[FAIL] Environment check: {error}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
