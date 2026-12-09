import platform
import sys
from importlib.metadata import version

import mujoco
import numpy as np
import torch


def check_system():
    print("\n=== SYSTEM INFORMATION ===")

    print(f"Operating system : {platform.system()}")
    print(f"Architecture     : {platform.machine()}")
    print(f"Python version   : {platform.python_version()}")
    print(f"Python executable: {sys.executable}")


def check_dependencies():
    print("\n=== DEPENDENCIES ===")

    packages = [
        "numpy",
        "scipy",
        "torch",
        "mujoco",
        "matplotlib",
        "huggingface_hub",
        "pyyaml",
        "tensorboard",
        "pytest",
        "tqdm",
    ]

    for package in packages:
        print(f"{package:20s}: {version(package)}")


def check_torch():
    print("\n=== PYTORCH CHECK ===")

    cuda_available = torch.cuda.is_available()

    device = torch.device("cuda" if cuda_available else "cpu")

    print(f"CUDA available : {cuda_available}")
    print(f"PyTorch CUDA   : {torch.version.cuda}")
    print(f"Selected device: {device}")

    if cuda_available:
        print(f"GPU name       : " f"{torch.cuda.get_device_name(0)}")

        memory = torch.cuda.get_device_properties(0).total_memory

        print(f"GPU memory     : {memory / 1024**3:.2f} GiB")

    x = torch.randn(8, 120, 36, device=device)

    layer = torch.nn.Linear(36, 36).to(device)

    y = layer(x)

    loss = y.square().mean()

    loss.backward()

    assert y.shape == x.shape
    assert torch.isfinite(loss).item()
    assert layer.weight.grad is not None
    assert torch.isfinite(layer.weight.grad).all().item()

    print(f"Input shape    : {tuple(x.shape)}")
    print(f"Output shape   : {tuple(y.shape)}")
    print(f"Test loss      : {loss.item():.6f}")

    print("[PASS] PyTorch forward and backward")


def check_mujoco():
    print("\n=== MUJOCO CHECK ===")

    xml = """
    <mujoco model="environment_test">
        <option timestep="0.002"
                gravity="0 0 -9.81"/>

        <worldbody>
            <geom name="floor"
                  type="plane"
                  size="5 5 0.1"/>

            <body name="ball" pos="0 0 1">
                <freejoint/>

                <geom type="sphere"
                      size="0.1"
                      mass="1"/>
            </body>
        </worldbody>
    </mujoco>
    """

    model = mujoco.MjModel.from_xml_string(xml)

    data = mujoco.MjData(model)

    mujoco.mj_forward(model, data)

    initial_z = float(data.qpos[2])

    for _ in range(100):
        mujoco.mj_step(model, data)

    final_z = float(data.qpos[2])

    print(f"MuJoCo version : {mujoco.__version__}")
    print(f"Model nq       : {model.nq}")
    print(f"Model nv       : {model.nv}")
    print(f"Initial height : {initial_z:.4f} m")
    print(f"Final height   : {final_z:.4f} m")
    print(f"Simulation time: {data.time:.4f} s")

    assert np.isfinite(data.qpos).all()
    assert final_z < initial_z
    assert np.isclose(data.time, 0.2)

    print("[PASS] MuJoCo physics simulation")


def main():
    check_system()
    check_dependencies()
    check_torch()
    check_mujoco()

    print("\n=== ALL CHECKS PASSED ===")


if __name__ == "__main__":
    main()
