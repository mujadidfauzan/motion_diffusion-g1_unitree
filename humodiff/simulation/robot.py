from pathlib import Path

import mujoco

ROOT = Path(__file__).resolve().parents[2]

MODEL_PATH = ROOT / "assets/mujoco_menagerie/unitree_g1/scene.xml"


def load_robot():
    if not MODEL_PATH.exists():
        raise FileNotFoundError(MODEL_PATH)

    model = mujoco.MjModel.from_xml_path(str(MODEL_PATH))

    data = mujoco.MjData(model)

    mujoco.mj_forward(model, data)

    return model, data
