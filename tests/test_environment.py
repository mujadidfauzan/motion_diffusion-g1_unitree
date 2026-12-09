import mujoco
import torch


def test_torch_tensor_shape():

    x = torch.randn(2, 120, 36)

    assert x.shape == (2, 120, 36)


def test_torch_backward():

    layer = torch.nn.Linear(36, 36)

    x = torch.randn(2, 120, 36)

    y = layer(x)

    loss = y.square().mean()

    loss.backward()

    assert torch.isfinite(loss).item()

    assert layer.weight.grad is not None

    assert torch.isfinite(layer.weight.grad).all().item()


def test_mujoco_free_joint():

    xml = """
    <mujoco>
        <worldbody>
            <body pos="0 0 1">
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

    assert model.nq == 7

    assert model.nv == 6

    assert data.qpos.shape == (7,)
