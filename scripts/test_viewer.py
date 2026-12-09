import time

import mujoco
import mujoco.viewer

XML = """
<mujoco model="viewer_test">

    <option timestep="0.002"
            gravity="0 0 -9.81"/>

    <worldbody>

        <light pos="0 0 3"/>

        <geom name="floor"
              type="plane"
              size="5 5 0.1"
              rgba="0.3 0.3 0.3 1"/>

        <body name="ball" pos="0 0 1">

            <freejoint/>

            <geom type="sphere"
                  size="0.1"
                  mass="1"
                  rgba="0.1 0.7 0.9 1"/>

        </body>

    </worldbody>

</mujoco>
"""


def main():

    model = mujoco.MjModel.from_xml_string(XML)
    data = mujoco.MjData(model)

    mujoco.mj_forward(model, data)

    print("MuJoCo viewer started.")
    print("Close the viewer window to exit.")

    with mujoco.viewer.launch_passive(model, data) as viewer:

        try:

            while viewer.is_running():

                step_start = time.perf_counter()

                with viewer.lock():

                    mujoco.mj_step(model, data)

                    if data.time >= 3.0:

                        mujoco.mj_resetData(model, data)

                        mujoco.mj_forward(model, data)

                viewer.sync()

                elapsed = time.perf_counter() - step_start

                remaining = model.opt.timestep - elapsed

                if remaining > 0:

                    time.sleep(remaining)

        except KeyboardInterrupt:

            print("\nInterrupt received.")
            print("Closing MuJoCo viewer...")

    print("Viewer closed successfully.")


if __name__ == "__main__":
    main()
