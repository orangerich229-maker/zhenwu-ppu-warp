# SPDX-License-Identifier: Apache-2.0

"""Check Warp JIT, static graph replay and headless contact dynamics on a ZW810E."""
import argparse
import os
from importlib.metadata import version
from pathlib import Path

import numpy as np
import warp as wp

ROOT = Path(os.environ["PPU_BUILD_DIR"]).resolve()
if ROOT / "pkgs" not in Path(wp.__file__).resolve().parents:
    raise RuntimeError("Expected Warp from the private build")
wp.config.enable_backward = False
wp.config.kernel_cache_dir = str(ROOT / "cache")
wp.init()


@wp.kernel
def advance(x: wp.array(dtype=wp.int32)):
    i = wp.tid()
    x[i] = x[i] + 1


def check_warp(device):
    a = wp.zeros(512, dtype=wp.int32, device=device)
    wp.launch(advance, dim=len(a), inputs=[a], device=device)
    wp.synchronize_device()
    np.testing.assert_array_equal(a.numpy(), 1)
    with wp.ScopedCapture() as capture:
        wp.launch(advance, dim=len(a), inputs=[a], device=device)
    for _ in range(7):
        wp.capture_launch(capture.graph)
    np.testing.assert_array_equal(a.numpy(), 8)
    print("PASS  Warp kernel and seven static single-stream graph replays")


DROP = """<mujoco><option timestep=".002"/><worldbody>
<geom type="plane" size="1 1 .1"/><body pos="0 0 .06">
<freejoint/><geom type="sphere" size=".025" mass=".1"/>
</body></worldbody></mujoco>"""


def simulate(device, worlds, graph, friction=None):
    import mujoco as mj
    import mujoco_warp as mjw

    drop = friction is None
    if drop:
        m = mj.MjModel.from_xml_string(DROP)
    else:
        m = mj.MjModel.from_xml_path(str(Path(__file__).with_name("pinch.xml")))
        m.geom_friction[1:, 0] = friction
    refs = [mj.MjData(m) for _ in range(1 if drop else 2)]
    group = np.arange(worlds) % len(refs)
    ctrl = np.zeros((len(refs), m.nu), np.float32)
    model = mjw.put_model(m)
    model.opt.graph_conditional = False
    d = mjw.put_data(m, mj.MjData(m), nworld=worlds, nconmax=32, njmax=160)
    if any(buf.device != device for buf in (d.qpos, d.qvel, d.time, d.efc.force)):
        raise RuntimeError("Simulation buffers are not on the requested PPU")

    # First step has zero control. Count the warm-up exactly once, including on CPU.
    mjw.step(model, d)
    wp.synchronize_device()
    if graph:
        with wp.ScopedCapture() as capture:
            mjw.step(model, d)

    error, contacts, lowest = 0.0, 0, np.inf
    for i in range(160 if drop else 1800):
        if not drop:
            # Close over 160 ms, then lift between 240 and 640 ms.
            ctrl[:, 0] = np.clip((i - 480) / 800, 0, 1) * .1
            ctrl[:, 1:] = np.array([[.028], [.017]]) * min(i / 320, 1)
            d.ctrl.assign(ctrl[group])
        if i:
            if graph:
                wp.capture_launch(capture.graph)
            else:
                mjw.step(model, d)
        for command, cpu in zip(ctrl, refs):
            cpu.ctrl[:] = command
            mj.mj_step(m, cpu)
        np.testing.assert_allclose(d.time.numpy(), refs[0].time, rtol=2e-5, atol=1e-6)
        q = d.qpos.numpy()
        if not np.isfinite(q).all() or not np.isfinite(d.qvel.numpy()).all():
            raise RuntimeError(f"Non-finite state at step {i+1}")
        count = int(d.nacon.numpy()[0])
        if count >= d.contact.dist.shape[0] or d.nefc.numpy().max() >= d.efc.force.shape[1]:
            raise RuntimeError("Contact or constraint capacity reached")
        contacts = max(contacts, count)
        reference = np.array([r.qpos[2] for r in refs])[group]
        z = q[:, 2]
        lowest = min(lowest, z.min())
        error = max(error, np.max(abs(z - reference)) * 1000)
    if not contacts or error >= (0.1 if drop else 2.0):
        raise RuntimeError(f"Contact check failed: peak={contacts}, height error={error:.6f} mm")
    if drop:
        if not (lowest < .025 and np.all(z > lowest) and np.all(z > .024)):
            raise RuntimeError("Ball did not settle on the plane")
    else:
        expected = (group == 0) & (friction > .5)
        np.testing.assert_array_equal(reference > .105, expected)
        np.testing.assert_array_equal(z > .105, expected)
    case = "drop" if drop else f"pinch friction={friction}"
    print(f"PASS  {case}, worlds={worlds}, graph={graph}, max height error={error:.6f} mm")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("case", choices=["warp", "drop", "pinch", "all"], nargs="?", default="all")
    parser.add_argument("--worlds", type=int, default=8)
    parser.add_argument("--graph", action="store_true", help="Replay the physics step as a static graph")
    args = parser.parse_args()
    if args.worlds < (2 if args.case in ("pinch", "all") else 1):
        parser.error("Provide at least one world per control")
    device = wp.get_device("cuda:0")
    if not device.is_cuda or "ZW810E" not in device.name:
        raise RuntimeError(f"Expected ZW810E, got {device.name}")
    print(f"Device {device.name}, Warp {wp.__version__}")
    with wp.ScopedDevice(device):
        check_warp(device)
        if args.case != "warp":
            print(f"MuJoCo {version('mujoco')}, MuJoCo Warp {version('mujoco-warp')}")
        if args.case in ("drop", "all"):
            simulate(device, args.worlds, args.graph)
        if args.case in ("pinch", "all"):
            for friction in (1.0, .02):
                simulate(device, args.worlds, args.graph, friction)


if __name__ == "__main__":
    main()
