"""Run idealized threaded mechanisms with seeded parameters and matched controls."""

from __future__ import annotations

import json
import math
import platform
import random

PIN = "4.0.1"
CASES = {
    "nut": ("forward", "wrong_direction", "slip", "unbraced"),
    "lid": ("forward", "wrong_direction", "slip", "unbraced", "pull_only", "release_disabled"),
}
SEEDS = (17, 29, 43, 71, 101)
DT = 0.002
TURN_STEPS = 2000
PULL_STEPS = 150
RELEASE_ANGLE = 2 * math.pi


def run(task: str, case: str, seed: int) -> dict:
    import mujoco as mj

    if mj.__version__ != PIN:
        raise RuntimeError(f"Expected MuJoCo {PIN}, got {mj.__version__}")
    if task not in CASES or case not in CASES[task]:
        raise ValueError((task, case))
    rng = random.Random(seed)
    pitch = rng.uniform(0.002, 0.003) if task == "nut" else rng.uniform(0.003, 0.005)
    lead = pitch / (2 * math.pi) * (-1 if task == "nut" else 1)
    base_mass = rng.uniform(0.10, 0.20)
    fastener_mass = rng.uniform(0.03, 0.06)
    resistance = rng.uniform(0.015, 0.025)
    model = mj.MjModel.from_xml_string(f"""
      <mujoco>
        <compiler angle="radian"/>
        <option timestep="{DT}" gravity="0 0 0" integrator="implicitfast"/>
        <worldbody>
          <body name="base">
            <joint name="base_yaw" axis="0 0 1" damping="0.0005" armature=".003"/>
            <geom type="cylinder" size=".025 .015" mass="{base_mass}"
                  contype="0" conaffinity="0"/>
            <body name="fastener" pos="0 0 .023">
              <joint name="turn" axis="0 0 1" damping="{resistance}" armature=".001"/>
              <joint name="travel" type="slide" axis="0 0 1" damping=".4"/>
              <geom type="cylinder" size=".018 .006" mass="{fastener_mass}"
                    contype="0" conaffinity="0"/>
            </body>
          </body>
        </worldbody>
        <equality>
          <joint name="brace" joint1="base_yaw" active="{str(case != 'unbraced').lower()}"/>
          <joint name="helix" joint1="travel" joint2="turn" polycoef="0 {lead} 0 0 0"
                 solref=".004 1" solimp=".999 .999 .001"/>
        </equality>
      </mujoco>""")
    data = mj.MjData(model)
    fastener = model.body("fastener").id
    helix = model.equality("helix").id
    base_pos = data.joint("base_yaw").qpos
    turn = data.joint("turn").qpos
    travel = data.joint("travel").qpos
    base_speed = data.joint("base_yaw").qvel
    turn_speed = data.joint("turn").qvel
    speed_target = {"pull_only": 0.0, "wrong_direction": -2.5}.get(case, 2.5)
    torque_cap = 0.003 if case == "slip" else 0.15
    release_step = None
    max_pitch_error = 0.0
    for step in range(TURN_STEPS):
        # Apply world-axis torque to the fastener only. Internal joint resistance
        # transfers reaction torque to the base, which can co-rotate when unbraced.
        torque = 0.08 * (speed_target - float(base_speed[0] + turn_speed[0]))
        data.xfrc_applied[fastener, 5] = max(-torque_cap, min(torque_cap, torque))
        mj.mj_step(model, data)
        if data.eq_active[helix]:
            max_pitch_error = max(max_pitch_error, abs(travel[0] - lead * turn[0]))
            if task == "lid" and case != "release_disabled" and turn[0] >= RELEASE_ANGLE:
                data.eq_active[helix] = False
                release_step = step + 1

    angle = float(turn[0])
    base_angle = float(base_pos[0])
    axial_at_turn_end = float(travel[0])
    if task == "lid":
        data.xfrc_applied[fastener, 5] = 0.0
        data.xfrc_applied[fastener, 2] = 0.15
        for _ in range(PULL_STEPS):
            mj.mj_step(model, data)
            if data.eq_active[helix]:
                max_pitch_error = max(max_pitch_error, abs(travel[0] - lead * turn[0]))
    axial_pull = float(travel[0]) - axial_at_turn_end
    cleared = release_step is not None and axial_pull >= 0.015
    complete = (
        angle >= RELEASE_ANGLE and axial_at_turn_end <= -pitch * 0.99
        if task == "nut" else cleared
    )
    return {
        "task": task, "case": case, "seed": seed, "pitch_m_per_rev": pitch,
        "fastener_relative_rad": angle, "base_rad": base_angle,
        "axial_at_turn_end_m": axial_at_turn_end, "axial_pull_m": axial_pull,
        "max_engaged_pitch_error_m": float(max_pitch_error),
        "release_step": release_step, "axially_cleared": cleared, "complete": complete,
    }


def main() -> None:
    results = [
        run(task, case, seed)
        for task, cases in CASES.items()
        for case in cases
        for seed in SEEDS
    ]
    report = {
        "mujoco": PIN, "platform": platform.platform(), "python": platform.python_version(),
        "timestep_s": DT, "turn_steps": TURN_STEPS, "lid_pull_steps": PULL_STEPS,
        "results": results,
    }
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
