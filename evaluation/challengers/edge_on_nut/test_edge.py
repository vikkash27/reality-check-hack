import os
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory
import unittest

from .export import export


class EdgeTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tmp = TemporaryDirectory()
        cls.src = Path(cls.tmp.name) / "candidate"
        export(cls.src, "candidate")

    @classmethod
    def tearDownClass(cls):
        cls.tmp.cleanup()

    def check_child(self, code):
        env = dict(os.environ, PYTHONPATH=os.pathsep.join([str(self.src), os.environ.get("PYTHONPATH", "")]))
        subprocess.run([sys.executable, "-c", code], env=env, check=True)

    def test_source_and_obstacle_gates(self):
        self.check_child("""
from types import SimpleNamespace as NS
import numpy as np
from edge_grasp import sweep_direction, unique_source
p = NS(xy=np.zeros(2), changed=.95)
q = NS(xy=np.array([.14, 0]), changed=.0)
placement = NS(source=p)
assert unique_source(placement, [p, q])
q.changed = .8
assert not unique_source(placement, [p, q])
q.changed, q.xy = 0, np.array([.04, 0])
assert not unique_source(placement, [p, q])
p.changed = .3
assert not unique_source(placement, [p])
axis = np.array([1., 0])
assert np.allclose(sweep_direction(p.xy, axis, [[.13, 0]]), -axis)
assert sweep_direction(p.xy, axis, [[.08, 0], [-.08, 0]]) is None
""")

    def test_measured_gripper_rejects_sweep_and_wrong_width_pinch(self):
        self.check_child("""
import numpy as np
from fastener_goals.policy import GroundedNut
for stage, opening in [('push_across', .65), ('close', .08), ('close', .43)]:
    skill = GroundedNut()
    skill.done = skill.failed = False
    skill.nut_size, skill.attempt, skill.stage, skill.start = 24, 1, stage, 0
    skill.place_xy = skill.xy = skill.push = np.zeros(2)
    skill.held = np.zeros(3)
    skill.top_z = skill.heading = skill.place_heading = 0.
    result = skill._advance(dict(step=32, proprio=dict(ee_pos=[0.,0.,0.], gripper=opening)))
    assert skill.failed and all(not any(r['values']) and r['gripper'] == 1 for r in result['actions'])
""")

    def test_real_goal_and_instruction_swaps_hold(self):
        self.check_child("""
from evaluation.challengers.edge_on_nut.bench import BASE
from data_pipeline.sim import engine
from training.nut_perception.scenes import environment, wire
from edge_entry import TransferDispatchPolicy
import numpy as np
eng = engine.load()
observations = []
for size in [24, 36]:
    env = environment(eng, BASE, size)
    try:
        obs = dict(wire(eng, env, BASE), episode_id='anonymous')
        observations.append(obs)
    finally:
        env.close()
a,b = observations
assert a['images'] == b['images'] and a['proprio'] == b['proprio']
for src, other, size in [(a,b,24), (b,a,36)]:
    for field in ('clean', 'goal', 'instruction', 'unchanged_goal'):
        packet = dict(src)
        if field == 'unchanged_goal':
            packet['goal'] = packet['images']
        elif field != 'clean':
            packet[field] = other[field]
        p = TransferDispatchPolicy()
        p.load()
        reply = p.act(packet)
        assert p.act(packet) == reply
        if field == 'clean':
            assert p.diagnostics()['placements'][0]['size'] == size
            assert any(any(r['values']) for r in reply['actions'])
        else:
            assert not p.diagnostics()['placements']
            assert all(not any(r['values']) for r in reply['actions'])
""")
