import os
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory
import unittest

from .export import TREES, export


class DispatchTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tmp = TemporaryDirectory()
        cls.source = Path(cls.tmp.name) / "candidate"
        cls.shipping = Path(cls.tmp.name) / "shipping"
        export(cls.source, "candidate")
        export(cls.shipping, "shipping")

    @classmethod
    def tearDownClass(cls):
        cls.tmp.cleanup()

    def test_original_sources_unchanged(self):
        for path in self.shipping.rglob("*"):
            if path.is_file() and path.name != "manifest.json":
                self.assertEqual(path.read_bytes(), (self.source/path.relative_to(self.shipping)).read_bytes())

    def test_previous_control_export_inside_checkout(self):
        from .bench import digest
        with TemporaryDirectory(dir=Path(__file__).parent) as tmp:
            dest = Path(tmp)/"previous"
            export(dest, "previous")
            self.assertEqual(digest(dest), TREES["previous"])

    def test_route_state_and_duplicate_calls(self):
        # Separate interpreter prevents an unrelated participant export from supplying modules.
        script = """
from collections import deque
from enum import Enum
from types import FunctionType
import numpy as np
from combined.policy import CombinedPolicy
from dispatch import DispatchCombined, EdgeDispatch
from training.nut_perception.scenes import environment, wire, engine
from transfer_dispatch.policy import TransferDispatchPolicy

def snapshot(x):
    if isinstance(x, np.ndarray):
        return (x.dtype.str, x.shape, x.tobytes())
    if isinstance(x, Enum):
        return x.value
    if isinstance(x, FunctionType):
        return (x.__module__,x.__qualname__)
    if isinstance(x, dict):
        return {k:snapshot(v) for k,v in x.items()}
    if isinstance(x, (tuple,list,deque)):
        return [snapshot(v) for v in x]
    if hasattr(x,'__dict__'):
        return {k:snapshot(v) for k,v in vars(x).items()
                if not (isinstance(x,DispatchCombined) and k in ('gate','edge_route'))}
    return x

eng=engine.load()
def packet(seed,size):
    env=environment(eng,seed,size)
    try:
        return wire(eng,env,seed)
    finally:
        env.close()

edge = packet(98173044,24)
m36 = packet(98173044,36)
flat = packet(98173045,24)
assert edge['images'] == m36['images'] and edge['goal'] != m36['goal']
for obs in [flat,m36,dict(edge,goal=m36['goal']),dict(edge,goal=edge['images']),
            dict(edge,instruction='Move the bolt to the tray.'),packet(98173048,24)]:
    c=EdgeDispatch()
    s=TransferDispatchPolicy()
    c.load()
    s.load()
    for step in [0,0,8]:
        p=dict(obs, step=step, episode_id='anonymous')
        assert c.act(p) == s.act(p)
        assert c.diagnostics()['gate'] != 'confirmed_edge'
        assert snapshot(c.original) == snapshot(s.original)
p=dict(edge, episode_id='first')
a=c.act(p)
assert c.diagnostics()['gate'] == 'confirmed_edge' and c.act(p) == a
p=dict(m36,episode_id='second')
assert c.act(p) == s.act(p) and c.diagnostics()['gate'] == 'outside_request'
"""
        env = dict(os.environ, PYTHONPATH=str(self.source) + os.pathsep + os.environ.get("PYTHONPATH",""))
        subprocess.run([sys.executable, "-c", script], env=env, check=True)
