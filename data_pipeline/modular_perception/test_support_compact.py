import json
from hashlib import sha256
from pathlib import Path
import tempfile
import unittest
import numpy as np
from data_pipeline.modular_perception.support_compact import read_source,attach_host_roles
from data_pipeline.modular_perception.support_relabel import VisualMeshes

class CompactSupportTests(unittest.TestCase):
    def test_records_and_task_are_bound_by_source_manifest(self):
        with tempfile.TemporaryDirectory() as path:
            root=Path(path);records=b'[{"parent_id":"p"}]';task=b'{"goals":[]}'
            (root/'records.json').write_bytes(records);(root/'task.json').write_bytes(task)
            manifest=json.dumps(dict(files={'records.json':sha256(records).hexdigest(),'task.json':sha256(task).hexdigest()})).encode()
            (root/'manifest.json').write_bytes(manifest)
            found,rows,goals=read_source(str(root),sha256(manifest).hexdigest())
            self.assertEqual(rows['p']['parent_id'],'p');self.assertEqual(goals['goals'],[])
            read_source.cache_clear();(root/'task.json').write_text('{"goals":[{}]}')
            with self.assertRaisesRegex(ValueError,'task metadata changed'):
                read_source(str(root),sha256(manifest).hexdigest())
    def test_post_orientation_and_contact_identity(self):
        upright=[[0.,0.,1.],[0.,1.,0.],[-1.,0.,0.]]
        rows=[dict(host_name='bolt',host_world_rotation=upright,class_name='bolt_post'),
              dict(host_name='clutter',host_world_rotation=np.eye(3).tolist(),class_name='bolt_post')]
        attach_host_roles(rows,{'goals':[{'part':'washer','on':'bolt'}]})
        self.assertEqual(rows[0]['physical_orientation'],'upright_tip_up')
        self.assertTrue(rows[0]['goal_contact_host'])
        self.assertEqual(rows[1]['physical_orientation'],'lying')
        self.assertFalse(rows[1]['goal_contact_host'])
    def test_mesh_ray_depth_returns_first_surface(self):
        class Mesh(VisualMeshes):
            def triangles(self,name):
                v=np.array([[-1.,-1.,2.],[-1.,-1.,4.]])
                return v,np.array([[2.,0.,0.]]*2),np.array([[0.,2.,0.]]*2)
        mesh=object.__new__(Mesh)
        self.assertEqual(mesh.ray_depth('host',np.zeros(3),np.array([0.,0.,1.])),2.)
        self.assertIsNone(mesh.ray_depth('host',np.zeros(3),np.array([0.,0.,-1.])))

if __name__=='__main__':unittest.main()
