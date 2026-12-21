"""Export URDF visual surfaces, including both moving wrist cameras."""
import os
import xml.etree.ElementTree as ET
from pathlib import Path
import numpy as np
import trimesh
path=Path(os.environ['urdf'])
root=ET.parse(path)
faces=[]
for s,arm in enumerate(('fl','fr')):
    for j,link in enumerate([arm+'_base_link']+[arm+'_link'+str(k) for k in range(1,9)]+[('left','right')[s]+'_camera']):
        v=root.find(f"link[@name='{link}']/visual")
        o=v.find('origin')
        A=trimesh.transformations.euler_matrix(*map(float,o.get('rpy').split()))
        A[:3,3]=np.fromstring(o.get('xyz'),sep=' ')
        scene=trimesh.load(path.parent/v.find('geometry/mesh').get('filename'),force='scene')
        for m in scene.dump():
            m.apply_transform(A)
            col=np.asarray(m.visual.material.main_color[:3],float)
            faces.append(np.column_stack((m.triangles.reshape(-1,9),m.face_normals,
                             np.broadcast_to([*col,s*10+j],(len(m.faces),4)))))
tri=np.concatenate(faces).astype('f')
print(tri.shape)
assert np.isfinite(tri).all()
np.save(Path(os.environ['dc'])/'tri.npy',tri)
