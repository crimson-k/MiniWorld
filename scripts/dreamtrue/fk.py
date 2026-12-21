"""Forward kinematics on dual-arm joint targets. No measured poses or RGB."""
import hashlib, os, json
from pathlib import Path
import xml.etree.ElementTree as ET
import numpy as np
from scipy.spatial.transform import Rotation
import pyarrow.parquet as pq

def vec(s):
    return np.fromstring(s, sep=' ')

def xyzr(node):
    return vec(node.get('xyz')), Rotation.from_euler('xyz', vec(node.get('rpy'))).as_matrix()

def forward_commands(urdf,commands):
    n=len(commands)
    assert commands.shape==(n,14) and np.isfinite(commands).all()
    a=commands.reshape(n*2,7)
    root = ET.parse(urdf)
    joints = {j.get('name'):j for j in root.findall('joint')}
    chains = [[joints[arm + ('_joint'+str(i) if i else '_base_joint')] for i in range(9)] for arm in ['fl','fr']]
    A,B,U = [],[],[]
    for pair in zip(*chains):
        orig, rot = zip(*(xyzr(j.find('origin')) for j in pair))
        A.append(np.tile(orig,(n,1)))
        B.append(np.tile(rot,(n,1,1)))
        U.append(np.tile([vec(j.find('axis').get('xyz')) for j in pair],(n,1)))
    mat = Rotation.from_euler('z',np.pi/2).as_matrix()
    origin = A[0] @ mat.T + [0,-.65,0]
    start = mat @ B[0]
    def mv(m,v):
        return (m @ v[...,None])[...,0]
    def forward(q):
        p,R = origin,start
        axis, positions, transforms = [],[],[(p,R)]
        for i in range(1,7):
            p = p + mv(R,A[i])
            R = R @ B[i]
            positions.append(p)
            axis.append(mv(R,U[i]))
            R = R @ Rotation.from_rotvec(q[:,i-1,None]*U[i]).as_matrix()
            transforms.append((p,R))
        return p,R,np.stack(axis,1),np.stack(positions,1),transforms
    p,R,_,_,xf=forward(a[:,:6])
    opening=a[:,6]
    if not ((0<=opening)&(opening<=1)).all():
        raise ValueError("Invalid commanded opening")
    # Robot.set_gripper uses -0.010 .. 0.045 m. Clamp at finger joint limits.
    distance=np.clip(-.01+.055*opening,0,.04765)
    for k in (7,8):
        xf.append((p+mv(R,A[k]+mv(B[k],U[k])*distance[:,None]),R@B[k]))
    camera_joints = [joints[k+'_camera_joint'].find('origin') for k in ['left','right']]
    trans,rot=zip(*(xyzr(x) for x in camera_joints))
    xf.append((p+mv(R,np.tile(trans,(n,1))),R@np.tile(rot,(n,1,1))))
    matrices=[np.concatenate((m,x[:,:,None]),axis=-1) for x,m in xf]
    return np.stack(matrices,axis=1).reshape(n,2,10,3,4).astype('f'), opening.reshape(n,2).astype('f')

def export(src,urdf,out):
    assert json.loads((src/'stat.json').read_text()).get('action_type')=='robotwin_joint_commands_v2'
    manifest={'stats':hashlib.sha256((src/'stat.json').read_bytes()).hexdigest(),'actions':{}}
    out.mkdir(exist_ok=True,parents=True)
    for split in ('train','test'):
        names=[]
        for row in map(json.loads,(src/f'metadata_{split}.jsonl').read_text().splitlines()):
            k=row['task']+'__'+str(row['episode_index'])
            if k in names:
                continue
            p=src/row['action']
            actions=np.stack(pq.read_table(p,columns=['action'])['action'].to_pylist())
            assert len(actions)==row['raw_length']
            xf,opening=forward_commands(urdf,actions)
            np.savez(out/(k+'.npz'),xf=xf,opening=opening)
            manifest['actions'][k+'.npy']=hashlib.sha256(p.read_bytes()).hexdigest()
            names.append(k)
        (out/(split+'.json')).write_text(json.dumps(names))
    (out/'commands.json').write_text(json.dumps(manifest,sort_keys=True))

if __name__=='__main__':
    export(Path(os.environ['data']),os.environ['urdf'],Path(os.environ['dc'])/'fk')
