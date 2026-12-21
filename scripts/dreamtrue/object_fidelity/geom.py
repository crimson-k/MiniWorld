"""GT mask production only. Projects labelled triangle depth for training loss and offline scoring.
No texture loading. This module must never be imported by inference.
"""
from common import *
import struct,ctypes,subprocess,tempfile
from scipy.spatial.transform import Rotation
from functools import lru_cache

@lru_cache(maxsize=1)
def rasterizer():
    with tempfile.TemporaryDirectory(prefix='gt_depth_') as temp:
        so=P(temp)/'depth.so'
        subprocess.run(['g++','-O3','-fPIC','-shared','-o',str(so),str(P(__file__).with_name('supervision_depth.cpp'))],check=True)
        f=ctypes.CDLL(str(so)).rast
        f.restype=None
        return f

@lru_cache(maxsize=32)
def asset_mesh(asset):
    cat,num=asset.split('/')
    home=P(os.environ['objs'])/cat
    meta=json.load(open(home/f'model_data{num[4:]}.json'))
    f=open(home/'visual'/(num+'.glb'),'rb');f.seek(12);sz,_=struct.unpack('<II',f.read(8));g=json.loads(f.read(sz)); f.read(8);blob=f.read()
    def view(i):
        v=g['bufferViews'][i];off=v.get('byteOffset',0)
        return memoryview(blob)[off:off+v['byteLength']]
    def array(i):
        a=g['accessors'][i]
        return np.frombuffer(view(a['bufferView']),{5126:'<f4',5123:'<u2',5125:'<u4'}[a['componentType']],offset=a.get('byteOffset',0)).reshape(a['count'],-1)
    node=next(n for n in g['nodes'] if 'mesh' in n)
    prim,=g['meshes'][node['mesh']]['primitives']
    vertices=Rotation.from_quat(node.get('rotation',[0,0,0,1])).apply(array(prim['attributes']['POSITION']))*meta['scale']
    return vertices.astype(np.float32),array(prim['indices']).ravel().reshape(-1,3).astype(np.int32)

def raster(v,f,K,E,center,rot,scale):
    camera=(v@rot.T+center)@E[:,:3].T+E[:,3]
    p=camera@K.T
    p[:,:2]=(p[:,:2]/p[:,2:]+.5)*scale-.5
    p=np.ascontiguousarray(p,np.float32)
    f=np.ascontiguousarray(f,np.int32)
    h,w=240*scale,320*scale
    z=np.zeros((h,w),np.float32)
    ptr=lambda a:ctypes.c_void_p(a.ctypes.data)
    rasterizer()(len(f),ptr(f),ptr(p),ptr(z),w,h)
    return z[scale//2::scale,scale//2::scale].copy()

def rotation(q):return Rotation.from_quat(q[..., [1,2,3,0]]).as_matrix().astype(np.float32)
def render_gt(r,ids,scale=1):
    if r['split'] not in ('train','test'):raise ValueError('Expected a labelled dataset row')
    source=json.loads((D/r['annotation']).read_text())['source']
    v,f=asset_mesh(source['asset_ids'][0])
    with np.load(D/r['reward']) as a:
        poses=a['object_pose'][ids,0].astype(np.float32)
        assert np.allclose(a['K'],K,atol=1e-4) and np.allclose(a['E'],E,atol=1e-5)
    z=[np.uint16(1000*raster(v,f,K,E,center,rot,scale)+.5) for center,rot in zip(poses[:,:3],rotation(poses[:,3:]))]
    # Preserve the existing cache offsets for vis/full (7,8); former texture channels are empty.
    return np.zeros((len(ids),240,320,3),np.uint8),np.stack(z),poses

def visible(depth,arm):
    return ((depth>0)&((arm==0)|(depth.astype('float32')<arm.astype('float32')*(1000/170)-2)))
