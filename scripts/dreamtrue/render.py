"""RGB, normalized depth and amodal silhouette from command FK, not from observation frames."""
import ctypes as c
import os, json, time
from pathlib import Path
import numpy as np
root=Path(os.environ['dc'])
tri=np.load(root/'tri.npy')
assert tri.flags.c_contiguous and tri.dtype==np.float32
render=c.CDLL(str(root/'renderer.so')).render
render.argtypes=[c.c_void_p,c.c_int,c.c_void_p,c.c_void_p,c.c_int,c.c_void_p]
names=sum([json.loads((root/'fk'/(s+'.json')).read_text()) for s in ('train','test')],[])
out=root/'frames_fk'
signature=(root/'fk'/'commands.json').read_text()
if out.exists() and any(out.glob('*.npy')) and ((not (out/'commands.json').exists()) or (out/'commands.json').read_text()!=signature):
    raise ValueError("Use a fresh cache for changed commands")
out.mkdir(exist_ok=True)
rank=int(os.getenv('RENDER_RANK',0))
world=int(os.getenv('RENDER_WORLD',1))
assert 0<=rank<world
names=names[rank::world]
if rank==0:
    (out/'commands.json').write_text(signature)
start=time.monotonic()
total=0
if os.getenv('PROBE'):
    names=[max(names,key=lambda k:(root/'fk'/(k+'.npz')).stat().st_size)]
for i,k in enumerate(names):
    dest=out/(k+'.npy')
    if dest.exists():continue
    with np.load(root/'fk'/(k+'.npz')) as item:
        xf=np.ascontiguousarray(item['xf'],'f')
        op=np.ascontiguousarray(item['opening'],'f')
    assert xf.shape==(len(op),2,10,3,4) and op.shape[1:]==(2,)
    frames=np.empty((len(xf),240,320,4),'uint8')
    if render(tri.ctypes.data,len(tri),xf.ctypes.data,op.ctypes.data,len(xf),frames.ctypes.data):
        raise RuntimeError(k)
    counts=(frames[:,:,:,3]!=0).sum((1,2))
    assert counts[0]>0 and counts.max()<76800,k
    if not counts.min():
        # A fully empty silhouette is legal when both arms move out of the head camera.
        blank=np.flatnonzero(counts==0)
        m=xf[blank,:,:,:,3]
        zz=.6*m[...,1]-.8*m[...,2]+1.35
        x=160+358.64218*(m[...,0]+.032)/zz
        y=120+358.64218*(-.8*m[...,1]-.6*m[...,2]+.45)/zz
        inside=(x>=0)&(x<320)&(y>=0)&(y<240)&(zz>0)
        print('empty',k,len(blank),'inside',int(inside.sum()),flush=True)
        if inside.any(): raise RuntimeError(k)
    tmp=dest.with_suffix('.partial.npy')
    np.save(tmp,frames)
    tmp.replace(dest)
    total+=len(xf)
    if i%40==0 or len(names)==1:print(i,k,total,counts.min(),counts.max(),round(total/(time.monotonic()-start),2),'fps',flush=True)
print('rendered',total,'frames',flush=True)
