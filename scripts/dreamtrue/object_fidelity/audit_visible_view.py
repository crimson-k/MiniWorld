"""Score sealed visual estimates against camera-frame pose only after inference."""
from causal_view_infer import *
from surface_patches import reader
from common import read_rows,nframes,E,K
from pathlib import Path
from scipy.spatial.transform import Rotation
import json,sys,time
area=Path(os.environ['localdir'])

def errors(r,out):
    center,orient,seed,quality=[t.float().cpu().numpy()for t in out]
    with np.load(D/r['reward'])as gt:
        pose=gt['object_pose'][:len(center),0].astype('f')
        visible=gt['object_pixels'][:len(center),0]>=128
    P=pose[:,:3]@E[:,:3].T+E[:,3]
    R=E[:,:3]@Rotation.from_quat(pose[:,[4,5,6,3]]).as_matrix()
    dR=R@R[0].T
    moved=(np.linalg.norm(P-P[0],axis=-1)+.04*Rotation.from_matrix(dR).magnitude())>.002
    def project(v):
        pt=v@K.T
        return pt[:,:2]/pt[:,2:].clip(.1)
    uv=np.linalg.norm(project(center)-project(P),axis=1)
    deg=Rotation.from_matrix(orient@dR.transpose(0,2,1)).magnitude()*180./np.pi
    dist=np.linalg.norm(center-P,axis=1)*1000
    dz=abs(center[:,2]-P[:,2])*1000
    conf=1/(1+np.exp(-quality))
    return np.stack([uv,deg,dist,dz,conf,moved,visible],1)
def run(tags,probe):
    torch.set_num_threads(1)
    torch.backends.cudnn.allow_tf32=True
    torch.set_float32_matmul_precision('high')
    ids={(r['task'],r['episode'])for r in json.loads((area/'development_inputs.json').read_text())}
    chosen=[r for r in read_rows('dev')if (r['task'],r['source_episode_index'])in ids]
    assert len(chosen)==8
    creator=reader()
    nets={name:load_model(name)for name in tags}
    values={name:{}for name in tags}
    t=time.monotonic()
    for r in sorted(chosen,key=nframes,reverse=True)[:1 if probe else 8]:
        x=packet(r,creator)
        outputs={tag:estimate(net,x)for tag,net in nets.items()}
        if probe or len(chosen)==8 and not values[tags[0]]:
            n=128
            # Keep shapes fixed to avoid changes in rounding between different CUDA kernels.
            def poison(v):
                y=v.clone();y[n:]=torch.flip(y[n:],(0,));return y
            smaller=poison(x[0]),x[1],poison(x[2]),x[3],poison(x[4])
            for k,net in nets.items():
                partial=estimate(net,smaller)
                gaps=[float((a[:n]-b[:n]).abs().max())for a,b in zip(partial,outputs[k])]
                print('future swap, same-size prefix',k,gaps)
                assert max(gaps)<1e-6
        for tag,rec in outputs.items():values[tag][key(r)]=errors(r,rec)
        print('dev',key(r),nframes(r),round(time.monotonic()-t,2))
    for tag in tags:
        arr=np.concatenate(list(values[tag].values()),0)
        for i in (0,1):
            a=arr[(arr[:,5]==i)&(arr[:,6]==1)]
            if len(a):
                print(tag,i,len(a),'median [center px, angle deg, xyz mm, z mm, confidence]',np.median(a,0)[:5].round(3),'within4px10deg',round(float(((a[:,0]<4)&(a[:,1]<10)).mean()),4))
        if not probe:
            with (root/(tag+'_view_errors.npz')).open('xb')as f:np.savez(f,**values[tag])
if __name__=='__main__':run([x for x in sys.argv[1:]if x!='--probe'],'--probe'in sys.argv)

