"""Measurements on completed clips only. Inputs to the generator remain sealed.
Check how much the frozen pose predictor explains the remaining same-frame gap.
"""
from score_development_full import *
from common import E,D,S,bgr,read_rows as detailed
from audit_preview_limit import phases
from seal_command_input import directory
import scipy.spatial.transform as tr
from torch.nn import functional as F
import cv2
def project(a):
    return a[...,:2]*358.64218/a[...,2:].clip(.1)
def angle(m):
    return np.degrees(np.arccos(np.clip((np.trace(m,axis1=-2,axis2=-1)-1.)*.5,-1.,1.)))
def benchmark(step,probe):
    torch.set_num_threads(1);cv2.setNumThreads(1)
    torch.backends.cuda.matmul.allow_tf32=False;torch.backends.cudnn.allow_tf32=False
    net=enc.network(os.environ['dino_code'],Path(os.environ['diroot'])/'model.safetensors')
    study='exposureLearndisturbed_5200_rawB'+step+'_dev48'
    records=json.loads((root/study/'summary.json').read_text())
    assert len(records)==48
    table={(r['task'],r['episode']):r for r in records}
    pool=sorted(detailed('dev'),key=nframes,reverse=True)
    det={}
    for j,r in enumerate(pool[:1 if probe else 48]):
        h=key(r);n=nframes(r);label=table[(r['task'],r['source_episode_index'])]
        with np.load(directory(step)/(h+'.npz'))as f:
            u=f['arr_11'];B=f['arr_13'][0]
        with np.load(D/r['reward'])as f:
            pose=f['object_pose'][:n,0]
        first=pose[:1,:3]@E[:,:3].T+E[:,3]
        ctr=pose[:,:3]@E[:,:3].T+E[:,3]
        orientation=E[:,:3]@tr.Rotation.from_quat(pose[:,[4,5,6,3]]).as_matrix()
        relative=orientation@orientation[0].T
        init=angle(B@orientation[0].T)
        rhat=u[:,6:15].reshape(-1,3,3)
        points=np.concatenate([np.eye(3),-np.eye(3)])*.035+first
        target=ctr[:,None,:]+(points[None,:,:]-first)@relative.transpose(0,2,1)
        y=u[:,:3][:,None]+(points[None,:,:]-u[:,3:6][:,None])@rhat.transpose(0,2,1)
        rot=angle(rhat@relative.transpose(0,2,1))
        error=np.linalg.norm(project(y)-project(target),axis=2).mean(1)
        trans=np.linalg.norm(project(ctr)-project(u[:,:3]+(rhat@(first-u[:,3:6])[...,None])[...,0]),axis=1)
        with np.load(area/'development48'/(h+'.npz'))as c:
            v=c['valid'];co=c['crops'];g=c['gt']
        f,_=extract(net,label,co,v)
        paired=F.cosine_similarity(f.double(),torch.from_numpy(g).double(),dim=1).numpy()
        assert abs(np.mean(paired[v])-label['scores']['same_frame'])<.0001
        m=phases(r)
        move=(m['moved_clear']|m['moved_obscured'])&v
        a=np.stack([paired,error,rot,trans],1)
        det[h]=dict(task=r['task'],idx=r['source_episode_index'],initial=float(init),data=a[move].tolist())
        if j%12==0:print('count',j,'size',torch.cuda.max_memory_reserved()//1048576)
    for name in ['all',*sorted(set(r['task']for r in det.values()))]:
        data=[r for r in det.values()if r['task']==name or name=='all']
        f=np.array([r['initial']for r in data])
        u=np.asarray([x for r in data for x in r['data']])
        if not len(u): continue
        print(name,len(u),'initial',np.round(np.median(f),2),'median',np.round(np.median(u,0),4),'p90',np.round(np.percentile(u[:,1:],90,0),3))
        if name=='all':
            for low,high in ((0.,.5),(.5,1.),(1.,2.),(2.,4.),(4.,8.),(8.,9999.)):
                z=u[(u[:,1]>=low)&(u[:,1]<high)];print(low,len(z),np.round(z.mean(0),5) if len(z)else [])
    if not probe:
        with (root/('paired_motion_gap_'+step+'.json')).open('x')as f:json.dump(det,f)
if __name__=='__main__':benchmark(sys.argv[1],'--probe'in sys.argv)

