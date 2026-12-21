"""Measure motor following on eight train-dev clips after estimates are fixed."""
from infer_hand_response import *
from surface_patches import reader
from score_closed_dev import area
import json,sys,time
def errors(r,out):
    q,tr=commands(r)
    delta,(tf,opening)=out
    # Labels appear only here, after inference, for reporting errors in millimeters and pixels.
    from common import read_rows
    recorded=next(i for i in read_rows('dev')if key(i)==key(r))
    with np.load(D/recorded['reward'])as d:
        actual=d['joint_qpos'][:len(q)]
        active=d['gripper_contact_count'][:len(q),0]>0
    bases=np.concatenate([q[:,:,:6],np.repeat((-.01+.055*q[:,:,6:]).clip(0.,.04765),2,axis=2)],-1)
    # Same arm kinematics applied to ground-truth joint labels for offline comparison.
    ref,_=tracked(tr,q[:,:,6],actual-bases)
    def locations(x):
        ends=x[:,:,7:9,:,3]+.055*x[:,:,7:9,:,0]
        pos=ends@E[:,:3].T+E[:,3]
        uv=pos@K.T
        return uv[...,:2]/uv[...,2:],pos
    y,xyz=locations(ref)
    seen=((y[...,0]>0)&(y[...,0]<320)&(y[...,1]>0)&(y[...,1]<240)).all(2)
    speed=np.linalg.norm(np.diff(tr[:,:,6,:,3],axis=0,prepend=tr[:1,:,6,:,3]),axis=-1)
    moving=(speed>.0004)|(np.abs(q[:,:,6]-np.roll(q[:,:,6],1,axis=0))>.01)
    def calc(pose,v):
        estimate=locations(pose)[0]
        err=np.linalg.norm(estimate-y,axis=-1).mean(2)
        jaw=1000*np.abs(v[...,6:]-actual[...,6:]).max(2)
        return np.stack([err,jaw],2)
    return np.concatenate([calc(tr,bases),calc(tf,bases+delta),active[...,None],moving[...,None]],2)[seen]
def run(tag,probe):
    torch.set_num_threads(1)
    net,train=read_response(tag)
    keys={(a['task'],a['episode'])for a in json.loads((area/'development_inputs.json').read_text())}
    group=[r for r in rows('dev')if(r['task'],r['source_episode_index'])in keys]
    assert len(group)==8 and not set(map(key,group))&train
    camera=reader()
    stats=[]
    for i,r in enumerate(sorted(group,key=length,reverse=True)[:1 if probe else 8]):
        f,base=anchor(camera,batchval(read_video(D/r['video'],[0])),batchval(robot(r,[0])))
        sealed=predict(net,r,f,base,i==0)
        stats.append(errors(r,sealed))
    a=np.concatenate(stats)
    for title,idx in [('moving',a[:,5]>0),('holding',a[:,4]>0),('all',a[:,4]>-1)]:
        z=a[idx,:4]
        if len(z):print(title,len(z),'finger px, joint mm before/after',np.percentile(z,[50,90,95],0).round(3).tolist())
    if not probe:
        with (root/(tag+'_finger_errors.npz')).open('xb')as fp:np.savez(fp,errors=a)
if __name__=='__main__':run(sys.argv[1],'--probe'in sys.argv)

