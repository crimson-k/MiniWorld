"""Visual reads of the current object view; every operation at t accesses generated frames <= t."""
import torch,os,numpy as np
import torch.nn.functional as F
from rgb_io import rows,key,length,read_video,robot,D
from common import S
from appearance_fk import arm_frames
from surface_patches import anchor,patches,batchval,root
from read_visible_view import ViewReader

def load_model(tag,probe=False):
    record=torch.load(root/(tag+'.pt'),map_location='cpu',weights_only=False)
    assert not (set(record['keys']) & set(map(key,rows('dev')+rows('test'))))
    if 'kinematic' in record:
        from view_landmarks import LandmarkReader
        net=LandmarkReader(record['kinematic']).eval().cuda()
    else:net=ViewReader(record['uses_arm']).eval().cuda()
    net.load_state_dict(record['weights'],strict=True)
    return net

@torch.inference_mode()
def packet(r,net):
    n=length(r)
    f=batchval(read_video(D/r['video'],[0]))
    arm=batchval(robot(r,range(n)))
    with np.load(S/'native_dev_4000'/'raw'/(key(r)+'.npz')) as source:
        assert source['episode']==r['source_episode_index']and str(source['task'])==r['task']
        x=batchval(source['bgr'])
    assert len(x)==n
    c0,r0=anchor(net,f,arm[:1])
    images=[];positions=[]
    for i in torch.arange(n,device=x.device).split(16):
        z,_,_,top=patches(net,x[i],x[(i-1).clamp_min(0)],arm[i],f.expand(len(i),-1,-1,-1),r0)
        images.append(z);positions.append(top)
    u=torch.cat(images);t=torch.cat(positions)
    cmd=torch.from_numpy(arm_frames(r,range(n))).cuda()
    return u,c0,t.float(),r0.float(),cmd

@torch.inference_mode()
def estimate(net,obs):
    x,f,top,ref,arms=obs
    def reduce(v):return F.avg_pool2d(v,2)
    images=reduce(x);initial=reduce(f)
    # Four interleaved causal streams, matching the training stride in RGB frames.
    n=len(x);ids=torch.arange(n,device=x.device)
    def run(idx):
        with torch.autocast('cuda',torch.bfloat16):
            return net(images[idx],initial,top[idx],ref,arms[idx])
    parts=[run(ids[j::4][None])for j in range(4)]
    def flatten(k):return torch.cat([p[k][0]for p in parts],0)[torch.cat([ids[j::4]for j in range(4)]).argsort()]
    return flatten(0),flatten(1),parts[0][2],flatten(3)

