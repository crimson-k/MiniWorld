"""Development ablation. Decode a learned appearance volume after a causal motion proposal.
No scene labels, object IDs, teacher pose or future frames enter the image graph.
"""
from emit_light_surface import align_observation,load_stack
from fit_first_image import VisualPrior,coordinate
from sample_actor_view import *
from surface_patches import root
def position(poses,initial):
    k,p,B,_,err=initial
    Q=poses[:,3:6]
    R=poses[:,6:15].view(-1,3,3)
    q=poses[:,:3]+(R@(p-Q)[:,:,None]).squeeze(2)
    return k.expand(len(q)),q,R@B
def hypothesis(model,pose,ref,top):
    torch.set_float32_matmul_precision("highest")
    state=model.match(ref,top,pose[0,3:6])
    ids,P,R=position(pose,state)
    return state,ids,P,R
def observation(model,ids,P,R,origin,n=128):
    x = coordinate(n,128,P.device)
    rows=[]
    for j in torch.arange(len(P),device=P.device).split(8):
        y=model.render(ids[j],P[j],R[j],x[None]+origin[j,None].float(),80)
        rows.append(y.view(-1,n,n,5))
    return torch.cat(rows)
def write(cert,origin,y,predicted):
    result=y.permute(0,2,3,1).clone()
    a,b,c=addr(origin)
    result[a,b,c]=result[a,b,c]+cert*(predicted-result[a,b,c])
    assert torch.isfinite(result).all()
    return result.clamp(0,1).mul_(255).round_().byte().cpu().numpy()
@torch.no_grad()
def mix(model,packet,method):
    y,patch,uv,origin,pose,ref,top=packet
    state,ids,P,R=hypothesis(model,pose,ref,top)
    projected=observation(model,ids,P,R,origin)
    torch.set_float32_matmul_precision("high")
    obs=patch.float()/255.
    data,a,d=projected.split([3,1,1],-1)
    rgb=(data/a.clamp_min(.04)).clamp(0,1)
    depth=d/a.clamp_min(.04)
    fore=obs[:,:,:,3:4]
    cover=obs[:,:,:,11:12]
    z=(obs[:,:,:,12:13]+256.*obs[:,:,:,13:14])*255./32768.
    unknown=cover*torch.sigmoid((depth-z+.007)*250.)
    # Choose how much detail can be retained from the inferred appearance in this frame.
    def blur(x,k):
        return F.avg_pool2d(x.permute(0,3,1,2),k,1,k//2,count_include_pad=False).permute(0,2,3,1)
    match=(a*fore).sum((1,2,3))*2./(a+fore).sum((1,2,3)).clamp_min(1.)
    reliability=((.41-state[-1])/.23).clamp(0.,1.)
    weight=(1.-unknown)*a*fore*reliability*((match[:,None,None,None]-.38)/.29).clamp(0.,1.)
    if method=='surface':
        result=write(.68*weight,origin,y,rgb)
    elif method=='finish':
        smooth=blur(data,7)/blur(a,7).clamp_min(.07)
        final=obs[...,:3]+.75*(rgb-smooth)-.2*(obs[...,:3]-blur(obs[...,:3],5))
        result=write(weight,origin,y,final)
    else:raise ValueError(method)
    print('portrait',int(state[0]),round(float(state[-1]),3),'overlap',round(float(match.mean()),3))
    return result,pose.cpu().numpy()
def render_outputs(models,nets,r,data):
    packet=align_observation(models,r,data)
    for tag,(net,method) in nets.items():yield tag,mix(net,packet,method)
from common import S,video_write
from score_closed_dev import run as score,area
import json,sys,time
from torch.nn import functional as F
def run(tags,probe):
    torch.set_num_threads(1)
    torch.backends.cudnn.allow_tf32=True
    torch.backends.cuda.matmul.allow_tf32=True
    models=load_stack(probe)
    priors={tag:VisualPrior(tag)for tag in tags}
    nets={tag+'_'+method+('_pilot'if probe else ''):(net,method)for tag,net in priors.items()for method in ['surface','finish']}
    for tag in nets:(root/tag).mkdir(exist_ok=False)
    items={(z['task'],z['episode'])for z in json.loads((area/'development_inputs.json').read_text())}
    work=sorted([r for r in rows('dev')if (r['task'],r['source_episode_index'])in items],key=length,reverse=True)
    assert len(work)==8
    start=time.monotonic()
    for r in work[:1 if probe else 8]:
        with np.load(S/'native_dev_4000'/'raw'/(key(r)+'.npz'))as src:
            assert src['episode']==r['source_episode_index']and str(src['task'])==r['task']
            data=src['bgr']
        assert len(data)==length(r)
        for tag,(frame,pose) in render_outputs(models,nets,r,data):
            video_write(root/tag/(key(r)+'.mp4'),frame)
            np.save(root/tag/(key(r)+'.npy'),pose,allow_pickle=False)
        print('sealed',key(r),round(time.monotonic()-start,1))
    del models
    for tag in list(nets):
        score(tag,probe)
        print('variant',tag)
if __name__=='__main__':run([a for a in sys.argv[1:]if a!='--probe'],'--probe'in sys.argv)

