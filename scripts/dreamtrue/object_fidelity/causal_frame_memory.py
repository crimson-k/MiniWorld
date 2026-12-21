"""Inference on full videos. GT crops, visibility, annotations are never inputs."""
from frame_memory_inputs import *
from video_memory import VideoMemory

def restore(tag,trial):
    weights=torch.load(root/(tag+'.pt'),map_location='cpu',weights_only=False)
    assert set(map(key,rows('fit')))==set(weights['keys'])
    assert not set(map(key,rows('dev')+rows('test')))&set(weights['keys'])
    net=VideoMemory(weights['enabled']).cuda().eval().to(memory_format=torch.channels_last)
    net.load_state_dict(weights['params'])
    return net

@torch.inference_mode()
def scene_memory(net,context,verify=False):
    observations,flow,origin,scene=context
    x=observations.permute(0,3,1,2).float()/255.
    diff=flow.permute(0,3,1,2).float()/64.
    off=(origin-torch.cat([origin[:1],origin[:-1]],0)).float()
    memory=None
    def split_output(src,vel,offset,q):
        with torch.autocast('cuda',torch.bfloat16):
            pred,q=net(src[:,None],vel[:,None],offset[:,None],q)
        return pred[0].squeeze(1),q
    out=[]
    for i in range(0,len(x),20):
        span=slice(i,i+20)
        rgb,memory=split_output(x[span],diff[span],off[span],memory)
        out.append(rgb)
        if verify and i==0:
            alt=x[:20].clone()
            alt[10:]=0.
            test,_=split_output(alt,diff[:20],off[:20],None)
            err=(test[:10]-rgb[:10]).abs().max().item()
            assert err==0,err
            print('altered completed inputs after frame 9; max earlier difference',err)
    u=torch.cat(out)
    assert torch.isfinite(u).all()
    a=torch.arange(SIDE,device=x.device)
    edge=(torch.minimum(a,SIDE-1-a)/9.).clamp(0,1)
    blend=edge[:,None]*edge[None,:]
    full=scene.clone()
    full[cell(origin)]+=((u-x[:,:3])*blend).permute(0,2,3,1)
    return byte(full).cpu().numpy()

