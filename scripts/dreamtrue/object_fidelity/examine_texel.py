"""Estimate a stable projective transform with robust inlier weights.
It only receives issued commands, estimated pose, first image and generated C.
No per-task route, identity, pose labels or scoring annotations.
"""
from emit_actor_layers import inputs_for
from frame_memory_inputs import *
from score_closed_dev import area,run as score
from common import video_write,S
import time,sys,json
def avg(z,d):return F.avg_pool2d(z,d,1,d//2,count_include_pad=False)
def grid_once(im,target):
    return F.grid_sample(im.expand(len(target),-1,-1,-1),target,mode='bicubic',align_corners=False,padding_mode='border')
def solve(A,B,w,prior):
    At=(A*w).transpose(-1,-2)
    return torch.linalg.solve(At@A+prior,At@B)
@torch.inference_mode()
def maps(im,m0,pose,net,uv,loc,w):
    # Centre of the patch is an estimate, not the ground-truth local scoring box.
    b=len(uv)
    k=net.centre
    z=torch.arange(SIDE,device=im.device,dtype=im.dtype)
    pixels=loc[:,None,None,:]+torch.stack(torch.broadcast_tensors(z[None,:],z[:,None]),2)
    ray=torch.cat(((pixels-k)/358.64218,torch.ones_like(pixels[:,:,:,:1])),3)
    p,q,rot,prob=pose.split([3,3,9,1],1)
    R=rot.reshape(b,3,3)
    normal=R@net.vertical
    u=(ray*normal[:,None,None,:]).sum(3)
    num=(normal*p).sum(1)
    planes=(num[:,None]+p.new_tensor([.0,.012,.026,.049,.074]))[:,:,None,None]/torch.where(u[:,None]>0,u[:,None].clamp_min(.12),u[:,None].clamp_max(-.12))
    flat=p[:,2,None,None,None]+p.new_tensor([-.095,-.06,-.035,-.012,0.,.022])[None,:,None,None]
    z0=p[:,2,None,None,None]
    depths=torch.cat([z0+(planes-z0).clamp(-.125,.125),flat.expand(-1,-1,SIDE,SIDE)],1)
    obj=(ray[:,None]*depths[:,:,:,:,None]-p[:,None,None,None,:]).flatten(2,3)
    src=obj@R[:,None]+q[:,None,None]
    sampled=src[:,:,:,:2]*358.64218/src[:,:,:,2:].clamp_min(.15)+k
    correspond=((uv+1)*k-.5).flatten(1,2)
    weights=w.flatten(1,2)[:,None]
    delta=correspond[:,None]-sampled
    offset=(delta*weights).sum(2,keepdim=True)/(weights.sum(2,keepdim=True)+6.)
    penalty=(delta-.95*offset).square().sum(-1,keepdim=True)
    costs=((.3+penalty).sqrt()*weights).sum((2,3))/(weights.sum((2,3)).clamp_min(1.))+.05*offset.square().sum((2,3)).sqrt()
    ids=costs.argmin(1)
    best=sampled[torch.arange(b,device=im.device),ids]
    a=(pixels-loc[:,None,None]-SIDE/2).flatten(1,2)/20.
    change=correspond-best
    # Fit a smooth affine residual for a rigid face. Keep the physical axes for nearly hidden objects.
    a=torch.cat([torch.ones_like(a[:,:,:1]),a],2)
    regular=torch.diag(im.new_tensor([4.,27.,27.]))
    f=solve(a,change,weights[:,0],regular)
    for i in range(2):
        err=(change-a@f).square().sum(2,keepdim=True)
        robust=weights[:,0]/(1.+err/5.)
        f=solve(a,change,robust,regular)
    rigid=best+a@f
    f_soft=(2*rigid+correspond)/3
    return [(u.view(b,SIDE,SIDE,2)+.5)/k-1. for u in [best,rigid,f_soft,correspond]]
@torch.inference_mode()
def enhance(net,info,C):
    im,m0,pose,tf,cmd,field=info
    x=batchval(C);dest=move_to(pose)
    source=torch.cat((im,m0),1)
    output=[[]for _ in range(3)]
    diagnostics=[]
    for t in torch.arange(len(x),device=x.device).split(10):
        with torch.autocast('cuda',torch.bfloat16):
            y,seg,uv,off,occ,warp,alpha=net(x[t],im.expand(len(t),-1,-1,-1),cmd[t],x[(t-1).clamp_min(0)],m0.expand(len(t),-1,-1,-1),pose[t],field[t])
        c=dest[t];ch=cell(c);uv=uv[ch]
        ref=patch(y,c).permute(0,3,1,2)
        mask=patch(seg.sigmoid(),c)[:,:,:,:1].permute(0,3,1,2)
        ok=patch(occ.sigmoid(),c).permute(0,3,1,2)
        w=mask*ok
        grids=maps(im,m0,pose[t],net,uv,c,w.permute(0,2,3,1))
        tex=[grid_once(source,g).clamp(0,1)for g in grids]
        for result,texel in zip(output,[tex[0],tex[1],tex[3]]):
            clip=texel[:,:3]
            diff=avg((ref-clip).abs().mean(1,keepdim=True),5)
            reliable=(1.-(diff-.069).relu()/.24).clamp(.0,1.)
            wt=(mask*ok*texel[:,3:]).clamp(0,1).sqrt()*reliable
            # preserve the inferred shading on the low band, restore the visible high band
            lower=avg(clip-ref,9)
            mapped=ref+.91*wt*(clip-ref-.47*lower)
            z=y.permute(0,2,3,1).clone();z[ch]=mapped.permute(0,2,3,1)
            result.append(byte(z))
        panel=torch.cat([ref,tex[0][:,:3],tex[1][:,:3],tex[3][:,:3],torch.cat([mask,ok,patch(alpha,c).permute(0,3,1,2)],1)],3)
        diagnostics.append(byte(panel.permute(0,2,3,1)))
    return [torch.cat(a).cpu().numpy() for a in output],torch.cat(diagnostics)
def run(probe):
    import cv2
    torch.set_num_threads(1);torch.backends.cudnn.allow_tf32=True
    system=(reader(),load_cmd('motion_first_5100'),read_response('motorFull_3200')[0],ArmRenderer(),Fields())
    net=material()
    variants=['surfaceCamera','surfaceRigid','surfaceFlow']
    labels=[v+('_test'if probe else '')for v in variants]
    for tag in labels:(root/tag).mkdir(exist_ok=False)
    selected={(q['task'],q['episode'])for q in json.loads((area/'development_inputs.json').read_text())}
    work=sorted([r for r in rows('dev')if(r['task'],r['source_episode_index'])in selected],key=length,reverse=True)
    assert len(work)==8
    for r in work[:1 if probe else 8]:
        with np.load(S/'native_dev_4000'/'raw'/(key(r)+'.npz'))as f:
            assert f['episode']==r['source_episode_index']and f['task']==r['task']
            raw=f['bgr']
        outputs,debug=enhance(net,inputs_for(r,system),raw)
        for tag,result in zip(labels,outputs):
            video_write(root/tag/(key(r)+'.mp4'),result)
        j=np.round(np.linspace(0,len(raw)-1,7)).astype(int)
        cv2.imwrite(str(root/labels[0]/(key(r)+'.png')),debug[j].flatten(0,1).cpu().numpy())
        print('sealed',key(r))
    del net,system
    for tag in labels:score(tag,probe)
if __name__=='__main__':run('--probe'in sys.argv)
