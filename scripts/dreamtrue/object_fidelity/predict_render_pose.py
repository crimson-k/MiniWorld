"""Run learned camera updates against the C prediction. No test annotation keys are required."""
import os,sys,time,json
from sample_actor_view import *
from pose_correspondences import VisualPrior,center,apply,PoseFit
from surface_patches import root
from infer_hand_response import predict
from contact_physics import commands,response_motion
from score_closed_dev import area
def load(tag,probe=False):
    record=torch.load(root/(tag+'.pt'),weights_only=False,map_location='cpu')
    assert record['volume']=='softPhotos'
    assert set(record['keys'])<=set(map(key,rows('fit')))
    if not probe:assert len(record['keys'])==432
    model=PoseFit(record['kind']).eval().cuda().to(memory_format=torch.channels_last)
    model.load_state_dict(record['weight'])
    return model
@torch.inference_mode()
def observed(support,r,raw,model):
    actor,controls=support
    y,patch,uv,origin,pose,ref,top=deploy(actor,controls,r,raw)
    torch.set_float32_matmul_precision("highest")
    code,p,b,_,error=model.match(ref,top,pose[0,3:6])
    tau=(.53-error).clamp(0.,.23)/.23
    fixed=center(pose,pose[:,3:6]*(1.-tau)+p[None]*tau)
    torch.set_float32_matmul_precision("high")
    correction=predict(controls[2],r,ref,top)[0]
    q,F=commands(r)
    arm=torch.from_numpy(response_motion(q,F,correction)).cuda()
    return (y,patch,uv,origin,fixed,ref,top),(code.expand(len(pose)),b.expand(len(pose),3,3),error.expand(len(pose))),arm
@torch.no_grad()
def solve_pose(net,model,data):
    inp,first,arm=data
    y,patch,uv,origin,pose,*_=inp
    steps=[];confidence=[]
    for i in torch.arange(len(pose),device='cuda').split(20):
        with torch.autocast('cuda',torch.bfloat16):
            images=patch[i].permute(0,3,1,2).float()/255.
            results=apply(net,model,images,pose[i],origin[i].float(),tuple(k[i]for k in first),arm[i])
            steps.append(torch.stack([a[0] for a in results]))
            confidence.append(torch.stack([a[1]for a in results]))
    return torch.cat(steps,1),torch.cat(confidence,1)
def run(tags,probe):
    torch.set_num_threads(1);torch.set_float32_matmul_precision("high")
    models=(base_model(),suite())
    fields=VisualPrior('softPhotos')
    nets={t+'_pose'+('_trial'if probe else ''):load(t,probe)for t in tags}
    for t in nets:(root/t).mkdir(exist_ok=False)
    work=sorted(rows('dev'),key=length,reverse=True)
    assert len(work)==48
    t=time.monotonic()
    for i,r in enumerate(work[:1 if probe else 48]):
        with np.load(S/'native_dev_4000'/'raw'/(key(r)+'.npz'))as f:
            assert f['task']==r['task'] and f['episode']==r['source_episode_index']
            raw=f['bgr']
        assert length(r)==len(raw)
        packet=observed(models,r,raw,fields)
        for tag,net in nets.items():
            seq,conf=solve_pose(net,fields,packet)
            p=seq[-1].cpu().numpy()
            assert np.isfinite(p).all()
            np.save(root/tag/(key(r)+'.npy'),p,allow_pickle=False)
            with (root/tag/(key(r)+'.npz')).open('xb')as out:
                np.savez(out,prior=packet[0][4].cpu().numpy(),one=seq[0].cpu().numpy(),quality=conf.cpu().numpy(),estimate=int(packet[1][0][0]),view=packet[1][1][0].cpu().numpy(),error=float(packet[1][2][0]))
        if i%6==0:print(i,key(r),round(time.monotonic()-t,3),torch.cuda.max_memory_reserved()//1048576)
    print('finished',len(work)if not probe else 1,round(time.monotonic()-t,3))
if __name__=='__main__':run([a for a in sys.argv[1:]if a!='--probe'],'--probe'in sys.argv)

