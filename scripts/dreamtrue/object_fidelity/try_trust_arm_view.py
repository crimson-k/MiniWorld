"""Causal 6D camera/arm fusion on the entire dev split. Only the offline audit reads physical labels."""
from trust_arm_view import *
from sample_actor_view import *
from predict_render_pose import root,commands,response_motion,predict
import sys,time
def controller(tag,probe=False):
    state=torch.load(root/(tag+'.pt'),weights_only=False,map_location='cpu')
    assert set(state['keys'])<=set(map(key,rows('fit')))
    if not probe:assert len(state['keys'])==432
    model=Fusion().cuda().eval()
    model.load_state_dict(state['model'])
    return model
def filter_pose(model,p,vision,arm,conf,dt):
    out=torch.empty_like(vision)
    for j in range(dt):
        a=torch.arange(j,len(p),dt,device=p.device)
        if j:a=torch.cat([a.new_zeros(1),a])
        y=model(p[None,a],vision[None,a],arm[None,a],conf[None,a])[0]
        out[a]=y[0]
    return out
@torch.inference_mode()
def run(tags,probe):
    torch.set_num_threads(1)
    locator=reader();motor=read_response("motorFull_3200")[0]
    models={k:controller(k,probe)for k in tags}
    keys=[(k,dt,root/(k+'_dt'+str(dt)+('_trial'if probe else '')))for k in tags for dt in (1,4)]
    for k,dt,folder in keys:folder.mkdir(exist_ok=False)
    work=sorted(rows('dev'),key=length,reverse=True)
    t=time.monotonic()
    for j,r in enumerate(work[:1 if probe else 48]):
        src=root/'followPhoto_2100_pose'
        im=batchval(read_video(D/r['video'],[0]))
        ref,top=anchor(locator,im,batchval(robot(r,[0])))
        q,fk=commands(r)
        delta=predict(motor,r,ref,top)[0]
        arm=torch.from_numpy(response_motion(q,fk,delta)).cuda()
        sensor=torch.from_numpy(np.load(src/(key(r)+'.npy'))).cuda()
        with np.load(src/(key(r)+'.npz')) as f:
            base=torch.from_numpy(f['prior']).cuda()
            quality=torch.from_numpy(f['quality'][-1]).cuda()
            certainty=torch.cat([quality,quality.new_full(quality.shape,float(f['error']))],1)
        for k,dt,folder in keys:
            a=filter_pose(models[k],base,sensor,arm,certainty,dt)
            if j==0:
                split=len(a)//2
                b=filter_pose(models[k],base[:split],sensor[:split],arm[:split],certainty[:split],dt)
                diff=(b-a[:split]).abs().max()
                assert float(diff)<.00005
                print(k,dt,'causal',float(diff))
            assert torch.isfinite(a).all()
            np.save(folder/(key(r)+'.npy'),a.cpu().numpy(),allow_pickle=False)
    print('complete',time.monotonic()-t)
if __name__=='__main__':run([k for k in sys.argv[1:]if k!='--probe'],'--probe'in sys.argv)

