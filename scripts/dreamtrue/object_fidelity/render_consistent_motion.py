"""Development-only evaluation. One causal estimate of the object's transform shared
by the first layer renderer and the point renderer. Robot motion remains command driven.
No masks, assets or true poses are loaded. The offline evaluator runs only after export.
"""
from apply_registered_colour import *
from read_contact_motion import model as coupling, observe as near_fingers,estimate,FingerField
from render_burst_motion import prepare,track
from pose_correspondences import center as reframe
from collect_command_palette import store,src
from rgb_io import sha,pred
@torch.inference_mode()
def get_motion(pack,trace,kit,probe=False):
    physics,finger,model=kit
    old=pack[5]
    local=prepare(pack,physics)
    photo=trace[0]
    torch.set_float32_matmul_precision('highest')
    h=near_fingers(pack,trace,local,finger)
    motion,contact,trust=estimate(model,h)
    if probe:
        t=len(photo)//2
        prev=estimate(model,tuple(z[:,:t] for z in h[:-1])+(h[-1],))[0]
        err=(prev-motion[:t]).abs().max().item()
        print('causal probe',err)
        assert err<.0001
    torch.set_float32_matmul_precision('high')
    return {'sharedGeom':photo,'sharedGrip':motion,'lastGrip':motion,'bothBase':photo}
def kit():
    return track('slipFitphysical_4300'),FingerField().cuda().eval(),coupling('contactObserved_8800')
def emission(first,raw,info,top,ref,pose):
    im,m0,old,tf,cmd,field=info
    # The layer renderer and point renderer use different object reference centres.
    # Applying the same SE(3) transform to both centres preserves their registration.
    camera=reframe(pose,old[:,3:6])
    camera[:,15]=old[:,15]
    y,x,uv,q=observe(first,raw,torch.cat([raw[:1],raw[:-1]]),(im,m0,camera,tf,cmd,field),top)
    g=torch.zeros(len(y),device='cuda',dtype=torch.long)
    return y,(x,uv,g,byte(ref),q.float(),camera,top.float(),tf,g[:1],torch.tensor([len(y)],device='cuda'))

def recast(inputs,pack,trace,t,motions):
    net,actor,prior,splat,raw,info,top,ref=inputs
    if t=='bothBase':
        return emit(net,pack,prior,trace,splat)
    j=motions[t]
    projected=reframe(j,trace[0][:,3:6])
    rebuilt=pack if t=='lastGrip'else emission(actor,raw,info,top,ref,j)
    return emit(net,rebuilt,prior,(projected,*trace[1:]),splat)
def run(step,tags,probe,full):
    from score_closed_dev import area
    torch.set_num_threads(1);torch.set_float32_matmul_precision("high");torch.backends.cudnn.allow_tf32=True
    model=restore("associagram_3200");actor=base_model();sysm=suite()
    prior=canvas("litArmatlas_4200");splat=pointModel('pointFine_14600')
    form=kit()
    dev=sorted(rows('dev'),key=length,reverse=True)
    if full:
        from score_development_full import run as score
        assert len(dev)==48
    else:
        from score_closed_dev import run as score
        ids={(w["task"],w["episode"])for w in json.loads((area/'development_inputs.json').read_text())}
        dev=[r for r in dev if (r["task"],r["source_episode_index"])in ids]
        assert len(dev)==8
    suffix='_joint'+step+('_dev48'if full else '')+('_probe'if probe else '')
    for tag in tags:(root/(tag+suffix)).mkdir(exist_ok=False)
    start=time.monotonic()
    with torch.inference_mode():
        for j,r in enumerate(dev[:1 if probe else len(dev)]):
            packet,trace=frozen(r,step)
            motions=get_motion(packet[1],trace,form,probe)
            im,m0,pose,tf,cmd,field=info=inputs_for(r,sysm)
            ref,top=anchor(sysm[0],im,batchval(robot(r,[0])))
            assert torch.equal(top.float(),packet[1][6])
            f=store(step)/(key(r)+'.npz')
            rec=json.loads(f.with_suffix('.json').read_text())
            assert rec['reference']==sha(pred(src(step),r))and rec['observed']==sha(f)
            with np.load(f)as p:raw=batchval(p['bgr'])
            assert raw.shape[0]==length(r)
            inp=(model,actor,prior,splat,raw,info,top,ref)
            for tag in tags:
                video_write(root/(tag+suffix)/(key(r)+'.mp4'),recast(inp,packet,trace,tag,motions))
            if j%4==0:print('dev',j,key(r),round(time.monotonic()-start,2),torch.cuda.max_memory_reserved()//1048576)
            del packet,trace,raw,inp,info,motions
    del form,splat,actor,sysm,prior,model
    for tag in tags:
        print(tag+suffix);score(tag+suffix,probe)
if __name__=='__main__':run(sys.argv[1],[t for t in sys.argv[2:]if not t.startswith('--')],'--probe'in sys.argv,'--full'in sys.argv)

