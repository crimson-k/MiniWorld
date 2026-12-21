"""8-video diagnostic of a second legal generated prior vs the single prior renderer. No observations beyond t=0."""
from emit_actor_layers import *
from rgb_io import pred, O
def independent_priors(r):
    with np.load(S/'native_dev_4000'/'raw'/(key(r)+'.npz'))as z:
        assert z['task']==r['task'] and z['episode']==r['source_episode_index'] and len(z['bgr'])==length(r)
        c=z['bgr']
    b=read_video(pred(O/'causal_memory_20261216'/'train_render4000',r),range(length(r)))
    return b,c
def fusion(base,mem):
    mean=(base.astype(np.float32)+mem)*.5
    return mean.round().astype(np.uint8)
def run(probe):
    torch.set_num_threads(1);torch.backends.cuda.matmul.allow_tf32=True;torch.backends.cudnn.allow_tf32=True
    system=(reader(),load_cmd('motion_first_5100'),read_response('motorFull_3200')[0],ArmRenderer(),Fields())
    net=load_actor('actorVideo_2500',probe)
    variants=['single_render_prior','two_priors_before','two_priors_after']
    output=[q+('_trial'if probe else '')for q in variants]
    for v in output:(root/v).mkdir(exist_ok=False)
    items={(t['task'],t['episode']) for t in json.loads((area/'development_inputs.json').read_text())}
    work=sorted([r for r in rows('dev')if(r['task'],r['source_episode_index'])in items],key=length,reverse=True)
    assert len(work)==8
    t=time.monotonic()
    for r in work[:1 if probe else 8]:
        vals=inputs_for(r,system)
        b,c=independent_priors(r)
        a1=render_actor(net,vals,b)
        ab=render_actor(net,vals,fusion(b,c))
        a2=render_actor(net,vals,c)
        for name,movie in zip(output,[a1,ab,fusion(a1,a2)]):
            video_write(root/name/(key(r)+'.mp4'),movie)
        print('sealed',key(r),round(time.monotonic()-t,3))
        del vals
    del system,net
    for tag in output:
        score(tag,probe)
        print('scored',tag)
if __name__=='__main__':run('--probe'in sys.argv)
