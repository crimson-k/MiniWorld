"""Integrate independently predicted pose sequences. Indexed by episode solely for pairing."""
from emit_actor_layers import *
def synthesize(r,tag,fields):
    def matrix(name):
        assert name in ('followPhoto_2100_pose','measuredTrust_1600_dt4','followRigid_2100_pose')
        z=torch.from_numpy(np.load(root/name/(key(r)+'.npy'))).float().cuda()
        assert z.shape==(length(r),16)
        return z
    if tag=='visualPose':motion=matrix('followPhoto_2100_pose')
    elif tag=='recurrentPose':motion=matrix('measuredTrust_1600_dt4')
    elif tag=='jointPose':
        b=matrix('measuredTrust_1600_dt4')
        a=matrix('followPhoto_2100_pose')
        motion=torch.cat([.78*a[:,:3]+.22*b[:,:3],b[:,3:]],1)
    else:raise ValueError()
    return *fields[:2],motion,*fields[3:]
def run(tags,probe):
    torch.set_num_threads(1);torch.backends.cuda.matmul.allow_tf32=True;torch.backends.cudnn.allow_tf32=True
    system=(reader(),load_cmd('motion_first_5100'),read_response('motorFull_3200')[0],ArmRenderer(),Fields())
    variants={n+'_actor'+('_trial'if probe else ''):load_actor('actorVideo_2500',probe) for n in tags}
    for v in variants:(root/v).mkdir(exist_ok=False)
    items={(t['task'],t['episode'])for t in json.loads((area/'development_inputs.json').read_text())}
    work=sorted([r for r in rows('dev')if(r['task'],r['source_episode_index'])in items],key=length,reverse=True)
    assert len(work)==8
    t=time.monotonic()
    for r in work[:1 if probe else 8]:
        vals=inputs_for(r,system)
        for tag,net in variants.items():
            raw=None
            if net.video:
                with np.load(S/'native_dev_4000'/'raw'/(key(r)+'.npz'))as z:
                    assert z['task']==r['task'] and z['episode']==r['source_episode_index']
                    raw=z['bgr']
            frame=render_actor(net,synthesize(r,tag.split('_')[0],vals),raw)
            video_write(root/tag/(key(r)+'.mp4'),frame)
        print('sealed',key(r),round(time.monotonic()-t,3))
        del vals
    del system
    for tag in variants:
        score(tag,probe)
        print('scored',tag)
if __name__=='__main__':run([t for t in sys.argv[1:]if t!='--probe'],'--probe'in sys.argv)

