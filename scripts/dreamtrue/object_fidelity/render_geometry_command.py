"""Prepare dev-only predicted arm renders for a matched-seed MiniWorld test."""
from infer_hand_response import *
from surface_patches import reader
from score_closed_dev import area
import json,time
def run(probe):
    torch.set_num_threads(1)
    group={(r['task'],r['episode'])for r in json.loads((area/'development_inputs.json').read_text())}
    selected=sorted([r for r in rows('dev')if(r['task'],r['source_episode_index'])in group],key=length,reverse=True)
    net,training=read_response('motorFull_3200')
    assert len(selected)==8 and set(map(key,rows('fit')))==training
    dest=root/('arm_motion_cmd_probe' if probe else 'arm_motion_cmd')
    dest.mkdir(exist_ok=False)
    camera=reader();renderer=ArmRenderer()
    record=dict(variant='issued commands, motor response geometry, conventional FK, commanded opening in the empty area, no future observations',model='motorFull_3200',stats=manifest['stats'],actions={})
    start=time.monotonic()
    for r in selected[:1 if probe else 8]:
        n=length(r)
        data=sample(net,camera,r)
        rgba=renderer(data[1],slice(None))
        assert len(rgba)==n
        # The VAE was trained on the numerical requested opening in the empty image plane.
        # Retain that cue exactly. The rendered arm surface alone reflects inferred execution.
        q,_=commands(r)
        encoded=(q[:,:,6]*255.+.5).astype('u1')
        empty=rgba[...,3]==0
        rgba[...,:2]=np.where(empty[...,None],encoded[:,None,None,:],rgba[...,:2])
        if n<r['raw_length']:
            rgba=np.concatenate([rgba,np.repeat(rgba[-1:],r['raw_length']-n,0)],axis=0)
        target=dest/(key(r)+'.npy')
        with target.open('xb')as f:np.save(f,rgba)
        record['actions'][target.name]=sha(D/r['action'])
        print(target.name,n,round(time.monotonic()-start,2))
    with (dest/'commands.json').open('x')as f:json.dump(record,f,sort_keys=True)
if __name__=='__main__':run('--probe'in sys.argv)
