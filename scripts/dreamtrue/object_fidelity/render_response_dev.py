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
    dest=root/('arm_dev_probe' if probe else 'arm_dev')
    dest.mkdir(exist_ok=False)
    camera=reader();renderer=ArmRenderer()
    record=dict(variant='issued commands, learned motor response + conventional FK, no future observations',model='motorFull_3200',stats=manifest['stats'],actions={})
    start=time.monotonic()
    for r in selected[:1 if probe else 8]:
        n=length(r)
        data=sample(net,camera,r)
        rgba=renderer(data[1],slice(None))
        assert len(rgba)==n
        if n<r['raw_length']:
            rgba=np.concatenate([rgba,np.repeat(rgba[-1:],r['raw_length']-n,0)],axis=0)
        target=dest/(key(r)+'.npy')
        with target.open('xb')as f:np.save(f,rgba)
        record['actions'][target.name]=sha(D/r['action'])
        print(target.name,n,round(time.monotonic()-start,2))
    with (dest/'commands.json').open('x')as f:json.dump(record,f,sort_keys=True)
if __name__=='__main__':run('--probe'in sys.argv)
