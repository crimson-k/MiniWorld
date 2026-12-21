"""Extend an existing causal candidate to the entire development partition."""
from emit_registered_volume import *
from score_development_full import run as score
def render(r,model,system):
    with np.load(S/'native_dev_4000'/'raw'/(key(r)+'.npz'))as z:
        assert z['task']==r['task'] and z['episode']==r['source_episode_index'] and len(z['bgr'])==length(r)
        raw=z['bgr']
    return apply_net(model,deploy(*system,r,raw))[0]
def run(tag,pilot):
    torch.set_num_threads(1);torch.backends.cuda.matmul.allow_tf32=True;torch.backends.cudnn.allow_tf32=True
    system=load_stack(pilot)
    model=load_object(tag,pilot)
    id=tag+'_rigid'
    dest=id+'_dev48'+('_trial'if pilot else '')
    work=sorted(rows('dev'),key=length,reverse=True)
    assert len(work)==48
    (root/dest).mkdir(exist_ok=False)
    from rgb_io import sha
    done={}
    if not pilot and (root/id/'summary.json').is_file():done={x['sha256']:x for x in json.loads((root/id/'summary.json').read_text())}
    start=time.monotonic()
    for r in work[:1 if pilot else 48]:
        dst=root/dest/(key(r)+'.mp4')
        src=root/id/dst.name
        if src.exists()and done:
            record=done[sha(src)]
            assert (r['task'],r['source_episode_index'])==(record['task'],record['episode'])
            dst.symlink_to(src)
        else:
            video_write(dst,render(r,model,system))
        print('sealed',key(r),round(time.monotonic()-start,1))
    del model,system
    score(dest,pilot)
if __name__=='__main__':run(sys.argv[1],'--probe'in sys.argv)


