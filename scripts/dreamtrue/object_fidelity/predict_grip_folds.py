"""Cross-fitted causal state traces. Each fitting scene is only tracked by a model
trained without either member of that pair. No loss labels enter this path.
"""
from predict_grip_trajectory import *
from collect_response_trace import name,root as cache
from motion_partitions import split,learning
from grip_observer import MovementObserver
def restore(f):
    z=torch.load(root/('crossCarry'+str(f)+'_4300.pt'),map_location='cpu',weights_only=False)
    assert z['fold']==f and set(z['keys'])==set(map(key,learning(f)))
    net=MovementObserver(z['mode']).eval().cuda()
    net.load_state_dict(z["model"])
    return net
def run(probe):
    torch.set_num_threads(1);torch.set_float32_matmul_precision("highest");torch.backends.cudnn.allow_tf32=False
    out=cache/('grip_probe'if probe else 'grip_fit')
    out.mkdir(exist_ok=False)
    start=time.monotonic()
    for f in range(3):
        net=restore(f)
        rset=sorted([r for r in rows("fit") if split(r)==f],key=length,reverse=True)
        assert set(r['pair']for r in rset).isdisjoint(r['pair']for r in learning(f))
        for j,r in enumerate(rset[:2 if probe else len(rset)]):
            with np.load(name(False)/(key(r)+'.npz'))as dat:
                inp=tuple(torch.from_numpy(dat[k]).cuda()for k in ('view','pose','tf','origin','first'))
            pose,(A,k,confidence,choice,retention)=feed(net,inp)
            assert len(pose)==length(r)
            np.savez(out/(key(r)+'.npz'),fold=f,pose=pose.cpu().numpy(),step=A.cpu().numpy(),delta=k.cpu().numpy(),confidence=confidence.cpu().numpy(),choice=choice.cpu().numpy(),retention=retention.cpu().numpy())
        print('fold',f,len(rset),round(time.monotonic()-start,2),torch.cuda.max_memory_reserved()//1048576)
if __name__=='__main__':run('--probe'in sys.argv)

