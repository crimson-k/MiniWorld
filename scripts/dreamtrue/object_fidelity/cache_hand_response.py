"""Produce out-of-fold arm renders for frame supervision. Both members of a pair stay together."""
from infer_hand_response import *
from motion_partitions import split,learning
from prepare_surface_labels import root as cache,train_examples
import time
def run(fold,probe):
    torch.set_num_threads(1)
    group=sorted([r for r in train_examples()if split(r)==fold],key=length,reverse=True)
    model,trained=read_response('quickMotor'+str(fold+2)+'_16'if probe else 'motor'+str(fold)+'_3200')
    assert not set(map(key,group))&trained
    if not probe:assert trained==set(map(key,learning(fold)))
    renderer=ArmRenderer()
    start=time.monotonic()
    folder=cache/('servo_trial'if probe else 'servo_fit')
    folder.mkdir(exist_ok=True)
    count=0
    for i,r in enumerate(group[:3 if probe else len(group)]):
        name=key(r)+'.npz'
        out=folder/name
        if out.exists():continue
        with np.load(cache/'patch_fit'/name)as h,np.load(cache/'observation_fit'/name)as b:
            ref=batchval(h['ref']);base=torch.from_numpy(b['first'])[None].cuda()
        delta,poses=predict(model,r,ref,base,i==0)
        arm=renderer(poses,slice(None,None,4))
        assert len(arm)==(length(r)+3)//4
        with out.open('xb') as f:
            np.savez(f,rgba=arm,residual=delta,fold=fold)
        count+=len(arm)
        if i%25==0:print(i+1,len(group),count,round(time.monotonic()-start,3))
    print('finished',fold,count,round(time.monotonic()-start,3))
if __name__=='__main__':run(int(sys.argv[1]),'--probe'in sys.argv)

