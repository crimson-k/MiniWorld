"""Run held-out predictions within the 432 fitting trajectories for training later modules."""
from infer_command_motion import *
from motion_partitions import split,learning
from prepare_surface_labels import root as cache,train_examples
from concurrent.futures import ThreadPoolExecutor
import sys,time

def data(r):
    name=key(r)+'.npz'
    with np.load(cache/'patch_fit'/name)as u,np.load(cache/'observation_fit'/name)as v:
        x=u['ref'][0];tr=v['first']
    a=arm_frames(r,range(length(r)))
    return x,tr,a

@torch.inference_mode()
def evaluate(fold,test):
    torch.set_num_threads(1)
    torch.set_float32_matmul_precision('high')
    torch.backends.cudnn.allow_tf32=True
    tag='motionfold'+str(fold)+'_4500'if not test else 'foTrial'+str([0,5,1][fold])+'_12'
    st=torch.load(root/(tag+'.pt'),map_location='cpu',weights_only=False)
    if not test:assert set(st['keys'])=={key(r)for r in learning(fold)}
    assert not set(st['keys'])&set(map(key,rows('dev')+rows('test')))
    net=CommandMotion(st['rigid']).eval().cuda()
    net.load_state_dict(st['weights'])
    group=sorted([r for r in train_examples()if split(r)==fold],key=length,reverse=True)
    assert not set(st['keys'])&set(map(key,group))
    p=cache/('motion_check'if test else 'motion_fit')
    p.mkdir(exist_ok=True)
    start=time.monotonic()
    idx=0;total=0
    with ThreadPoolExecutor(3) as tp:
        for i in range(0,min(16,len(group))if test else len(group),16):
            batch=group[i:i+16]
            padded=max(map(length,batch))
            cmd=np.empty((len(batch),padded,2,13),'f')
            anchors=[];tops=[]
            for j,(u,pos,arm)in enumerate(tp.map(data,batch)):
                anchors.append(u);tops.append(pos)
                cmd[j,:len(arm)]=arm;cmd[j,len(arm):]=arm[-1]
            A=torch.from_numpy(cmd).cuda()
            ref=F.avg_pool2d(batchval(np.stack(anchors)),2)
            base=torch.from_numpy(np.stack(tops)).float().cuda()
            C,O,p0,q=command_infer_batch(net,(ref,base,A))
            views=torch.cat([C,p0[:,None].expand_as(C),O.flatten(2),q[:,:,None]],2).cpu().numpy()
            assert np.isfinite(views).all()
            for j,entry in enumerate(batch):
                dest=p/(key(entry)+'.npz')
                if not dest.exists():
                    with dest.open('xb')as f:np.savez(f,pose=views[j,:length(entry)],fold=fold)
                total+=length(entry);idx+=1
    print('split',fold,'clips',idx,'frames',total,'sec',round(time.monotonic()-start,2),'MiB',torch.cuda.max_memory_reserved()//1048576)
def command_infer_batch(net,pack):
    with torch.autocast('cuda',torch.bfloat16):return net(*pack)
if __name__=='__main__':evaluate(int(sys.argv[1]),'--probe'in sys.argv)

