"""Publish causal C plus memory videos and then score the closed files on the selected development set."""
import os,sys,json,math,hashlib,time
from pathlib import Path
import numpy as np,torch
from evaluation.final_video import strict_rgb_frames
from causal_transport import root
from object_query_bank import GuidedBank as Transport
from common import S,read_rows,key,nframes,bgr,fk,video_write,O
from score_object_region import extract,metrics,enc
from rgb_io import robot
area=Path(os.environ['localdir'])
def psnr(p,q,n,count):
    a=strict_rgb_frames(p,n,30,(320,240))
    b=strict_rgb_frames(q,count,30,(320,240))
    val=[]
    for x,y in zip(a,b):
        mse=np.square(x.astype('f')-y.astype('f')).mean(dtype=np.float64)
        val.append(10*math.log10(65025/mse))
    assert len(val)==n
    return np.mean(val).item()
def tensor(x):return torch.from_numpy(x).cuda().permute(0,3,1,2).float()/255
@torch.inference_mode()
def predict(net,path,image,renders,mode):
    n=len(renders);first=tensor(image)
    with np.load(path) as packet:
        raw=packet['bgr']
        assert raw.shape==(n,240,320,3)
        x=tensor(raw)
    arm=tensor(renders);pred=[]
    # Isolate patch attention. Short-term inputs to the small local branch stay unchanged.
    def replace_reference(module,args):
        y=args[0]
        if mode=='source':
            if module is net.encoder:
                cur,first,previous=y.chunk(3,0)
                return (torch.cat((cur,first,first),0),)
            first,previous=y.chunk(2,2)
            return (torch.cat((first,first),2),)
    if mode=='source':
        a=net.encoder.register_forward_pre_hook(replace_reference)
        b=net.detail.register_forward_pre_hook(replace_reference)
    for i in torch.arange(n,device='cuda').split(16):
        ref=first.expand(len(i),-1,-1,-1)
        def lag(steps):
            return x[(i-steps).clamp_min(0)]if mode!='anchoronly'else x[i]
        with torch.autocast('cuda',torch.bfloat16):
            z,seg,off,confidence,temporal=net(x[i],ref,arm[i],lag(1),lag(4),lag(16))
        if mode=='reinforce':
            high=((confidence.sigmoid()-.62)/.35).clamp(0,1)
            z=z+high*(ref-z)
        if mode=='untouched':z=x[i]
        elif mode=='adapt':
            # High-trust stationary regions copy first appearance. Never force a static object if the memory disagrees.
            g=confidence.sigmoid()
            z=x[i]+(.12+.85*g)*(z-x[i])
        pred.append(z)
    if mode=='source': a.remove();b.remove()
    y=torch.cat(pred)
    return y.clamp(0,1).mul(255).round().permute(0,2,3,1).byte().cpu().numpy()
def run(weight,mode,probe):
    rows=json.loads((area/'development_inputs.json').read_text())
    table={(x['task'],x['episode'],x['tag']):x for x in rows}
    pool=[r for r in read_rows('dev')if (r['task'],r['source_episode_index'],'C')in table]
    assert len(pool)==8
    sample=sorted(pool,key=nframes,reverse=True)
    if probe:sample=sample[:1]
    wd=root/(weight+'_'+mode+('_probe'if probe else ''))
    wd.mkdir(exist_ok=True,parents=True)
    model=Transport().cuda().to(memory_format=torch.channels_last).eval()
    state=torch.load(root/(weight+'.pt'),map_location='cpu',weights_only=False)
    assert not set(state['keys']).intersection(map(key,pool))
    model.load_state_dict(state['model'],strict=True)
    start=time.monotonic();pending=[]
    def row(r,tag):return table[(r['task'],r['source_episode_index'],tag)]
    for r in sample:
        gt,source=row(r,'GT'),row(r,'C')
        path=wd/(key(r)+'.mp4')
        assert enc.sha(source['source'])==source['sha256']
        if not path.exists():
            first=bgr(gt['source'],[0])
            rawpath=S/'native_dev_4000'/'raw'/(key(r)+'.npz')
            with np.load(rawpath)as a:assert int(a['episode'])==r['source_episode_index'] and str(a['task'])==r['task']
            frames=predict(model,rawpath,first,robot(r,range(nframes(r))),mode)
            video_write(path,frames)
        pending.append((r,path,enc.sha(path)))
        print('sealed',path.name,round(time.monotonic()-start,2),flush=True)
    del model
    torch.backends.cuda.matmul.allow_tf32=False
    torch.backends.cudnn.allow_tf32=False
    judge=enc.network(os.environ['dino_code'],Path(os.environ['diroot'])/'model.safetensors')
    res=[]
    for r,p,h in pending:
        gt=row(r,'GT')
        assert enc.sha(gt['source'])==gt['sha256']
        with np.load(area/'dev'/(key(r)+'.npz'))as f:
            assert str(f['sha256'])==gt['sha256']
            c,v,t=f['crops'],f['valid'],torch.from_numpy(f['gt'])
        n=nframes(r)
        item=dict(source=str(p),tag=weight+'_'+mode,task=r['task'],episode=r['source_episode_index'],sha256=h,frames=n)
        y,_=extract(judge,item,c,v)
        vals=metrics(y,t,v)
        db=psnr(p,gt['source'],n,gt['actual_frames'])
        item.update(scores=vals,psnr=db,kept=int(v.sum()),neighbors=int((v[1:]&v[:-1]).sum()),gt_hash=gt['sha256'])
        print(p.name,round(vals['subject_consistency'],6),round(db,5),flush=True)
        res.append(item)
    print('finished',len(res),np.mean([r['scores']['subject_consistency']for r in res]),np.mean([r['psnr']for r in res]),round(time.monotonic()-start,3),torch.cuda.max_memory_reserved()//1048576,flush=True)
    with (wd/'summary.json').open('x')as f:json.dump(res,f,indent=2)
if __name__=='__main__':run(sys.argv[1],sys.argv[2],'--probe'in sys.argv)

