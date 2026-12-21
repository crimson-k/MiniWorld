"""Development-only diagnostic of the already predicted crops, before lossy encoding."""
from pathlib import Path as P
import cv2,os,sys,time,json
import torch,numpy as np
from rgb_io import key,read_video,D,sha,length
from carry_surface import datasets,pathof
from read_phase_memory import PacketReader,score_inputs
from measure_objects import region
from concurrent.futures import ThreadPoolExecutor
p=P(os.environ['mem'])
gt=P(os.environ['scene'])/'gt'

def signals(pair):
    part,s,root,r=pair
    assert r['split']=='train' and part=='dev'
    with np.load(pathof(part,s,r))as a:signal=a['signal'];rect=a['rect']
    first=read_video(D/r['video'],[0])[0]
    x,y=rect[0];first=first[y:y+128,x:x+128]
    # Source packets consist of forecasts at [t-3,t-2,t-1,t]. Cropping is
    # determined only by the predictor of the current emission.
    with np.load(root/(key(r)+'.npz'))as data:b=data['bgr']
    assert len(b)==length(r)
    current=4*np.arange(len(rect))
    frames=np.maximum(current[:,None]-np.arange(3,-1,-1)[None],0)
    yy,xx=np.mgrid[0:128,0:128]
    packet=b[frames[:,:,None,None],rect[:,1,None,None,None]+yy,rect[:,0,None,None,None]+xx]
    assert (np.abs(packet[:,-1].astype('i')-signal[:,:3].transpose(0,2,3,1).astype('i'))<=1).all()
    return signal,rect,first,packet

def verify(sample,cases,figures):
    s,r,rect,pred=sample
    with np.load(gt/(key(r)+'.npz'))as a:g=a['x']
    scores={k:[]for k in pred}
    movement={k:[]for k in pred}
    pictures={k:[]for k in pred}
    frames=[]
    x0,y0=rect[0]
    chosen={920180:[21,27],920225:[94],920230:[25],920033:[51],920030:[35],920125:[46],920130:[15],920083:[43],920080:[43],920280:[28,33]}
    for i,(x,y)in enumerate(rect):
        if not i:continue
        target=g[i,y:y+128,x:x+128]
        vis=target[:,:,7]
        whole=target[:,:,8]
        if np.count_nonzero(vis)<128:continue
        src=target[:,:,:3]
        info=region(src,vis,whole,target[:,:,3])
        if info is None:continue
        moving=abs(x-x0)+abs(y-y0)>=12
        for name,xs in pred.items():
            row=info(xs[i])
            scores[name].append(row)
            if moving:movement[name].append(row)
        if s=='4000' and i in chosen.get(r['source_episode_index'],[]):
            frames.append((key(r),i*4,np.stack([src]+[v[i]for v in pred.values()])))
    rec=dict(task=r['task'],key=key(r),step=s,labels=list(pred),metrics={})
    def summarise(stack):
        a=np.asarray(stack)
        return np.nanmean(a,0).tolist()if len(a)else None
    for name,data in scores.items():
        rec['metrics'][name]=dict(all=summarise(data),occ=summarise([z for z in data if z[5]>.2]),
                                   move=summarise(movement[name]))
    return rec,frames
@torch.inference_mode()
def main():
    tag,mode=sys.argv[1:3]
    torch.set_num_threads(1)
    fn=p/(tag+'.pt')
    net=PacketReader().to('cuda',memory_format=torch.channels_last).eval()
    cfg=json.loads(fn.with_suffix('.json').read_text())
    assert not set(cfg['train'])&set(cfg['dev'])
    raw=torch.load(fn,weights_only=True,map_location='cpu')
    assert raw['step']==cfg['selected']
    net.load_state_dict(raw['net'])
    records=[];picture={};tt=time.monotonic()
    items=[x for x in datasets()if x[0]=='dev']
    assert len(items)==96
    if mode=='probe':items=items[:2]
    prefix=p/('readprior_'+tag+('_check'if mode=='probe'else ''))
    with ThreadPoolExecutor(2)as pool:
        tasks={j:pool.submit(signals,item)for j,item in enumerate(items[:2])}
        pending=[]
        for j,(part,s,_,r)in enumerate(items):
            sig,rect,first,packet=tasks.pop(j).result()
            if j+2<len(items):tasks[j+2]=pool.submit(signals,items[j+2])
            z=torch.from_numpy(sig).cuda().float()/255.
            init=torch.from_numpy(first.copy()).cuda().permute(2,0,1)[None].float()/255.
            batch=torch.from_numpy(packet).cuda().permute(0,1,4,2,3).float()/255.
            out=score_inputs(z,init,net,batch)
            if mode=='probe':
                early=score_inputs(z[:23],init,net,batch[:23])
                for k in out:assert torch.equal(out[k][:23],early[k]),k
            a={k:v.permute(0,2,3,1).mul(255).round().byte().cpu().numpy()for k,v in out.items()}
            pending.append(pool.submit(verify,(s,r,rect,a),None,None))
            if j%12==0:print('read',j+1,len(items),round(time.monotonic()-tt,1),flush=True)
            while len(pending)>2 or j+1==len(items) and pending:
                record,cases=pending.pop(0).result()
                records.append(record)
                for name,f,data in cases:picture[name+'_'+str(f)]=data
    for name in records[0]['labels']:
        avg=lambda m:np.nanmean([x['metrics'][name][m]for x in records if x['metrics'][name][m]is not None],0)
        print(name,'all',np.round(avg('all'),5),'occ',np.round(avg('occ'),5),'move',np.round(avg('move'),5))
    metadata=dict(model=sha(fn),code=sha(P('read_phase_memory.py')),network=sha(P('phase_memory.py')),steps=raw['step'],records=records)
    prefix.with_suffix('.json').write_text(json.dumps(metadata))
    np.savez_compressed(prefix.with_suffix('.npz'),**picture)
    print('peak',torch.cuda.max_memory_allocated()//2**20,'time',round(time.monotonic()-tt,2),flush=True)
if __name__=='__main__':main()
