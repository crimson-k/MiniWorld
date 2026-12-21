"""Read latent appearance memory, then decode. No ground-truth video or mask is opened."""
from latent_memory import *
from miniworld.vae.codec import load_wan22_vae,StreamingVAEDecoder
from rgb_io import O,rows,key,length,pred,sha
from eval_rgb import write
import numpy as np,json,sys,time
from concurrent.futures import ThreadPoolExecutor
root=Path(os.environ['mem'])
raw=Path(os.environ['scene'])
def load_vae(step):
    cfg=json.loads((O/(step+'step')/'C'/'launch.json').read_text())['args']
    return load_wan22_vae(dict(vae_checkpoint=cfg[cfg.index('--vae_checkpoint')+1]))

def get_native(part,step,r):
    if part=='dev':
        src=(raw/'native_dev_4000'/'raw')if step=='4000'else Path(os.environ['mc'])/'native_dev_C3000'
    elif part=='test':
        src=raw/('guideFinal'+step)/'raw'
    else:raise ValueError
    with np.load(src/(key(r)+'.npz'),allow_pickle=False)as v:
        z=torch.from_numpy(v['latent'][0].transpose(1,0,2,3).copy()).cuda()
        assert len(z)==(length(r)+3)//4 and z.shape[1:]==(48,15,20)
        assert torch.isfinite(z).all()
        return z,v['bgr']

def load_mem(tag):
    pt=root/('native_'+tag+'.pt')
    ck=torch.load(pt,map_location='cpu',weights_only=True)
    assert ck['version']=='surface_latent_read_v1'
    m=MemoryDecoder().eval().to('cuda',memory_format=torch.channels_last)
    m.load_state_dict(ck['net'])
    print('model',tag,ck['source'],ck['step'],ck['dev'])
    return m,sha(pt)

@torch.inference_mode()
def decode(vae,z):
    decoder=StreamingVAEDecoder(vae)
    decoder.begin()
    out=[]
    try:
        with torch.autocast('cuda',torch.bfloat16):
            a=z.transpose(0,1)[None].contiguous()
            for block in a.split(2,dim=2):
                out.append(decoder.step(block))
    finally:
        decoder.end()
    y=torch.cat(out,2)
    return ((y[0].permute(1,2,3,0).clamp(-1,1)+1)*127.5).byte().cpu().numpy()[...,::-1].copy()

@torch.inference_mode()
def main():
    part,step,tag,vlist,rank,world,phase,bucket=sys.argv[1:9]
    torch.set_num_threads(1)
    assert part=='dev'
    net,h=load_mem(tag)
    reader=new_reader()
    vae=load_vae(step)
    versions=dict(all=('all',1,0),first=('first',1,0),empty=('empty',1,0),soft=('all',.42,0),near=('all',.68,1),past=('history',1,0))
    keys=vlist.split(',')
    dest=root/(part+'_'+bucket+step)
    dest.mkdir(exist_ok=True)
    cases=sorted(rows(part),key=length,reverse=True)
    cases=cases[int(rank)::int(world)]
    if bucket.startswith('tiny'):
        # Development-only pre-screen: one complete scene pair per task, no episode selection by score.
        dv=rows('dev')
        selected={min(str(r['pair'])for r in dv if r['task']==task)for task in {r['task']for r in dv}}
        cases=[r for r in cases if str(r['pair']) in selected]
    if phase=='probe':cases=cases[:1]
    rec=dict(weights=h,keys=keys,version=versions)
    meta=dest/('config_'+rank+'.json')
    if meta.exists():assert json.loads(meta.read_text())==json.loads(json.dumps(rec))
    else:meta.write_text(json.dumps(rec,indent=2))
    t=time.time()
    with ThreadPoolExecutor(2)as pool:
        pending=[]
        for i,r in enumerate(cases):
            if all(pred(dest/k,r).is_file() for k in keys):continue
            z,bgr=get_native(part,step,r)
            if phase=='probe':
                for typ in ((torch.float32,torch.bfloat16) if 'check' in keys else ()):
                    comp=decode(vae,z.to(typ))
                    delta=np.abs(comp.astype(np.int16)-bgr)
                    print('decode comparison',typ,float(delta.mean()),int(delta.max()),float(np.mean(delta==0)))
                cut=apply_memory(net,reader,z[:24])
                whole=apply_memory(net,reader,z)
                err=float((cut-whole[:24]).abs().max())
                print('no future',err)
                assert torch.equal(cut,whole[:24]) and torch.equal(z[0],whole[0])
                if 'check' in keys:break
            for p in pending:p.result()
            pending=[]
            for k in keys:
                if k=='reference':
                    image=z
                else:
                    m,w,f=versions[k]
                    image=apply_memory(net,reader,z,m,w,f)
                vid=decode(vae,image.float())
                pending.append(pool.submit(write,pred(dest/k,r),vid,0))
            if i%4==0:print(i,len(cases),length(r),round(time.time()-t,1))
        for p in pending:p.result()
    print('peak',round(torch.cuda.max_memory_allocated()/2**20),'time',round(time.time()-t,2))
if __name__=='__main__':main()
