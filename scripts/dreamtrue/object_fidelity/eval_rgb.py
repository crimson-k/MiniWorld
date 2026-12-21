"""Blind full-frame restoration. No object metadata, task IDs or future observations enter forward."""
import sys,time,subprocess as sp,json
from concurrent.futures import ThreadPoolExecutor
import numpy as np,torch
from rgb_io import R,O,rows,key,pred,length,inputs,sha
from net_rgb import CameraRestorer

def write(path,seq,offset=0):
    path.parent.mkdir(parents=True,exist_ok=True)
    if path.is_file():
        assert path.stat().st_size>1000
        return
    tmp=path.with_suffix('.part.mp4')
    args=['ffmpeg','-v','error','-nostdin','-n','-f','rawvideo','-pix_fmt','rgb24','-s','320x240','-r','30','-i','pipe:0','-an','-threads','1','-c:v','libx264','-pix_fmt','yuv420p','-movflags','+faststart',str(tmp)]
    with sp.Popen(args,stdin=sp.PIPE) as proc:
        for block in range(0,len(seq),32):
            v=seq[block:block+32,:,:,::-1]
            if offset:v=np.minimum(v,255-offset)+offset
            proc.stdin.write(np.ascontiguousarray(v))
        proc.stdin.close()
        assert proc.wait()==0
    assert tmp.stat().st_size>1000
    tmp.replace(path)

@torch.inference_mode()
def restore(model,gen,first,rob):
    conv=lambda v:torch.as_tensor(v,device='cuda').permute(0,3,1,2).float()/255.
    g,f,k=map(conv,(gen,first,rob))
    recovered=[g[:1]]
    for i in torch.arange(1,len(g),device=g.device).split(24):
        a=torch.where(i>=4,i-4,i)
        b=torch.where(i+4<len(g),i+4,i)
        with torch.autocast('cuda',torch.bfloat16):
            x=model(g[i],f.expand(len(i),-1,-1,-1),k[i],g[a],g[b])[0]
        recovered.append(x.clamp(0,1))
    y=torch.cat(recovered,0)
    assert torch.isfinite(y).all()
    return y.permute(0,2,3,1).mul(255).round().byte().cpu().numpy()

def main():
    step,group,mode=sys.argv[1:4]
    assert step in ['3000','4000'] and group in ['B','C']
    torch.set_num_threads(1)
    model=CameraRestorer().cuda().to(memory_format=torch.channels_last).eval()
    chk=torch.load(R/'restorer.pt',map_location='cpu',weights_only=True)
    assert chk['version']=='rgb_fk_24_v1'
    model.load_state_dict(chk['net'])
    print('dev selection',chk['step'],'model',sha(R/'restorer.pt'))
    src=O/(step+'step')/group/'inference'
    dst=R/(group+step)
    dst.mkdir(exist_ok=True)
    cases=sorted(rows('test'),key=length,reverse=True)
    assert len(cases)==120
    seen=json.loads((R/'training.json').read_text())
    assert not ({key(r) for r in cases}&set(seen['train']+seen['dev']+seen['auxiliary']))
    if mode=='probe':cases=cases[:1]
    start=time.time()
    with ThreadPoolExecutor(4) as pool:
        pending=[]
        for j,r in enumerate(cases):
            if all(pred(dst/v,r).is_file() for v in ('recovered','control','recovered_zero','control_zero')):continue
            g,f,k=inputs(r,src)
            y=restore(model,g,f,k)
            for t in pending:t.result()
            pending=[pool.submit(write,pred(dst/(tag+suffix),r),arr,off) for tag,arr in [('control',g),('recovered',y)] for suffix,off in [('',1),('_zero',0)]]
            if (j+1)%10==0: print(j+1,round(time.time()-start,1))
        for t in pending:t.result()
    print('finished',len(cases),round(time.time()-start,1),'peak',round(torch.cuda.max_memory_allocated()/2**20))
if __name__=='__main__':main()
