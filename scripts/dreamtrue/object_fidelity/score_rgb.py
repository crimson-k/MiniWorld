"""Evaluate closed predictions. No training, selection or rendering is done here."""
import csv,json,math,os,sys,hashlib,time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import numpy as np
from rgb_io import D,O,R,rows,key,pred,length,sha
from evaluation.final_video import strict_rgb_frames

def one(r,sources):
    def decode(p,n):return np.stack(list(strict_rgb_frames(p,n,30,(320,240))))
    n=length(r)
    gt=decode(D/r['video'],r['raw_length'])[:n]
    results={}
    for method,src in sources.items():
        seq=decode(pred(src,r),n)
        mse=np.mean(np.square(gt.astype(np.float32)-seq.astype(np.float32)),axis=(1,2,3),dtype=np.float64)
        assert (mse>0).all(),(method,key(r))
        v=10*np.log10(255**2/mse)
        results[method]=float(v.mean())
    return dict(task=r['task'],episode=r['source_episode_index'],pair=r['pair'],frames=n,psnr=results)

def main():
    step,group,phase=sys.argv[1:4]
    base=O/(step+'step')/group
    dst=R/(group+step)
    paths={'original':base/'inference',**{m:dst/m for m in ['control','recovered','control_zero','recovered_zero']}}
    subset=sorted(rows('test'),key=length,reverse=True)
    if phase=='probe':subset=subset[:1]
    official={(r['task'],int(r['episode'])):(int(r['aligned_frames']),float(r['mean_psnr_db'])) for r in csv.DictReader((base/'psnr_by_episode.csv').open())}
    assert len(official)==120
    t=time.time()
    with ThreadPoolExecutor(2) as pool:
        report=[]
        for a in pool.map(lambda r:one(r,paths),subset):
            n,w=official[(a['task'],a['episode'])]
            assert n==a['frames'] and abs(w-a['psnr']['original'])<1e-7,(w,n,a)
            report.append(a)
            if len(report)%30==0:print(len(report),round(time.time()-t,2))
    v={m:float(np.mean([a['psnr'][m]for a in report]))for m in paths}
    print(len(report),v)
    if phase!='probe':
        assert len(report)==120
        (dst/'metrics.json').write_text(json.dumps(dict(average=v,per_video=report,step=step,model=group,checkpoint=sha(R/'restorer.pt'),metric_sha=sha(Path(__file__))),indent=2))
if __name__=='__main__':main()
