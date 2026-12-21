"""Closed-file MiniWorld evaluation. Never imported by the generator or the trained appearance bank."""
from pathlib import Path as P
import csv,math,json,os,sys,time
import numpy as np
from concurrent.futures import ThreadPoolExecutor
from rgb_io import D,O,rows,pred,robot,key,length,sha
from measure_objects import region,summary
from evaluation.final_video import strict_rgb_frames

root=P(os.environ['mem'])
scene=P(os.environ['scene'])

def run_single(row,groups,official):
    n=length(row)
    task=row['task'];id_=row['source_episode_index']
    record={'task':task,'ep':id_,'pair':row['pair'],'t':n,'metrics':{}}
    gt_path=D/row['video']
    aim=np.stack(list(strict_rgb_frames(gt_path,row['raw_length'],30,(320,240))))[:n]
    with np.load(scene/'test_metrics'/(key(row)+'.npz'),allow_pickle=False)as f:
        visible=f['vis'];full=f['full']
    fore=robot(row,range(0,n,4))[...,3]
    assert len(fore)==len(visible)==len(full)
    crops={j:region(aim[j,:, :,::-1],visible[i],full[i],fore[i])for i,j in enumerate(range(0,n,4))}
    for label,path in groups.items():
        source=pred(path,row)
        local=[];psnr=[]
        for j,img in enumerate(strict_rgb_frames(source,n,30,(320,240))):
            mse=np.square(aim[j].astype(np.float32)-img.astype(np.float32)).mean(dtype=np.float64)
            assert mse>0
            psnr.append(10*math.log10(255**2/mse))
            if j in crops and crops[j] is not None:
                local.append(crops[j](img[:,:,::-1]))
        assert len(psnr)==n and local
        db=sum(psnr)/n
        if label in official:
            nf,v=official[label][task,id_]
            assert n==nf and abs(db-v)<1.e-7,(task,id_,label,db,v)
        local=np.array(local)
        overlap=local[:,-1]>.20
        record['metrics'][label]=dict(psnr=db,db=np.rint(np.array(psnr)*1000).astype('int').tolist(),
                                      sha256=sha(source),detail=np.nanmean(local,axis=0).tolist(),count=len(local),
                                      occ=np.nanmean(local[overlap],axis=0).tolist()if overlap.any()else None,
                                      occ_count=int(overlap.sum()))
    return record

def comparison(report,a,b):
    # Resample the two trajectories from the same source together; keep tasks equally weighted.
    by_task={}
    for r in report:
        m=r['metrics']
        d=m[a]['psnr']-m[b]['psnr']
        by_task.setdefault(r['task'],{}).setdefault(r['pair'],[]).append(d)
    values=np.array([[p for p in pairs.values()]for pairs in by_task.values()])
    assert values.shape==(6,10,2)
    rng=np.random.default_rng(5142)
    v=values.mean(2)
    idx=rng.integers(0,10,(10000,6,10))
    boot=v[np.arange(6)[None,:,None],idx].mean((1,2))
    return dict(mean_delta=float(values.mean()),lo95=float(np.percentile(boot,2.5)),hi95=float(np.percentile(boot,97.5)),
                n_better=int((values>0).sum()),n_pairs_better=int((v>0).sum()),by_task={t:float(col.mean()) for t,col in zip(by_task,values)})

def main():
    step,experiment,phase=sys.argv[1:4]
    plan=root/(experiment+'_locked.json')
    desc=json.loads(plan.read_text())
    clips=sorted(rows('test'),key=length,reverse=True)
    assert len(clips)==120 and len({r['pair']for r in clips})==60
    assert not set(r['pair']for r in clips)&set(r['pair']for p in ['fit','dev']for r in rows(p))
    dest=root/('test_'+experiment+step)
    official={}
    src=O/(step+'step')
    for tag in ('B','C'):
        official[tag]={(r['task'],int(r['episode'])):(int(r['aligned_frames']),float(r['mean_psnr_db']))for r in csv.DictReader(open(src/tag/'psnr_by_episode.csv'))}
        assert len(official[tag])==120
    groups={'B':src/'B'/'inference','C':src/'C'/'inference'}
    groups.update({tag:dest/method for tag,method in desc['outputs'].items()})
    if phase=='probe':clips=clips[:2]
    for r in clips:
        original=pred(groups['C'],r)
        check=pred(dest/'reference',r)
        assert sha(original)==sha(check),(str(original),str(check))
        for path in groups.values():assert pred(path,r).is_file()
    print('Exact C re-encodes',len(clips),flush=True)
    report=[]
    start=time.time()
    with ThreadPoolExecutor(2)as tp:
        for row in tp.map(lambda t:run_single(t,groups,official),clips):
            report.append(row)
            if len(report)%20==0:print('scored',len(report),'sec',round(time.time()-start,1),flush=True)
    stats=summary(report,groups)
    if phase!='probe':
        assert all(v['count']==120 for v in stats.values())
        gains={b:comparison(report,'M',b)for b in groups if b!='M'}
        print('gains',[(b,round(g['mean_delta'],5))for b,g in gains.items()])
        method=sha(P(__file__))
        payload=dict(step=step,protocol=sha(plan),scorer=method,gains=gains,results=report,stats=stats)
        out=dest/'closed_metrics.json'
        tmp=dest/'closed_metrics.writing'
        # Some heavily occluded episodes have too few interior pixels or outer edges
        # for one auxiliary measure. Encode that individual estimate as undefined.
        for row in report:
            for m in row['metrics'].values():
                for a in ('detail','occ'):
                    if m[a] is not None:m[a]=[z if math.isfinite(z) else None for z in m[a]]
        tmp.write_text(json.dumps(payload,indent=2,allow_nan=False))
        tmp.replace(out)
if __name__=='__main__':main()
