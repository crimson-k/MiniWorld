"""Offline evaluation after the native D rollout and per-video PSNR are complete."""
from pathlib import Path
import os,sys,json,csv,torch,numpy as np
from rgb_io import D,O,key,length,pred,sha
from common import read_rows as rows
from score_object_region import enc,extract,metrics,frame_boxes

step=sys.argv[1]
probe='--probe' in sys.argv
root=O/(step+'step')
area=Path(os.environ['localdir'])/'test'
out=root/'D'

def align(r):
    stem=key(r)
    ref=json.loads((area/('B'+step+'__'+stem+'.json')).read_text())
    assert ref['episode']==r['source_episode_index'] and ref['frames']==length(r)
    for field,file in [('evaluator','score_object_region.py'),('boxes','offline_subject_boxes.py'),('paired','score_paired_subject.py')]:
        assert ref['settings'][field]==sha(Path(file))
    assert ref['settings']['weights_sha256']==enc.WEIGHTS_SHA256
    with np.load(area/(stem+'.npz')) as cache:
        assert str(cache['sha256'])==ref['gt_hash']==sha(D/r['video'])
        c,v=frame_boxes(r)
        assert np.array_equal(c,cache['crops']) and np.array_equal(v,cache['valid'])
        return ref,c,v,torch.from_numpy(cache['gt'])

def psnrs(group):
    folder=root/group
    with (folder/'psnr_by_episode.csv').open() as f:
        d={(r['task'],int(r['episode'])):float(r['mean_psnr_db']) for r in csv.DictReader(f)}
    assert len(d)==120 and abs(np.mean(list(d.values()))-json.loads((folder/'summary.json').read_text())['mean_psnr_db'])<1e-8
    return d

def main():
    torch.set_num_threads(1)
    torch.backends.cuda.matmul.allow_tf32=False
    torch.backends.cudnn.allow_tf32=False
    torch.backends.cudnn.benchmark=False
    pool=sorted(rows('test'),key=length,reverse=True)
    assert len(pool)==120
    if '--verify' in sys.argv:
        for r in pool:align(r)
        print(step,'verified',len(pool),np.mean(list(psnrs('B').values())))
        return
    bp,dp=psnrs('B'),psnrs('D')
    model=enc.network(os.environ['dino_code'],Path(os.environ['diroot'])/'model.safetensors')
    records=[]
    for r in (pool[:1] if probe else pool):
        b,c,v,g=align(r)
        vid=pred(out/'inference',r)
        uid=(r['task'],r['source_episode_index'])
        item=dict(source=str(vid),frames=length(r),tag='D'+step,task=uid[0],episode=uid[1])
        y,digest=extract(model,item,c,v)
        score=metrics(y,g,v)
        records.append(dict(**item,sha256=digest,gt_hash=b['gt_hash'],scores=score,reference=b['scores'],
            kept=int(v.sum()),psnr=dp[uid],b_psnr=bp[uid]))
        if len(records)%20==0:print('local',len(records))
    if probe:
        print('Longest video',records[0]['frames'],score)
        return
    assert len(records)==120
    result={'step':int(step),'episodes':120,'settings':b['settings']}
    for group,field,ps in [('D','scores',dp),('B','reference',bp)]:
        result[group]={s:float(np.mean([r[field][s] for r in records])) for s in score}
        result[group]['psnr_db']=float(np.mean(list(ps.values())))
    ratio=result['D']['subject_consistency']/result['B']['subject_consistency']
    delta=result['D']['psnr_db']-result['B']['psnr_db']
    result.update(local_gain=ratio-1,psnr_delta_db=delta,passed=ratio>=1.05 and delta>=-.01)
    enc.atomic(out/'local_by_episode.json',records)
    enc.atomic(out/'local_summary.json',result)
    print(result)
if __name__=='__main__':main()
