"""Replay the project's strict RGB path on every shared frame in the development grid."""
from evaluation.final_video import strict_rgb_frames
import os,sys,json,math,pathlib,time,hashlib
import numpy as np
p=pathlib.Path(os.environ['mem'])/'subject_dev4000'
def check(row):
    clip=pathlib.Path(row['source'])
    assert hashlib.sha256(clip.read_bytes()).hexdigest()==row['sha256']
    return strict_rgb_frames(clip,row['actual_frames'],30,(320,240))
def main(name,phase):
    sources=lambda tag:json.load(open(p/('development_'+tag+'.json')))
    gt={(r['task'],r['episode']):r for r in sources('memory12')if r['tag']=='GT'}
    rows=[r for label in name.split(',')for r in sources(label)if r['tag']!='GT']
    assert len(gt)==8 and len(rows)==len({r['sample_id']for r in rows})
    if phase=='probe':rows=[max(rows,key=lambda v:v['frames'])]
    start=time.monotonic()
    result=[]
    for k,g in gt.items():
        obs=[r for r in rows if (r['task'],r['episode'])==k]
        if not obs:continue
        n=g['frames'];assert n==g['actual_frames']-(g['actual_frames']-1)%4
        frame=[a for i,a in enumerate(check(g))if i<n]
        assert len(frame)==n
        for r in obs:
            assert r['actual_frames']==r['frames']==n
            values=[]
            for j,b in enumerate(check(r)):
                mse=np.square(frame[j].astype(np.float32)-b.astype(np.float32)).mean(dtype=np.float64)
                values.append(math.inf if mse==0 else 10*math.log10(255**2/mse))
            assert len(values)==n and np.isfinite(values).all()
            result.append(dict(sample_id=r['sample_id'],tag=r['tag'],task=r['task'],episode=r['episode'],
             frames=n,sha256=r['sha256'],gt_sha256=g['sha256'],psnr=sum(values)/n))
        print(k,len(result),len(rows),round(time.monotonic()-start,2),flush=True)
    assert len(result)==len(rows)
    if phase=='run':
        for tag in sorted(set(r['tag']for r in rows)):
            arr=[r for r in result if r['tag']==tag]
            assert len(arr)==8
            dest=p/('psnr_'+tag+'.json')
            with dest.open('x')as f:json.dump(arr,f,indent=2)
            print(tag,repr(sum(x['psnr']for x in arr)/len(arr)))
if __name__=='__main__':main(*sys.argv[1:3])
