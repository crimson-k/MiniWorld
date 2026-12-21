"""Build immutable review files from scores. This script is offline, not an inference loader."""
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
import cv2,time,os,hashlib,sys,json,zipfile,numpy as np
from rgb_io import pred,D,O,R,key,rows,length,sha,read_video
p=Path(os.environ['mem'])
def score(data):
    step,r,models=data
    item=dict(task=r['task'],episode=r['source_episode_index'],frames=length(r),step=step,media={})
    gt=read_video(D/r['video'],range(length(r)))
    for name,folder in models.items():
        path=pred(folder,r)
        v=read_video(path,range(len(gt)))
        mse=np.array([cv2.norm(a,b,cv2.NORM_L2SQR)/(240*320*3) for a,b in zip(v,gt)])
        db=10*np.log10(65025/mse)
        assert np.all(np.isfinite(db)) and len(db)==length(r)
        rel=f"videos/{r['task']}/{r['source_episode_index']}_{name}.mp4"
        item['media'][name]=dict(file=rel,psnr=float(db.mean()),db=np.round(db*1000).astype(int).tolist(),sha=sha(path))
    return item

def export(directory,pack,spec,phase):
    selected=sorted(rows('test'),key=length,reverse=True)
    assert len(selected)==120
    if phase=='probe':selected=selected[:4]
    dest=directory/(pack+'.zip')
    assert not dest.exists()
    entries=[]
    with ThreadPoolExecutor(4)as pool,zipfile.ZipFile(dest.with_suffix('.working'),'w',compression=zipfile.ZIP_STORED) as z:
        for s,models in spec.items():
            done=list(pool.map(score,[(s,r,models) for r in selected]))
            for item,r in zip(done,selected):
                for tag,entry in item['media'].items():
                    z.write(pred(models[tag],r),s+'/'+entry['file'])
            print(s,{m:round(np.mean([i['media'][m]['psnr'] for i in done]),6) for m in models})
            entries+=done
        z.writestr('media.json',json.dumps(entries,separators=(',',':')))
    if phase!='probe':
        dest.with_suffix('.working').replace(dest)
        print('bytes',dest.stat().st_size,sha(dest))
    else:dest.with_suffix('.working').unlink()
if __name__=='__main__':
    part,phase=sys.argv[1:]
    if part=='restorer':
        out=R
        spec={step:{group+suffix:R/(group+step)/folder for group in 'BC' for suffix,folder in [('R','recovered'),('R0','recovered_zero')]}for step in ['3000','4000']}
    else:
        out=p
        spec={s:{m:p/y for m,y in v.items()}for s,v in json.load(open(p/(part+'.json'))).items()}
    export(out,part,spec,phase)
