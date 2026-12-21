"""Offline GT codec control. Inputs are never exposed to the generation model."""
from common import *
from score_object_region import enc,extract,metrics
import torch,sys,tempfile
from pathlib import Path
area=Path(os.environ['localdir'])
def run(probe):
    torch.set_num_threads(1)
    torch.backends.cuda.matmul.allow_tf32=False
    torch.backends.cudnn.allow_tf32=False
    torch.backends.cudnn.benchmark=False
    data=json.loads((area/'development_inputs.json').read_text())
    lut={(x['task'],x['episode']):x for x in data if x['tag']=='GT'}
    todo=[r for r in read_rows('dev')if (r['task'],r['source_episode_index'])in lut]
    assert len(todo)==8
    model=enc.network(os.environ['dino_code'],Path(os.environ['diroot'])/'model.safetensors')
    rows=[]
    for r in sorted(todo,key=nframes,reverse=True)[:1 if probe else 8]:
        d=lut[r['task'],r['source_episode_index']]
        n=nframes(r)
        x=bgr(D/r['video'],range(n))
        with np.load(area/'dev'/(key(r)+'.npz'))as a:
            assert str(a['sha256'])==d['sha256']==enc.sha(D/r['video'])
            c,v,t=a['crops'],a['valid'],torch.from_numpy(a['gt'])
        with tempfile.TemporaryDirectory(dir=area/'work')as tmp:
            # Normal prediction codec, using only development ground truth as an offline round-trip diagnostic.
            p=P(tmp)/'control.mp4'
            video_write(p,x)
            rec=dict(task=r['task'],episode=r['source_episode_index'],source=str(p),sha256=enc.sha(p),frames=n)
            y,_=extract(model,rec,c,v)
            vals=metrics(y,t,v)
            vals['psnr']=float(np.mean([cv2.PSNR(a,b)for a,b in zip(x,bgr(p,range(n)))]))
            vals['key']=key(r)
            print(vals['key'],round(vals['subject_consistency'],5),round(vals['same_frame'],6),round(vals['psnr'],2))
            rows.append(vals)
    if not probe:
        with (area/'dev'/'codec_roundtrip_control.json').open('x')as f:json.dump(rows,f)
    print('CONTROL OVER GT ONLY',np.mean([a['subject_consistency']for a in rows]))
if __name__=='__main__':run('--probe'in sys.argv)
