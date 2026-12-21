"""Isolate the effect of storing the image sequence, without using any generator.
This diagnostic is disjoint from model input code and never writes a video to the candidate pool.
"""
from score_development_full import *
from common import D,bgr,video_write
import tempfile
def audit(probe):
    torch.set_num_threads(1)
    torch.backends.cuda.matmul.allow_tf32=False
    torch.backends.cudnn.allow_tf32=False
    judge=enc.network(os.environ['dino_code'],Path(os.environ['diroot'])/'model.safetensors')
    part=sorted(read_rows('dev'),key=nframes,reverse=True)
    assert len(part)==48
    stats=[]
    for r in part[:1 if probe else 48]:
        gt=json.loads((area/'development48'/(key(r)+'.json')).read_text())['GT']
        with np.load(area/'development48'/(key(r)+'.npz'))as f:
            assert str(f['sha256'])==gt['sha256']==enc.sha(gt['source'])
            c,v,t=f['crops'],f['valid'],torch.from_numpy(f['gt'])
        n=nframes(r)
        with tempfile.TemporaryDirectory(dir=area/'work')as tmp:
            p=Path(tmp)/'codec_round_trip.mp4'
            video_write(p,bgr(D/r['video'],np.arange(n)))
            record=dict(source=str(p),tag='roundtrip_control',task=r['task'],episode=r['source_episode_index'],sha256=enc.sha(p),frames=n)
            y,_=extract(judge,record,c,v)
            scores=metrics(y,t,v)
            db=psnr(p,gt['source'],n,gt['actual_frames'])
        stats.append(dict(key=key(r),scores=scores,psnr=db))
        print(len(stats),round(scores['subject_consistency'],6))
    if not probe:
        with (root/'round_trip_48.json').open('x')as f:json.dump(stats,f,indent=2)
        for lab in ('adjacent','same_frame','subject_consistency'):
            print(lab,np.mean([r['scores'][lab]for r in stats]))
if __name__=='__main__':audit('--probe'in sys.argv)
