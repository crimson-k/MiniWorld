"""Apply unmodified object-region evaluator to the 3000-step baselines. GT inputs are offline only."""
from common import *
from score_object_region import extract,metrics,enc
from offline_subject_boxes import frame_boxes
import torch,sys,time
folder=P(os.environ['localdir'])/'test'
v=O/'paired_subject'
names=['B3000','C3000','M3000']
rows={}
for filename in ('base','gen','appearance3000'):
    for r in json.loads((v/(filename+'_inputs.json')).read_text()):
        if r['tag']in names or r['tag']=='GT':
            rows[r['task'],r['episode'],r['tag']]=r
assert len(rows)==480
def run(probe):
    torch.set_num_threads(1)
    torch.backends.cuda.matmul.allow_tf32=False;torch.backends.cudnn.allow_tf32=False
    torch.backends.cudnn.benchmark=False
    model=enc.network(os.environ['dino_code'],P(os.environ['diroot'])/'model.safetensors')
    start=time.monotonic()
    for j,r in enumerate(sorted(read_rows('test'),key=nframes,reverse=True)[:1 if probe else 120]):
        bl=json.loads((folder/('B4000__'+key(r)+'.json')).read_text())
        a=r['task'],r['source_episode_index']
        gt=rows[(*a,'GT')]
        c,w=frame_boxes(r)
        with np.load(folder/(key(r)+'.npz'))as z:
            assert str(z['sha256'])==bl['gt_hash']==gt['sha256']==enc.sha(D/r['video'])
            assert np.array_equal(c,z['crops'])and np.array_equal(w,z['valid'])
            y=torch.from_numpy(z['gt'])
        for name in names:
            z=rows[(*a,name)]
            out=folder/(name+'__'+key(r)+'.json')
            assert z['frames']==nframes(r)
            if out.exists():
                assert json.loads(out.read_text())['sha256']==z['sha256']
                continue
            x,h=extract(model,z,c,w)
            assert h==z['sha256']
            val=dict(bl,tag=name,scores=metrics(x,y,w),sha256=h)
            assert val['settings']['evaluator']==enc.sha(P('score_object_region.py'))
            enc.atomic(out,val)
        if j%20==0:print(j+1,round(time.monotonic()-start,2))
    if not probe:
        for k in names:
            x=[json.loads(z.read_text())for z in folder.glob(k+'__*.json')]
            assert len(x)==120
            print(k,len(x),np.mean([r['scores']['subject_consistency']for r in x]))
    print('complete',round(time.monotonic()-start,3))
if __name__=='__main__':run('--probe'in sys.argv)
