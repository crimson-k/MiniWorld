"""Read-only evaluation audit. Start at the unconverted 12.12 dataset; independent OpenCV stream."""
from common import *
import csv,hashlib,sys,time,math,collections,concurrent.futures as cf
raw=P(os.environ['PYTHONPATH'].split(':')[0]).parent/'boundless-world-model/annotated_datasets/2026-12-12/converted_dataset_bwm_robotwin_6tasks_320x240_success300_balanced_failure300'
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def idx(r):return r['task'],int(r['source_episode_index'])
def loadbase(p,s):return list(map(json.loads,(p/f'metadata_{s}.jsonl').read_text().splitlines()))
T=loadbase(raw,'test');train=loadbase(raw,'train');cache={idx(r):r for r in loadbase(D,'test')}
assert len(T)==120==len(cache)==len({idx(r) for r in T}) and len(train)==480
assert not set(idx(r) for r in train)&set(cache) and not {r['pair'] for r in train}&{r['pair'] for r in T}
assert len(set(r['pair'] for r in T))==60
assert set(collections.Counter(r['task'] for r in T).values())=={20}
models={str(j)+g:O/(str(j)+'step')/g for j in (3000,4000) for g in 'ABC'}
refs={}
for m,path in models.items():
    launch=json.load(open(path/'launch.json'));args=launch['args']
    for k,v in [('dataset_metadata_path',D/'metadata_test.jsonl'),('seed',42),('num_sampling_steps',24),('checkpoint',launch['checkpoint']),('sample_dir',path/'inference')]:
        assert args[args.index('--'+k)+1]==str(v)
    assert launch['metadata_sha256']==sha(D/'metadata_test.jsonl')
    assert launch['group']==m[-1] and launch['step']==int(m[:4])
    assert len(list((path/'inference/pred').glob('*/*.mp4')))==120
    refs[m]={(r['task'],int(r['episode'])):r for r in csv.DictReader((path/'psnr_by_episode.csv').open())}
    assert set(refs[m])==set(cache)
def capture(p):
    v=cv2.VideoCapture(str(p),cv2.CAP_FFMPEG,[cv2.CAP_PROP_N_THREADS,1])
    assert v.isOpened() and (v.get(3),v.get(4),v.get(5))==(320,240,30),p
    return v
def db(x):return float(10*np.log10(65025/np.maximum(x,1e-14)))
def check(r):
    task,ep=idx(r);rr=cache[idx(r)];path=raw/r['video']
    assert all(r[k]==rr[k] for k in ['task','video','pair','split','raw_length','action','source_episode_index','episode_index'])
    assert sha(path)==sha(D/rr['video'])
    gt=capture(path);vids={};hashes={'GT':sha(path)}
    for m,folder in models.items():
        video=folder/'inference/pred'/task/f'episode{ep}.mp4'
        assert not video.samefile(path)
        vids[m]=capture(video);hashes[m]=sha(video)
    assert len(set(hashes.values()))==7
    cnt=0;n=int(r['raw_length']);k=1+((n-1)//4)*4
    masks=[];ms={m:[] for m in vids};active={m:[] for m in vids};other={m:[] for m in vids}
    while True:
        ok,x=gt.read()
        if not ok:break
        cnt+=1
        if cnt>k:continue
        if cnt==1:first=x.copy()
        # Independent visibility diagnostic defined by the actual change since the first GT frame.
        ma=cv2.threshold(cv2.cvtColor(cv2.absdiff(x,first),cv2.COLOR_BGR2GRAY),20,255,cv2.THRESH_BINARY)[1]
        masks.append(cv2.countNonZero(ma)/76800)
        for m,handle in vids.items():
            ok,y=handle.read();assert ok and x.shape==y.shape
            # cv2.norm on three-channel, 8-bit images returns a double precision squared L2 norm.
            total=cv2.norm(x,y,cv2.NORM_L2SQR);mse=total/x.size
            assert mse>0
            ms[m].append(mse)
            loc=cv2.norm(x,y,cv2.NORM_L2SQR,ma)
            active[m].append(loc/x.size)
            other[m].append((total-loc)/x.size)
            if ep==920045 and cnt in (1,108,217) and m in ('4000A','4000B','4000C'):
                cv2.imwrite(str(X/f'{ep}_{cnt}_{m}.png'),y)
                if m=='4000A':cv2.imwrite(str(X/f'{ep}_{cnt}_GT.png'),x)
    gt.release()
    assert cnt==n
    d=dict(task=task,ep=ep,n=n,k=k,gt=str(path.relative_to(raw)),sha=hashes,mask=masks,results={})
    for m,h in vids.items():
        assert not h.read()[0];h.release()
        vals=10*np.log10(65025/np.array(ms[m]))
        row=refs[m][(task,ep)]
        assert k==int(row['aligned_frames'])
        d['results'][m]=dict(score=float(vals.mean()),ref=float(row['mean_psnr_db']),no1=float(vals[1:].mean()),last=float(vals[-1]),start=float(vals[:len(vals)//4].mean()),end=float(vals[3*len(vals)//4:].mean()),mse=ms[m],active=active[m],other=other[m])
    return d
def summarize(rows):
    for m in models:
        vals=[r['results'][m] for r in rows];avg=lambda k:float(np.mean([v[k] for v in vals]))
        mask=sum(sum(r['mask']) for r in rows);n=sum(r['k'] for r in rows)
        ac=sum(sum(v['active']) for v in vals);bg=sum(sum(v['other']) for v in vals)
        print(m,'avg diff no1 frames pooled early late last activepct dBactive dBrest',np.round([avg('score'),max(abs(v['ref']-v['score']) for v in vals),avg('no1'),n,db((ac+bg)/n),avg('start'),avg('end'),avg('last'),100*mask/n,db(ac/mask),db(bg/(n-mask))],6).tolist(),flush=True)
if __name__=='__main__':
    start=time.time()
    probe=sys.argv[1]=='probe'
    rows=sorted(T,key=lambda r:-r['raw_length'])
    if probe:rows=[next(r for r in T if idx(r)[1]==920045)]+rows[:7]
    with cf.ThreadPoolExecutor(8) as pool:
        result=list(pool.map(check,rows))
    print('done',len(result),time.time()-start,'durations',sum(r['n'] for r in result),sum(r['k'] for r in result),flush=True)
    if probe:summarize(result[:1])
    else:
        assert len({r['sha'][m] for m in models for r in result})==720
        (X/'audit.json').write_text(json.dumps(result))
        summarize(result)

