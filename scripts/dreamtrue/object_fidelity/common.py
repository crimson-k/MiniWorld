import os,json,functools
from pathlib import Path as P
import numpy as np, cv2
cv2.setNumThreads(1)
X=P(os.environ['ex']);D=P(os.environ['data']);S=P(os.environ['scene']); O=P(os.environ['out'])
FK=P(os.environ['dc'])/'frames_fk'
def read_rows(part):
    p=D/'metadata_test.jsonl' if part=='test' else X/(part+'.jsonl')
    rows=list(map(json.loads,p.read_text().splitlines()))
    assert all(r['split']==('test' if part=='test' else 'train') for r in rows)
    return rows
def key(r):return f"{r['task']}__{r['episode_index']}"
def pred(root,r):return root/'pred'/r['task']/f"episode{r['source_episode_index']}.mp4"
def nframes(r):return 1+(r['raw_length']-1)//4*4
def fk(r):return np.load(FK/(key(r)+'.npy'),mmap_mode='r')[:nframes(r)]
def bgr(p,ids):
    cap=cv2.VideoCapture(str(p),cv2.CAP_FFMPEG,[cv2.CAP_PROP_N_THREADS,1])
    assert cap.isOpened(),p
    out=np.empty((len(ids),240,320,3),np.uint8)
    prev=-1
    for j,i in enumerate(ids):
        for _ in range(i-prev):assert cap.grab(),(p,i)
        ok,out[j]=cap.retrieve()
        assert ok,p
        prev=i
    cap.release()
    return out
K=np.array([[358.64218,0,160],[0,358.64218,120],[0,0,1]],np.float32)
E=np.array([[1.,0.,0.,.032],[0.,-.8,-.6,.45],[0.,.6,-.8,1.35]],np.float32)
def aimask(mask):
    return (np.uint8(mask)>0).astype(np.float32)
def video_write(path,frames,crf=None):
    import subprocess
    path.parent.mkdir(parents=True,exist_ok=True)
    n,h,w,_=frames.shape
    opt=[] if crf is None else ['-crf',str(crf)]
    p=subprocess.Popen(['ffmpeg','-v','error','-n','-f','rawvideo','-pix_fmt','rgb24','-s',f'{w}x{h}','-r','30','-i','pipe:0','-an','-threads','1','-c:v','libx264',*opt,'-pix_fmt','yuv420p','-movflags','+faststart',str(path)],stdin=subprocess.PIPE)
    p.stdin.write(np.ascontiguousarray(frames[:,:,:,::-1]).tobytes());p.stdin.close();assert p.wait()==0

