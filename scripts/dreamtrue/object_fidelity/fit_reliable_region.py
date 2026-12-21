"""Train spatial reliability from real MiniWorld C errors. GT only defines targets here."""
import time,json,sys,math
from regional_reliability import *
from rgb_io import key,rows,sha
from scipy.stats import rankdata
cache=P(os.environ['mc'])
gt=P(os.environ['scene'])/'gt'
def center(mask):
    m=cv2.moments(mask.astype('f'))
    if m['m00']<20:return None
    return np.array((m['m10'],m['m01']))/m['m00']
def supervise(signal,target):
    v=signal[:,:,3].astype('f')/255.
    m=np.maximum(v,signal[:,:,4].astype('f')/255.)
    visible=(target[:,:,7]>0).astype('f')
    support=(target[:,:,8]>0).astype('f')
    c,b=center(m),center(support)
    if b is None or c is None or np.max(abs(c-b))>56:return None
    h=np.c_[np.eye(2),np.rint(c-b)].astype('f')
    z=cv2.warpAffine(np.dstack([target[:,:,:3].astype('f')/255.,visible]),h,(128,128))
    im=signal[:,:,:3].astype('f')/255.;g=z[:,:,:3];hit=z[:,:,3]
    def smooth(x,k=5):return cv2.blur(x,(k,k))
    e=(cv2.cvtColor(im,cv2.COLOR_BGR2GRAY));truth=cv2.cvtColor(g,cv2.COLOR_BGR2GRAY)
    high=lambda t:t-cv2.GaussianBlur(t,(0,0),1.38)
    old=high(e);a=high(truth)
    # One-pixel target tolerance for texture. Ignore orientation/position deviations
    # as far as they can be explained by moving the whole subject on the screen.
    detail=np.min([smooth(np.abs(old-np.roll(a,(u,w),axis=(0,1))),5)for u,w in [(0,0),(1,0),(-1,0),(0,1),(0,-1)]],0)
    texture=np.exp(-detail/(.035+smooth(abs(a))*.95))
    color=np.exp(-smooth(np.abs(im-g).mean(2),5)*6.)
    appearance=np.clip(.6*texture+.4*color,0,1)
    spatial=smooth(hit*(.3+.7*v))
    goodness=appearance*(.30+.70*spatial)
    weight=cv2.dilate(m,np.ones((5,5),'uint8'))
    out=np.stack([goodness,texture,spatial,weight],-1).astype('f')
    return cv2.resize(out,(32,32),interpolation=cv2.INTER_AREA)
def dataset(part,dry):
    permitted={key(r)for r in rows(part)if r['split']=='train'}
    sources=sorted((cache/'emitted_supervision').glob(part+'_4000_*.npz'))
    assert len(sources)==(96 if part=='fit'else 48)
    if dry:sources=sorted(sources,key=lambda f:-f.stat().st_size)[:3]
    featureset=[];targets=[];names=[]
    keycount=0;strong=0
    for source in sources:
        name=source.stem[9:]
        assert name in permitted
        labels=np.load(source)['labels']
        # Only train split is upsampled on histories the original generation got wrong.
        n=len(labels)
        times=np.unique(np.rint(np.linspace(1,n-1,min(n-1,15))).astype(int))
        if part=='fit':
            worst=np.argsort(labels[1:,0]+(labels[1:,5]<.35)*.9)[:5]+1
            times=np.unique(np.r_[times,worst])
        with np.load(cache/'subject_parts_v1'/(part+'4000_'+name+'.npz'))as f:
            raw=f['signal'][times,:6].transpose(0,2,3,1).copy();xy=f['rect'][times]
        with np.load(gt/(name+'.npz'))as f:ref=f['x'][times]
        for x,(u,v),full in zip(raw,xy,ref):
            m=features(x)
            y=supervise(x,full[v:v+128,u:u+128])
            if y is None or y[:,:,3].sum()<6:continue
            featureset.append(m);targets.append(y)
        names.append(name)
        if len(names)%24==0:print('loaded',part,len(names),len(featureset),flush=True)
    tensor=lambda v:torch.from_numpy(np.stack(v)).permute(0,3,1,2)
    return tensor(featureset),tensor(targets),names
@torch.no_grad()
def evaluate(model,pack):
    x,y,names=pack
    model.eval()
    out=torch.cat([model(z).sigmoid()for z in x.split(12)])
    reliability=.54*out[:,0]+.26*out[:,1]+.20*out[:,2]
    same=reliability.mean((1,2),keepdim=True).expand_as(reliability)
    good=y[:,0]
    valid=(y[:,3]>.6)&((good<.36)|(good>.76))
    intra=[]
    for score,z,k in zip(reliability,good,valid):
        bad=k&(z<.36);ok=k&(z>.76)
        if bad.sum()>=4 and ok.sum()>=4:
            intra.append(float(score[ok].mean()-score[bad].mean()))
    target=good[valid]>.76
    def auc(q):
        r=rankdata(q[valid].numpy())
        n=float(target.sum())
        return float((r[target.numpy()].sum()-n*(n+1)/2)/(n*(len(r)-n)))
    return dict(count=len(x),points=int(valid.sum()),clean=int(target.sum()),model=auc(reliability),
       frame=auc(same),mixed=len(intra),fraction=float(np.mean(np.array(intra)>0))if intra else None)
def main(phase):
    torch.set_num_threads(1);torch.manual_seed(1312)
    dry=phase=='probe';st=time.monotonic()
    fit=dataset('fit',dry)
    dev=dataset('dev',dry)
    assert not set(fit[2])&set(dev[2])
    model=ReliableRegion().to(memory_format=torch.channels_last)
    optim=torch.optim.AdamW(model.parameters(),lr=.0022,weight_decay=.022)
    n=7 if dry else 840
    for step in range(n):
        k=torch.randint(len(fit[0]),(16,))
        x=fit[0][k];y=fit[1][k]
        if step%2:x=x.flip(3);y=y.flip(3)
        out=model(x)
        w=y[:,3:4]
        error=(F.binary_cross_entropy_with_logits(out,y[:,:3],reduction='none')*w).sum()/(3*w.sum().clamp_min(1.))
        optim.param_groups[0]['lr']=.0022*(.13+.87*math.cos(math.pi*.5*step/n)**2)
        optim.zero_grad(set_to_none=True)
        error.backward()
        optim.step()
        if (step+1)%200==0:print('step',step+1,round(float(error),5),round(time.monotonic()-st,1),flush=True)
    report=evaluate(model,dev)
    dest=home/('readable_region_probe'if dry else 'readable_region')
    assert not dest.with_suffix('.pt').exists()
    torch.save(dict(state=model.state_dict()),dest.with_suffix('.pt'))
    with dest.with_suffix('.json').open('x')as f:
        json.dump(dict(fit=fit[2],dev=dev[2],scores=report,source=sha(P(__file__))),f)
    print('regional',report,'seconds',round(time.monotonic()-st,2))
if __name__=='__main__':main(sys.argv[1])
