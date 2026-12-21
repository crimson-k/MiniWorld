"""Audit only. Decompose the same-time disagreement of completed development
videos by a pixel Shapley game. No images, embeddings or test cases are stored.
Never imported from any training or rollout code.
"""
from score_development_full import *
from common import S,D,bgr,video_write
import tempfile
from audit_preview_limit import phases
from common import read_rows as detailed
from torch.nn import functional as F
import cv2,math
@torch.inference_mode()
def attribute(net,gt,pr,mask,crops,valid):
    targets=torch.as_tensor(np.ascontiguousarray(gt[...,::-1]),device='cuda')
    forecasts=torch.as_tensor(np.ascontiguousarray(pr[...,::-1]),device='cuda')
    # Strict interior, silhouette band, hidden part, and surrounding context.
    vis=mask[...,0]>0;full=mask[...,1]>0
    edge=np.stack([cv2.morphologyEx(v.astype('uint8'),cv2.MORPH_GRADIENT,np.ones((5,5),'uint8'))>0 for v in vis])
    near=np.stack([cv2.dilate(z.astype("uint8"),np.ones((9,9),np.uint8))>0 for z in (mask[...,2]>0)])
    sal=np.select([edge,vis,full|near],[1,0,2],default=3)
    region=torch.as_tensor(sal,device='cuda')
    mean=targets.new_tensor([.485,.456,.406],dtype=torch.float)[None,:,None,None]
    std=targets.new_tensor([.229,.224,.225],dtype=torch.float)[None,:,None,None]
    masks=torch.arange(16,device='cuda')
    score=np.zeros((len(gt),16))
    features=torch.empty(len(gt),768,device='cuda')
    for width in np.unique(crops[valid,2]):
        ids=np.flatnonzero(valid&(crops[:,2]==width))
        h=int(width)*3//4
        j,u,v=[torch.as_tensor(a,device='cuda',dtype=torch.long)for a in (ids,crops[ids,0],crops[ids,1])]
        iy=v[:,None,None]+torch.arange(h,device='cuda')[None,:,None]
        ix=u[:,None,None]+torch.arange(int(width),device='cuda')[None,None,:]
        index=(j[:,None,None],iy,ix)
        y=targets[index];x=forecasts[index]
        roi=region[index]
        values=[]
        for t in torch.arange(len(ids),device='cuda').split(4):
            keep=((masks[None,:,None,None]>>roi[t,None])&1).bool()
            f=torch.where(keep[...,None],x[t,None],y[t,None]).flatten(0,1)
            crop=F.interpolate(f.permute(0,3,1,2).float(),(210,280),mode='bicubic',antialias=True,align_corners=False)
            inp=(crop.round().clamp_(0,255).div_(255.)-mean)/std
            feature=F.normalize(net(inp).float(),dim=1).unflatten(0,(len(t),16))
            features[j[t]]=feature[:,0]
            values.append(1.-(feature[:,:1]*feature).sum(-1))
        score[ids]=torch.cat(values).cpu().numpy()
    all=np.zeros((len(gt),4))
    for k in range(4):
        for subset in range(16):
            if (subset>>k)&1:continue
            count=bin(subset).count('1')
            all[:,k]+=(score[:,subset+(1<<k)]-score[:,subset])/(4*math.comb(3,count))
    assert np.abs(all.sum(1)-score[:,-1]).max()<1e-5
    return all,features[valid].cpu()
def audit(tag,probe):
    cv2.setNumThreads(1);torch.set_num_threads(1)
    torch.backends.cuda.matmul.allow_tf32=False;torch.backends.cudnn.allow_tf32=False
    net=enc.network(os.environ['dino_code'],Path(os.environ['diroot'])/'model.safetensors')
    start=time.monotonic()
    sample=sorted(detailed('dev'),key=nframes,reverse=True)
    files=json.loads((root/tag/'summary.json').read_text())
    assert len(files)==len(sample)==48
    table={(a['task'],a['episode']):a for a in files}
    data=[]
    for j,r in enumerate(sample[:1 if probe else len(sample)]):
        row=table[r['task'],r['source_episode_index']]
        idx=list(range(0,nframes(r),4))
        gt=bgr(D/r['video'],idx); pred=bgr(root/tag/(key(r)+'.mp4'),idx)
        with np.load(area/'development48'/(key(r)+'.npz'))as q:
            crops,v,gtvec=q['crops'][::4],q['valid'][::4],q['gt'][::4]
        with np.load(S/'gt'/(key(r)+'.npz'))as q:mask=q['x'][...,[7,8,3]]
        compare='--roundtrip' in sys.argv
        if compare:
            with tempfile.TemporaryDirectory(dir=area/'work')as temp:
                name=Path(temp)/'camera_alignment.mp4'
                video_write(name,bgr(D/r['video'],range(nframes(r))))
                pred=bgr(name,idx)
        part,ref=attribute(net,gt,pred,mask,crops,v)
        check=F.cosine_similarity(ref,torch.from_numpy(gtvec[v]).float(),dim=1)
        assert float(check.min())>.998
        if not compare: assert abs(part[v].sum(1).mean()+row['scores']['same_frame_stride4']-1.)<.00025
        p=phases(r)
        for i in np.flatnonzero(v):
            state=next(h for h in ('at_ref_clear','at_ref_obscured','moved_clear','moved_obscured')if p[h][i*4])
            data.append([r['task'],state,*part[i].tolist()])
        if j%10==0:print(j,len(data),round(time.monotonic()-start,2))
    for name in ['all']+sorted(set([a[0] for a in data]+[a[1] for a in data])):
        x=np.array([a[2:]for a in data if name=='all' or name in a[:2]])
        print(name,len(x),round(x.sum(1).mean(),5),np.round(x.mean(0),5),np.round(x.sum(0)/x.sum(),3))
    if not probe:
        path=root/(tag+'_spatial_attribution'+('_visual_control' if compare else '')+'.json')
        with path.open('x')as f:json.dump(data,f)
if __name__=='__main__':audit(sys.argv[1],'--probe'in sys.argv)

