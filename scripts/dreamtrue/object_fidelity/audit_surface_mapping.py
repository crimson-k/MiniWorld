"""Evaluate correspondences only after the development predictions have been made."""
from emit_surface import tensor,Transport,torch,np,S,bgr,nframes,key,area,root,robot,json,read_rows
from common import D
from prepare_surface_labels import label_maps
import sys,time
from torch.nn import functional as F
@torch.no_grad()
def infer(net,r):
    first=tensor(bgr(D/r['video'],[0]))
    idx=np.arange(0,nframes(r),4)
    with np.load(S/'native_dev_4000'/'raw'/(key(r)+'.npz'))as f:g=f['bgr']
    cur=tensor(g[idx]);prev=tensor(g[(idx-1).clip(0)])
    render=tensor(robot(r,idx))
    out=[]
    for i in torch.arange(len(cur),device='cuda').split(16):
        with torch.autocast('cuda',torch.bfloat16):
            y,(_,uv,m,a,b,warp)=net(cur[i],first.expand(len(i),-1,-1,-1),render[i],prev[i])
        p=(uv+1)*uv.new_tensor([160,120])[None,:,None,None]-.5
        out.append(torch.cat([cur[i],y,warp,p,m.sigmoid(),a.sigmoid(),b.sigmoid()],1).permute(0,2,3,1).cpu().numpy())
    return np.concatenate(out)
def score(out,r):
    # Ground truth is never passed to infer().
    with np.load(S/'gt'/(key(r)+'.npz'))as f:gt=f['x'];pose=f['pose']
    visible=gt[...,7]>0
    field=label_maps(pose,gt[...,8],gt[...,7])
    y=gt[...,:3].astype('f')/255.
    v=out[...,11]>.5
    start=np.linalg.norm(pose[:,:3]-pose[0,:3],axis=-1)<.008
    angle=np.abs(pose[:,3:]@pose[0,3:])>np.cos(7.5*np.pi/360)
    still=np.minimum.accumulate(start&angle)
    result={}
    for label,sel in [('before',still),('after',~still)]:
        tube=sel[:,None,None]&visible
        if not tube.any():continue
        hits=tube&(field[...,2]>0)
        q=out[hits]
        area=(v|visible)&sel[:,None,None]
        data={'count':int(tube.sum()),'visible_iou':float((tube&v).sum()/max(1,area.sum())),'repeat':float(hits.sum()/tube.sum())}
        if len(q):
            error=np.linalg.norm(q[:,9:11]-field[hits,:2]/32.,axis=1)
            w=lambda x:float(x.mean())
            data.update(median_epe=float(np.median(error)),within2=w(error<2.),within4=w(error<4.),initial=w(q[:,14]),warp_weight=w(q[:,11]*q[:,13]*q[:,15]))
            for i,k in enumerate(['raw','output','warped']):
                data[k]=w(np.abs(q[:,3*i:3*i+3]-y[hits]))*255.
        result[label]=data
    return result
def run(probe):
    torch.set_num_threads(1)
    torch.backends.cudnn.allow_tf32=True
    net=Transport().cuda().to(memory_format=torch.channels_last).eval()
    s=torch.load(root/'surface_4800.pt',map_location='cpu',weights_only=False)
    net.load_state_dict(s['model'])
    table={(z['task'],z['episode'])for z in json.loads((area/'development_inputs.json').read_text())if z['tag']=='GT'}
    pool=sorted([r for r in read_rows('dev')if (r['task'],r['source_episode_index'])in table],key=nframes,reverse=True)
    assert len(pool)==8 and not set(s['keys']).intersection(map(key,pool))
    values={}
    for r in pool[:1 if probe else 8]:
        pred=infer(net,r)
        values[key(r)]=score(pred,r)
        print(key(r),'scored')
    for lab in ['before','after']:
        x=[v[lab]for v in values.values()if lab in v]
        print(lab,{k:round(float(np.mean([a[k]for a in x if k in a])),4)for k in x[0]})
    if not probe:
        with (root/'surface_4800_surface'/'correspondence_report.json').open('x') as f:json.dump(values,f,indent=2)
if __name__=='__main__':run('--probe'in sys.argv)

