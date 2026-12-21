"""Memento (arXiv 2606.14667, Appendix D.3) single-shot subject consistency.

This is an independent implementation. The paper does not give a numeric sampling
interval. MiniWorld uses every frame and additionally reports stride 4. Both use the
entire camera image resized to 280x210, with no motion gating or object annotations.
"""
import argparse, csv, hashlib, json, os, statistics, sys, time
from collections import Counter, defaultdict
from pathlib import Path
import cv2
import numpy as np
import torch
from torch.nn import functional as F
from safetensors.torch import load_file

WEIGHTS_SHA256='d73036b56966966d07975d696bde331762f37297e2f095de8cea0040c3aa0841'
SETTINGS=dict(name='Memento subject consistency',reference='https://arxiv.org/html/2606.14667v1#A4.SS3',
              weights='facebook/dinov2-base',weights_sha256=WEIGHTS_SHA256,encoder='dinov2_vitb14',
              feature='CLS, final LayerNorm, L2 normalized',precision='float32',resize_wh=[280,210],
              interpolation='bicubic, antialias, uint8',normalization='ImageNet',crop=None,
              strides=[1,4],fps=30,first_index=0,exclude_self=True,
              reduction='0.5 * (mean cos(next,prev) + mean cos(next,first)), mean per video',
              motion_penalty=False)
def sha(p):
    h=hashlib.sha256()
    with Path(p).open('rb') as f:
        for chunk in iter(lambda:f.read(2**20),b''):h.update(chunk)
    return h.hexdigest()
def atomic(path,data):
    path=Path(path)
    path.parent.mkdir(parents=True,exist_ok=True)
    temp=path.with_suffix('.tmp'+str(os.getpid()))
    temp.write_text(json.dumps(data,ensure_ascii=False,allow_nan=False,indent=2)+'\n')
    os.replace(temp,path)
def network(repo,checkpoint):
    """Use the original facebookresearch DINOv2 backbone and positional interpolation."""
    sys.path.insert(0,str(repo))
    from dinov2.hub.backbones import dinov2_vitb14
    if sha(checkpoint)!=WEIGHTS_SHA256: raise ValueError('bad DINOv2 weights')
    src=load_file(str(checkpoint))
    sd={}
    # Hugging Face facebook/dinov2-base publishes split query, key and value tensors.
    for dst,orig in [('cls_token','embeddings.cls_token'),('mask_token','embeddings.mask_token'),
                     ('pos_embed','embeddings.position_embeddings')]:
        sd[dst]=src.pop(orig)
    for ext in ('weight','bias'):
        sd['patch_embed.proj.'+ext]=src.pop('embeddings.patch_embeddings.projection.'+ext)
        sd['norm.'+ext]=src.pop('layernorm.'+ext)
    for i in range(12):
        op='blocks.'+str(i)+'.'
        ip='encoder.layer.'+str(i)+'.'
        for j in ('1','2'):
            sd[op+'ls'+j+'.gamma']=src.pop(ip+'layer_scale'+j+'.lambda1')
        for ext in ('weight','bias'):
            for orig,dst in [('norm1','norm1'),('norm2','norm2'),('mlp.fc1','mlp.fc1'),('mlp.fc2','mlp.fc2'),
                             ('attention.output.dense','attn.proj')]:
                sd[op+dst+'.'+ext]=src.pop(ip+orig+'.'+ext)
            sd[op+'attn.qkv.'+ext]=torch.cat([src.pop(ip+'attention.attention.'+a+'.'+ext) for a in ('query','key','value')])
    assert not src, list(src)
    model=dinov2_vitb14(pretrained=False)
    model.load_state_dict(sd,strict=True)
    return model.eval().requires_grad_(False).cuda()
def metrics(features):
    """Do not count frame zero compared to itself. Each video gets equal weight."""
    f=F.normalize(features.double(),dim=-1)
    assert f.shape[0]>=5 and torch.isfinite(f).all() and torch.allclose(f.norm(dim=1),torch.ones_like(f[:,0]))
    vals={}
    for stride,suffix in [(1,''),(4,'_stride4')]:
        g=f[::stride]
        a=(g[1:]*g[:-1]).sum(-1).mean().item()
        b=(g[1:]*g[:1]).sum(-1).mean().item()
        vals['adjacent'+suffix]=a
        vals['first'+suffix]=b
        vals['subject_consistency'+suffix]=(a+b)/2
    return vals
def check_formula():
    ident=metrics(torch.ones(9,7))
    assert all(abs(x-1)<1e-12 for x in ident.values())
    feat=torch.eye(2)[torch.arange(9)%2]
    m=metrics(feat)
    assert m['adjacent']==0 and m['first']==.5 and m['subject_consistency']==.25 and m['subject_consistency_stride4']==1
    assert metrics(torch.tensor([[1.],[-1.],[1.],[-1.],[1.]]))['adjacent']==-1
def decode(row):
    f=Path(row['source'])
    digest=sha(f)
    assert digest==row.get('sha256',digest),f
    cap=cv2.VideoCapture(str(f),cv2.CAP_FFMPEG,[cv2.CAP_PROP_N_THREADS,1])
    n=int(row['frames'])
    try:
        assert cap.isOpened() and abs(cap.get(5)-30)<.01,(f,cap.get(5))
        available=int(cap.get(7))
        assert available==n or (row['tag']=='GT' and 0<=available-n<=3),(f,n,available)
        rgb=np.empty((n,240,320,3),np.uint8)
        for i in range(n):
            ok,bgr=cap.read()
            assert ok and bgr.shape==(240,320,3),(f,i)
            cv2.cvtColor(bgr,cv2.COLOR_BGR2RGB,dst=rgb[i])
    finally:cap.release()
    return digest,available,rgb
@torch.inference_mode()
def extract(model,rgb,batch):
    tokens=[]
    mean=torch.tensor([.485,.456,.406],device='cuda')[None,:,None,None]
    std=torch.tensor([.229,.224,.225],device='cuda')[None,:,None,None]
    for x in torch.from_numpy(rgb).split(batch):
        x=x.permute(0,3,1,2).cuda().float()
        x=F.interpolate(x,size=(210,280),mode='bicubic',antialias=True,align_corners=False)
        x=x.round().clamp_(0,255).div_(255.)
        feats=model((x-mean)/std)
        assert feats.shape==(len(x),768) and feats.dtype==torch.float32
        tokens.append(feats)
    return torch.cat(tokens).cpu()
def group(rows):
    d=defaultdict(list)
    for r in rows:d[r['tag']].append(r)
    fields=['subject_consistency','adjacent','first','subject_consistency_stride4','adjacent_stride4','first_stride4']
    return {k:dict(n=len(v),**{m:statistics.fmean(r[m]for r in v)for m in fields}) for k,v in sorted(d.items())}
def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('manifest',type=Path)
    p.add_argument('output',type=Path)
    p.add_argument('--repo',type=Path,default=Path(os.environ.get('dino_code','')))
    p.add_argument('--checkpoint',type=Path,default=Path(os.environ.get('diroot',''))/'model.safetensors')
    p.add_argument('--batch',type=int,default=64)
    p.add_argument('--shard',type=int,default=0)
    p.add_argument('--shards',type=int,default=1)
    p.add_argument('--probe',action='store_true')
    a=p.parse_args()
    check_formula()
    cv2.setNumThreads(1);torch.set_num_threads(2)
    torch.backends.cuda.matmul.allow_tf32=False
    torch.backends.cudnn.allow_tf32=False
    torch.backends.cudnn.benchmark=False
    t=time.monotonic()
    allrows=json.loads(a.manifest.read_text())
    ids={(r['task'],int(r['episode']),r['tag']) for r in allrows}
    assert len(ids)==len(allrows) and 0<=a.shard<a.shards
    assert all(isinstance(r['frames'],int) for r in allrows)
    rows=allrows[a.shard::a.shards]
    if a.probe:rows=[max(rows,key=lambda r:r['frames'])]
    model=network(a.repo,a.checkpoint)
    print('loaded',round(time.monotonic()-t,3),'seconds, videos',len(rows),flush=True)
    results=[]
    cache=a.output.parent/('part_'+a.output.stem)
    cache.mkdir(exist_ok=True,parents=True)
    key=hashlib.sha256((json.dumps(SETTINGS)+sha(Path(__file__))).encode()).hexdigest()
    for i,r in enumerate(rows):
        assert r['sample_id'].replace('_','').replace('-','').isalnum()
        path=cache/(r['sample_id']+'.json')
        if not a.probe and path.exists():
            cached=json.loads(path.read_text())
            assert cached['signature']==key and cached['sha256']==sha(r['source']) and cached['frames']==r['frames']
            results.append(cached)
            continue
        start=time.monotonic()
        digest,avail,rgb=decode(r)
        f=extract(model,rgb,a.batch)
        scores=metrics(f)
        rec={**r,**scores,'sha256':digest,'actual_frames':avail,'signature':key}
        if a.probe:
            # Independent float64 cosine calculation for both strides.
            z=f.double().numpy()
            z=z/np.linalg.norm(z,axis=-1,keepdims=True)
            for stride,ext in [(1,''),(4,'_stride4')]:
                y=z[::stride]
                ref=np.mean([(np.dot(v,u)+np.dot(v,y[0]))/2 for u,v in zip(y,y[1:])])
                assert abs(ref-scores['subject_consistency'+ext])<1e-10
        results.append(rec)
        atomic(path,rec)
        if i%10==0 or i==len(rows)-1:
            print('video',i+1,'of',len(rows),r['sample_id'],len(f),'time',round(time.monotonic()-start,3),'elapsed',round(time.monotonic()-t,2),'gpu_peak_MiB',round(torch.cuda.max_memory_allocated()/2**20),'score',round(scores['subject_consistency'],7),flush=True)
    assert len(results)==len(rows)
    by_group=group(results)
    out={'configuration':SETTINGS,'code_sha256':sha(Path(__file__)),'manifest_sha256':sha(a.manifest),
         'summary':by_group,'rows':results}
    atomic(a.output,out)
    for name,x in by_group.items():
        print(name,x['n'],round(x['subject_consistency'],7),round(x['subject_consistency_stride4'],7),flush=True)
if __name__=='__main__':main()

