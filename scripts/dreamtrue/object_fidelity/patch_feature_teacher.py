"""Independent training teacher. This model never sees development or test data.
No benchmark encoder weights, final CLS, GT bounding boxes at inference or test-time optimization.
"""
import sys,torch,os,hashlib
from safetensors.torch import load_file
from pathlib import Path
from torch.nn import functional as F
WEIGHTS_SHA256='ae1e99fcefd534ed978cdeb8326f08030c96e28b7a81ffcbc98a857c84d14be1'
def sha(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()
def make_teacher():
    repo=Path(os.environ['dino_code'])
    checkpoint=Path('/data1/fangxuebin/models/facebook/dinov2-small/model.safetensors')
    sys.path.insert(0,str(repo))
    from dinov2.hub.backbones import dinov2_vits14
    if sha(checkpoint)!=WEIGHTS_SHA256: raise ValueError('bad DINOv2 weights')
    src=load_file(str(checkpoint))
    sd={}
    # Hugging Face facebook/dinov2-small publishes split query, key and value tensors.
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
    model=dinov2_vits14(pretrained=False)
    model.load_state_dict(sd,strict=True)
    return model.eval().requires_grad_(False).cuda()

def zoom(x,g,region,pair=False):
    n,_,h,w=region.shape
    def stats(m):
        axis=torch.arange(m.shape[1],device=m.device,dtype=torch.float)
        count=m.sum(1)
        p=m/count.clamp_min(1.)[:,None]
        u=(axis*p).sum(1)
        s=(((axis[None]-u[:,None])**2)*p).sum(1).sqrt()
        return torch.where(count>8,u,m.new_full(u.shape,len(axis)/2)),s.clamp_min(5.5)
    cx,sx=stats(region[:,0].sum(1))
    cy,sy=stats(region[:,0].sum(2))
    prop=torch.rand(n//2 if pair else n,4,device=x.device)
    if pair:prop=prop.repeat(2,1)
    size=(torch.maximum(sx,sy)*(4.+4.2*prop[:,0])).clamp(42.,172.)
    # Random perspective-free isotropic framing independent of the reporting metric.
    loc=(torch.arange(196,device=x.device)+.5)/196.-.5
    u=(cx[:,None]+size[:,None]*(loc[None]+(prop[:,1:2]-.5)*.23)+.5)*2./w-1.
    v=(cy[:,None]+size[:,None]*(loc[None]+(prop[:,2:3]-.5)*.23)+.5)*2./h-1.
    grid=torch.stack(torch.broadcast_tensors(u[:,None,:],v[:,:,None]),3)
    return F.grid_sample(torch.cat([x,g,region],1),grid,padding_mode='border',align_corners=False).split((3,3,1),1)
def compare(teacher,x,g,region,temporal):
    rec,original,fg=zoom(x,g,region,temporal)
    def select(z):
        z=(z[:,[2,1,0]].clamp(0,1)-z.new_tensor([.485,.456,.406])[None,:,None,None])/.225
        z=teacher.prepare_tokens_with_masks(z)
        layers=[]
        for i,mod in enumerate(teacher.blocks):
            z=mod(z)
            if i in (2,5,8,10):
                # Normalization of individual patch embeddings, without the class token.
                layers.append(F.normalize(teacher.norm(z[:,1:]).float(),dim=-1))
            if i==10:break
        return layers
    with torch.no_grad():guide=select(original)
    feats=select(rec)
    w=.25+F.avg_pool2d(fg,14,14).flatten(1)
    distance=rec.new_zeros(())
    time=rec.new_zeros(())
    for f,t in zip(feats,guide):
        diff=f-t
        distance=distance+((diff**2).sum(-1)*w).sum()/w.sum()
        if temporal:
            left,right=diff.chunk(2)
            shared=torch.minimum(*w.chunk(2))
            time=time+((left-right).square().sum(-1)*shared).sum()/shared.sum()
    return distance*.25,time*.25
