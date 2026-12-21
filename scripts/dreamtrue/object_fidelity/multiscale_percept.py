"""Independent training teacher. This model never sees development or test data.
No benchmark encoder weights, reporting labels, GT bounding boxes at inference or test-time optimization.
"""
import sys,torch,os,hashlib
from safetensors.torch import load_file
from pathlib import Path
from torch.nn import functional as F
WEIGHTS_SHA256='ae1e99fcefd534ed978cdeb8326f08030c96e28b7a81ffcbc98a857c84d14be1'
def sha(p):
    digest=hashlib.sha256()
    with p.open('rb')as f:
        while True:
            part=f.read(4*1024*1024)
            if not part:break
            digest.update(part)
    return digest.hexdigest()
def make_teacher(kind):
    repo=Path(os.environ['dino_code'])
    files={'reg':('dinov2-with-registers-small','78e7f952c5af83cf6da38f08ff52b062bbe00c1adf39c4c7e0361969f27abae7'),'large':('dinov2-large','399fba97a95f22c36834418bc69373364a99af3a1153da1c0fb31db567c92e23'),'small':('dinov2-small',WEIGHTS_SHA256)}
    name,expected=files[kind]
    checkpoint=Path('/data1/fangxuebin/models/facebook')/name/'model.safetensors'
    sys.path.insert(0,str(repo))
    from dinov2.hub.backbones import dinov2_vits14,dinov2_vitl14,dinov2_vits14_reg
    if sha(checkpoint)!=expected: raise ValueError('bad DINOv2 weights')
    src=load_file(str(checkpoint))
    sd={}
    # Hugging Face facebook/dinov2-small publishes split query, key and value tensors.
    for dst,orig in [('cls_token','embeddings.cls_token'),('mask_token','embeddings.mask_token'),
                     ('pos_embed','embeddings.position_embeddings')]:
        sd[dst]=src.pop(orig)
    for ext in ('weight','bias'):
        sd['patch_embed.proj.'+ext]=src.pop('embeddings.patch_embeddings.projection.'+ext)
        sd['norm.'+ext]=src.pop('layernorm.'+ext)
    if kind=='reg':sd['register_tokens']=src.pop('embeddings.register_tokens')
    for i in range(24 if kind=='large'else 12):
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
    model={'reg':dinov2_vits14_reg,'large':dinov2_vitl14,'small':dinov2_vits14}[kind](pretrained=False)
    model.load_state_dict(sd,strict=True)
    return model.eval().requires_grad_(False).cuda()

from patch_feature_teacher import zoom
def semantic(teacher,x,gt,full):
    # Shared jitter of the zoom, colour response, and optical sharpness for each pair.
    rec,source,fg=zoom(x,gt,full,True)
    n=len(x)
    adjust=torch.rand((n//2,5,1,1),device=x.device).repeat(2,1,1,1)-.5
    def extract(z):
        z=z+.32*adjust[:,3:4]*(z-F.avg_pool2d(z,3,1,1,count_include_pad=False))
        z=z*(1+.15*adjust[:,:3])+.04*adjust[:,4:]
        z=(z[:,[2,1,0]].clamp(0,1)-z.new_tensor([.485,.456,.406])[None,:,None,None])/.225
        z=teacher.prepare_tokens_with_masks(z)
        tokens=[]
        for i,b in enumerate(teacher.blocks):
            z=b(z)
            if i in ((5,11,17,21)if len(teacher.blocks)==24 else (2,5,8,10)):
                tokens.append(F.normalize(teacher.norm(z[:,1+teacher.num_register_tokens:]).float(),dim=-1))
        # Semantic identity, compared to the actual training image (no temporal freezing).
        item=F.layer_norm(teacher.norm(z[:,0]).float(),[z.size(2)])
        return tokens,item
    with torch.no_grad():r,s=extract(source)
    p,t=extract(rec)
    w=.25+F.avg_pool2d(fg,14,14).flatten(1)
    err=rec.new_zeros(())
    dyn=rec.new_zeros(())
    for i,j in zip(r,p):
        d=i-j
        err=err+((d**2).sum(-1)*w).sum()/w.sum()
        left,right=d.chunk(2)
        shared=torch.minimum(*w.chunk(2))
        dyn=dyn+((left-right).square().sum(-1)*shared).sum()/shared.sum()
    # Render whole appearance and agree with the actual *change* of a feature over time.
    semantic_loss=F.smooth_l1_loss(t,s,beta=.25)
    a,b=(t-s).chunk(2)
    change=F.smooth_l1_loss(a,b,beta=.35)
    return .25*err,.25*dyn,semantic_loss,change

