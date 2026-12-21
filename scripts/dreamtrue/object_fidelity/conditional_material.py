"""Appearance repair using hierarchy-conditioned pixel tokens.
This is a specialist restoration module, not a reproduction of the PixRestore model.
The rollout API accepts only predicted fields and the RGB reference.
"""
from lit_robot_model import cat,high,sharp,conv,stage,nn,F,torch
from aligned_radiance import AlignedRadiance
from patch_feature_teacher import make_teacher
class Attn(nn.Module):
    def __init__(self,c=256,cross=True):
        super().__init__()
        self.cross=cross
        self.query=nn.Sequential(nn.LayerNorm(c),nn.Linear(c,c))
        self.context=nn.Sequential(nn.LayerNorm(c),nn.Linear(c,2*c))
        self.q_norm=nn.LayerNorm(64)
        self.k_norm=nn.LayerNorm(64)
        self.expand=nn.Linear(c,c)
        self.ffn=nn.Sequential(nn.LayerNorm(c),nn.Linear(c,c*3),nn.GELU(approximate='tanh'),nn.Linear(c*3,c))
    def forward(self,v,m):
        n,t,c=v.shape
        q=self.query(v).reshape(n,t,c//64,64)
        src=m if self.cross else v
        k,u=self.context(src).reshape(n,-1,2,c//64,64).unbind(2)
        a=F.scaled_dot_product_attention(self.q_norm(q).transpose(1,2).to(u.dtype),self.k_norm(k).transpose(1,2).to(u.dtype),u.transpose(1,2))
        v=v+self.expand(a.transpose(1,2).flatten(2))
        return v+self.ffn(v)

def feat(teacher,x):
    # Frozen teacher inputs never include a future frame or masks.
    x=F.interpolate(x,(224,224),mode='bicubic',align_corners=False)
    x=(x[:,[2,1,0]].clamp(0.,1.)-x.new_tensor([.485,.456,.406])[None,:,None,None])/.225
    z=teacher.prepare_tokens_with_masks(x);views=[]
    for i,blk in enumerate(teacher.blocks):
        z=blk(z)
        if i in (2,5,8,11):
            views.append(F.normalize(teacher.norm(z[:,1:]).float(),dim=-1))
    return torch.stack(views,2)
class Responsive(AlignedRadiance):
    def __init__(self,variant):
        super().__init__('context')
        self.kind=variant
        self.parts=nn.ModuleList(nn.Linear(384,256) for _ in range(4))
        self.reliable=nn.Sequential(nn.LayerNorm(256),nn.Linear(256,88),nn.GELU(),nn.Linear(88,1))
        self.emb=nn.Parameter(torch.randn(1,256,256)*.018)
        self.stem=nn.Sequential(nn.PixelUnshuffle(2),conv((27+3+3+6+6+6)*4,80,1),stage(80,2))
        self.encoder=nn.Sequential(conv(80,128,3,2),stage(128,2),conv(128,224,3,2),stage(224,2),conv(224,256,1))
        self.cross=nn.ModuleList(Attn(256,b%2==0) for b in range(6))
        self.dec=nn.Sequential(conv(512,208,1),stage(208,2),nn.Conv2d(208,144*4,3,padding=1),nn.PixelShuffle(2),
            stage(144,2),nn.Conv2d(144,80*4,3,padding=1),nn.PixelShuffle(2))
        self.rgb=nn.Sequential(conv(80*2,96,1),stage(96,3),nn.Conv2d(96,4*12,3,padding=1),nn.PixelShuffle(2))
        self.rgb[-2].weight.data.mul_(.02);nn.init.zeros_(self.rgb[-2].bias)
    def adapt(self,x,base,mem,uv,ref,teacher):
        with torch.no_grad():
            prior=super().forward(x,base,mem,uv,ref)
            src,proj,coverage=prior[:3]
            vis=x[:,3:4]*coverage
            dyed=src+(proj-src)*vis
            raw=torch.cat([src,dyed],0)
            if self.kind=='album':raw=torch.cat([raw,ref[:,:3]],0)
            values=feat(teacher,raw)
        n=len(x)
        clues=self.stem(cat(x,src,base,high(src),high(dyed),mem[:,:6]))
        hidden=self.encoder(clues)
        b=hidden.flatten(2).transpose(1,2)
        y=torch.stack([layer(f*19.596)for layer,f in zip(self.parts,values.unbind(2))],2)
        predicted=self.reliable(y).squeeze(-1).float()
        weights=predicted.softmax(2)
        guide=(weights[:,:,:,None].to(y.dtype)*y).sum(2)
        banks=torch.cat(guide.split(n),1)
        if self.kind=='uniform':banks=torch.cat(y.mean(2).split(n),1)
        if self.kind=='nohint':banks=banks*0.
        seq=b+self.emb.to(b.dtype)
        for layer in self.cross:seq=layer(seq,banks)
        m=self.dec(cat(hidden,seq.transpose(1,2).reshape_as(hidden)))
        change=self.rgb(cat(clues,m)).float()
        support=(1.-(self.grid-63.5).abs().amax(-1)/64.).mul(5.).clamp(0.,1.)
        rgb=src+support[:,None]*(.04*change[:,:3]+.54*change[:,3:6].tanh()*sharp(src)
             +.45*change[:,6:9].tanh()*sharp(dyed)+.18*change[:,9:12].tanh()*(dyed-src))
        return (rgb,*prior[1:]),(values[:2*n],predicted[:2*n])
    def estimate_trust(self,ctx,target,teacher):
        forecasts,scores=ctx
        with torch.no_grad():
            target=feat(teacher,target)
            quality=(forecasts*target.repeat(2,1,1,1)).sum(-1)
            target_probs=(quality*9.).softmax(2)
        loss=F.kl_div(scores.log_softmax(-1),target_probs,reduction='none').sum(-1).mean()
        return loss

