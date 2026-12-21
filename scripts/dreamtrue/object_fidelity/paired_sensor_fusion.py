"""Learn to trust complementary forecasts of the same commanded manipulation.
All cameras and image inputs are synchronized by issued time. Fusion sees the current
frame, first observation, and earlier internally generated history, never a target crop.
"""
from aligned_radiance import *
class TwinDecoder(nn.Module):
    def __init__(self,style):
        super().__init__()
        self.style=style
        g=torch.arange(128,dtype=torch.float)
        self.register_buffer('grid',torch.stack(torch.broadcast_tensors(g[None],g[:,None]),-1)[None])
        self.local=nn.Sequential(nn.PixelUnshuffle(2),conv((27+3+6+3+6+5)*4,88,1),stage(88,2))
        self.kind=nn.Sequential(nn.PixelUnshuffle(2),conv((18+6+6)*4,64,1),stage(64,2))
        self.mixer=nn.Sequential(conv(88*2+64,120,1),stage(120,1),conv(120,168,3,2),stage(168,3))
        self.context=nn.Sequential(conv(168,192,3,2),stage(192,3),nn.Conv2d(192,128*4,3,padding=1),nn.PixelShuffle(2))
        self.snap=nn.Sequential(conv(128+168,152,1),stage(152,2),nn.Conv2d(152,112*4,3,padding=1),nn.PixelShuffle(2))
        self.adjust=nn.Sequential(conv(112+88*2+64,104,1),stage(104,2),nn.Conv2d(104,16*4,3,padding=1),nn.PixelShuffle(2))
        self.read=nn.Sequential(nn.PixelUnshuffle(2),conv((12+24+9+16)*4,96,1),stage(96,1))
        self.final=nn.Sequential(conv(112+96,104,1),stage(104,3),nn.Conv2d(104,17*4,3,padding=1),nn.PixelShuffle(2))
        for l in (self.final,self.adjust):
            l[-2].weight.data.mul_(.04);nn.init.zeros_(l[-2].bias)
    def forward(self,left,right,mem):
        b,a,img,ref,field=left
        c,d,aux,old,alternative=right
        if self.style=='single':
            c,d,aux,old,alternative=b,a,img,ref,field
        one=cat(b,a,high(a),img,high(img),ref)
        two=cat(c,d,high(d),aux,high(aux),old)
        f,g=self.local(torch.cat([one,two],0)).chunk(2)
        sig=self.kind(cat(mem,high(mem[:,:3]),high(mem[:,14:17])))
        core=self.mixer(cat(f,g,sig))
        mid=self.snap(cat(core,self.context(core)))
        v=self.adjust(cat(mid,f,g,sig)).float()
        with torch.autocast('cuda',enabled=False):
            # Each donor has its own local corrective displacement. The learned
            # reliability is spatial and is also supervised against training images.
            flow=v[:,:8].unflatten(1,(4,2)).tanh()*2.8
            val=cat(img,aux,field,alternative).unflatten(1,(4,3))
            src=F.grid_sample(val.flatten(0,1).float(),((self.grid+flow.flatten(0,1).permute(0,2,3,1)-63.5)/64.),align_corners=False,padding_mode='border').unflatten(0,(len(v),4))
            if self.style=='fixed':src=val
            trust=v[:,8:12]+v.new_tensor([.4,.0,-2.2,-2.4])[None,:,None,None]
            weight=trust.softmax(1).unsqueeze(2)
            detail=src.flatten(0,1)
            smooth=sharp(detail).unflatten(0,(len(v),4))
            fuse=(weight*src).sum(1)
            deviation=(weight*(src-fuse[:,None]).square()).sum(1)
            low=(src[:,0]-src[:,1]).abs()
            highpass=high(detail).unflatten(0,(len(v),4)).flatten(1,2)
            clues=cat(src.flatten(1,2),highpass,fuse,deviation,low,v)
        raw=self.final(cat(mid,self.read(clues))).float()
        mixtures=raw[:,3:15].unflatten(1,(4,3)).tanh()
        final=fuse+.060*raw[:,:3]+.51*(mixtures*smooth).sum(1)
        window=(1.-(self.grid-63.5).abs().amax(-1)/64.).mul(5.).clamp(0.,1.)
        rgb=img+(final-img)*window[:,None]
        return rgb,src,flow,trust,raw[:,15:]
@torch.no_grad()
def sources(prior,restore,p1,p2,x1,x2,mem,ref,org,tf):
    p=torch.cat([p1,p2],0);uv=torch.cat([x1,x2],0)
    with torch.autocast('cuda',enabled=False):
        first=F.grid_sample(ref.repeat(2,1,1,1),(uv-63.5)/64.,align_corners=False)
    layer=prior(p,uv,ref.repeat(2,1,1,1),org.repeat(2,1),tf.repeat(2,1,1,1))[0]
    base,colour,*_=restore(p,layer,mem.repeat(2,1,1,1),uv,ref.repeat(2,1,1,1))
    return [tuple(x.chunk(2)[k].float()for x in (p,layer,base,first,colour))for k in (0,1)]

