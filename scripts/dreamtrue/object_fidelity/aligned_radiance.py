"""Align a learned moving point surface to the forecast before transferring texture.
The compositing gate is learned, with a separate residual for disocclusions and shadows.
"""
from lit_robot_model import cat,high,sharp,conv,stage,nn,F,torch
class AlignedRadiance(nn.Module):
    def __init__(self,mode):
        super().__init__()
        self.mode=mode
        g=torch.arange(128,dtype=torch.float)
        self.register_buffer('grid',torch.stack(torch.broadcast_tensors(g[None],g[:,None]),-1)[None])
        self.embed=nn.Sequential(nn.PixelUnshuffle(2),conv((27+3+6+5+6)*4,96,1),stage(96,2))
        self.colour=nn.Sequential(nn.PixelUnshuffle(2),conv(4*(18+6),72,1),stage(72,2))
        self.compare=nn.Sequential(conv(96+72,104,1),stage(104,1),conv(104,144,3,2),stage(144,3))
        self.context=nn.Sequential(conv(144,176,3,2),stage(176,3),nn.Conv2d(176,112*4,3,padding=1),nn.PixelShuffle(2))
        self.fine=nn.Sequential(conv(144+112,136,1),stage(136,2),nn.Conv2d(136,88*4,3,padding=1),nn.PixelShuffle(2))
        self.align=nn.Sequential(conv(88+96+72,96,1),stage(96,2),nn.Conv2d(96,4*5,3,padding=1),nn.PixelShuffle(2))
        self.read=nn.Sequential(nn.PixelUnshuffle(2),conv((18+6+3+3+5)*4,80,1),stage(80,1))
        self.enhance=nn.Sequential(conv(96+88+80,104,1),stage(104,3),nn.Conv2d(104,20*4,3,padding=1),nn.PixelShuffle(2))
        for layer in [self.enhance,self.align]:
            layer[-2].weight.data.mul_(.04);nn.init.zeros_(layer[-2].bias)
    def forward(self,x,base,mem,uv,ref):
        with torch.autocast('cuda',enabled=False):
            first=F.grid_sample(ref,(uv-63.50)/64.,align_corners=False)
        baseFeat=self.embed(cat(x,base,high(base),first,high(first[:,:3])))
        source=self.colour(cat(mem,high(mem[:,:3])))
        mid=self.compare(cat(baseFeat,source))
        hidden=self.fine(cat(mid,self.context(mid)))
        adjust=self.align(cat(hidden,baseFeat,source)).float()
        with torch.autocast('cuda',enabled=False):
            flow=4.2*torch.tanh(adjust[:,:2])
            coords=(self.grid+flow.permute(0,2,3,1)-63.5)/64.
            aligned=F.grid_sample(mem,coords,align_corners=False)
            donor=aligned[:,:3]
            truth=aligned[:,14:17]
            rgb=base.float()
            mask=aligned[:,3:4]
            feat=cat(aligned,high(donor),rgb-donor,rgb-truth,adjust)
        texture=self.read(feat)
        out=self.enhance(cat(baseFeat,hidden,texture)).float()
        # Transfer can abstain over wrong geometry, novel materials or occlusions.
        visible=x[:,3:4]
        support=x[:,4:5]
        allow=mask*visible
        z=torch.sigmoid(out[:,:3]-1.3)*allow
        w=torch.sigmoid(out[:,3:6]-1.3)*allow*aligned[:,13:14]
        rgb=base+.055*out[:,6:9]+.62*sharp(base)*out[:,9:12].tanh()
        highres=out[:,12:15].tanh()*.66*sharp(donor)+out[:,15:18].tanh()*.51*sharp(truth)
        if self.mode=='frequency':
            residual=z*sharp(donor-base)+w*sharp(truth-base)+highres*allow
        else:
            residual=z*(donor-base)+w*(truth-base)+highres*allow
        rgb=rgb+residual
        away=(1.-(self.grid-63.5).abs().amax(-1)/64.).mul(5.).clamp(0.,1.)
        field=F.max_pool2d(support,15,1,7) if self.mode!='context' else torch.ones_like(support)
        result=base+(rgb-base)*(field*away[:,None])
        return result,donor,mask,flow,adjust[:,2:3],out[:,18:]

