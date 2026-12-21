"""Cross-view patch retrieval. Reference memory is inferred from this episode's initial RGB.
Training prototypes are averages of small natural details. No simulator asset input.
"""
from surface_dictionary import *
from video_patch_motion import gridread
def transform_initial(dev):
    z=np.arange(24)
    a=z*np.pi/12.
    c,s=np.cos(a),np.sin(a)
    t=torch.tensor(np.stack([c,-s,s,c],1),dtype=torch.float,device=dev).reshape(-1,2,2)
    px=torch.arange(128,device=dev)-63.5
    h=torch.stack(torch.broadcast_tensors(px[None],px[:,None]),-1)
    q=(h.flatten(0,1)[None]@t).view(-1,128,128,2)
    shifts=q.new_tensor([[.0,.0],[.0,-1.],[-1.,.0],[1.,1.]])
    return torch.cat([q+shifts[torch.arange(len(q),device=dev)%4,None,None],q[:1]+shifts[1:,None,None]],0)/64.
@torch.no_grad()
def make_bank(net,img):
    coords=transform_initial(img.device)
    b,t=len(img),len(coords)
    x=F.grid_sample(img.repeat_interleave(t,0),coords.repeat(b,1,1,1),mode='bicubic',padding_mode='border',align_corners=False).clamp(0.,1.)
    vis=F.avg_pool2d(x[:,3:4],4).flatten(1)
    rgb=x[:,:3]
    with torch.autocast('cuda',torch.bfloat16):
        code=flatten(net.memory(rgb))
    hp=flatten(patch(sharp(rgb)))
    rank=vis+.31*hp.abs().mean(-1).clamp_max(.2)
    i=rank.topk(184,dim=1).indices
    val=cat(code.transpose(1,2),hp.transpose(1,2),vis[:,None]).transpose(1,2)
    packed=val.gather(1,i[:,:,None].expand(-1,-1,val.shape[2])).view(b,-1,val.shape[2])
    return packed.half()
@torch.no_grad()
def global_bank():
    c=torch.load(root/'photoBank16k.pt',weights_only=False,map_location='cpu')
    assert set(c['keys'])==set(map(known,rows('fit')))
    return torch.cat([c['embedding'],c['detail']*c['strength'][:,None],torch.ones(len(c['support']),1)],1).half().cuda()
def select(keys,v,q):
    sim=torch.bmm(q.half(),keys.transpose(1,2))
    sim=sim-((1.-v[:,:,48]).clamp(0.,1.)[:,None]*.65)
    scores,ix=torch.topk(sim,4,dim=2,sorted=True)
    knn=v[torch.arange(len(q),device=q.device)[:,None,None],ix]
    score=scores.float()
    weights=((score-score[:,:,:1])*68.).softmax(2)
    value=knn[:,:,:,:48].float()
    mean=(weights[...,None]*value).sum(2)
    conf=(score[:,:,:1]-.65)*3.
    amb=(weights[...,None]*(value-mean[:,:,None]).abs()).mean(-1).sum(2,True)
    return torch.cat([mean,value[:,:,0],conf,amb],2)
def unpack(code):
    u=code.transpose(1,2).unflatten(2,(32,32))
    return cat(field(u[:,:48]),field(u[:,48:96]),F.interpolate(u[:,96:],scale_factor=4.,mode='nearest'))
@torch.no_grad()
def guide(x,uv,first,keynet,globalval,store):
    with torch.autocast('cuda',torch.bfloat16):
        q=flatten(keynet.query(x,uv,first))
        direct=keynet.decode(q.transpose(1,2).unflatten(2,(32,32)))[1]
    with torch.autocast('cuda',enabled=False):
        q=q.float()
        local=unpack(select(store[:,:,:64].contiguous(),store[:,:,64:],q))
        batch=globalval[None].expand(len(x),-1,-1)
        common=unpack(select(batch[:,:,:64],batch[:,:,64:],q))
    return local,common,direct
class Restorer(nn.Module):
    def __init__(self,mode):
        super().__init__()
        self.mode=mode
        self.read=nn.Sequential(nn.PixelUnshuffle(2),conv(4*(27+5+6+6),72,1),stage(72,2))
        self.guide=nn.Sequential(nn.PixelUnshuffle(2),conv(4*(8+8+3+3),64,1),stage(64,2))
        self.detail=nn.Sequential(conv(136,96,1),stage(96,2),conv(96,128,3,2),stage(128,2))
        self.mid=nn.Sequential(conv(128,160,3,2),stage(160,2),nn.Conv2d(160,128*4,3,padding=1),nn.PixelShuffle(2))
        self.coat=nn.Sequential(conv(256,144,1),stage(144,1),nn.Conv2d(144,88*4,3,padding=1),nn.PixelShuffle(2))
        self.out=nn.Sequential(conv(224,112,1),stage(112,2),nn.Conv2d(112,4*14,3,padding=1),nn.PixelShuffle(2))
        self.out[-2].weight.data.mul_(.08)
        self.out[-2].bias.data.zero_()
        self.register_buffer('border',((63.5-(torch.arange(128).float()-63.5).abs()).div(8.)).clamp(0.,1.))
    def forward(self,x,uv,first,sources):
        own,other,direct=sources
        if self.mode=='self':other=other*0.
        if self.mode=='prior':own=own*0.
        rgb=x[:,:3]
        donor=gridread(first,uv)
        patch1=self.read(cat(x,donor,high(rgb),high(donor[:,:3])))
        region=cat(own*7.,other*7.,direct*7.,sharp(rgb)*7.)
        patch2=self.guide(region)
        feats=cat(patch1,patch2)
        z=self.detail(feats)
        v=self.coat(cat(z,self.mid(z)))
        y=self.out(cat(feats,v)).float()
        h=sharp(rgb)
        options=torch.stack([own[:,:3],own[:,3:6],other[:,:3],other[:,3:6],direct,h],1)
        sel=y[:,6:12]
        # Individual channels compete with the original detail. The residual branch
        # can also choose to retain the input in unreliable or occluded regions.
        weights=torch.softmax(sel,1)
        expected=(options*weights[:,:,None]).sum(1)
        amount=torch.sigmoid(y[:,12:13]-.6)*x[:,3:4]
        d=.053*y[:,:3]+.63*h*y[:,3:6].tanh()+amount*(expected*(1.+.56*y[:,13:].tanh())-h)
        band=torch.maximum(F.max_pool2d(x[:,4:5],11,1,5),.43*F.max_pool2d(x[:,11:12],5,1,2))
        gate=band*self.border[None,None,:,None]*self.border[None,None,None,:]
        return rgb+gate*d,weights,options,amount

