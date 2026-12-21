"""Causal image-memory transport for the MiniWorld C output. No GT crop or pose at inference."""
import os,sys,time,math,json
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
from copy import deepcopy
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from net import conv,stage
from common import D,S,X,read_rows,key,pred,nframes,fk,bgr,video_write
from offline_subject_boxes import frame_boxes
import score_memento as enc
root=Path(os.environ['runroot'])
torch.set_num_threads(1)

def smooth(x,k=5):
    return F.avg_pool2d(x,k,1,k//2,count_include_pad=False)
def gap(x):
    return smooth(x.abs().mean(1,keepdim=True))
def edge(x):
    return x-smooth(x,3)

class Transport(nn.Module):
    def __init__(self):
        super().__init__()
        self.reduce=nn.Sequential(conv(31,40,5,2),stage(40,1))
        self.mid=nn.Sequential(conv(40,80,3,2),stage(80,2))
        self.deep=nn.Sequential(conv(80,144,3,2),stage(144,2))
        self.low=nn.Sequential(conv(144,192,3,2),stage(192,3))
        self.up3=nn.Sequential(conv(336,144,1),stage(144,1))
        self.up2=nn.Sequential(conv(224,80,1),stage(80,1))
        self.up1=nn.Sequential(conv(120,48,1),stage(48,2))
        self.align=nn.Conv2d(80,6,3,padding=1)
        self.mix=nn.Conv2d(48,36,1)
        self.sharpen=nn.Sequential(conv(48,40),stage(40,1),nn.Conv2d(40,12,1))
        for head in (self.align,self.mix,self.sharpen[-1]):
            nn.init.zeros_(head.weight)
            nn.init.zeros_(head.bias)
        y,x=torch.meshgrid(torch.arange(240),torch.arange(320),indexing='ij')
        self.register_buffer('grid',torch.stack(((x+.5)/160-1,(y+.5)/120-1),0)[None],persistent=False)

    def forward(self,cur,first,arm,near,mid,far):
        # 31 channels, no future image. The three ages are 1, 4 and 16 frames.
        refs=(first,near,mid,far)
        d=[u-cur for u in refs]
        cost=[gap(z)for z in d]
        p=(arm[:,3:]>0).float()
        x=torch.cat([cur,first,arm[:,:3]*p,arm[:,3:],p,*d,*cost,self.grid.expand(len(cur),-1,-1,-1),edge(cur).mean(1,keepdim=True),edge(first).mean(1,keepdim=True)],1)
        a=self.reduce(x.contiguous(memory_format=torch.channels_last))
        b=self.mid(a);c=self.deep(b)
        def join(m,n):return torch.cat((F.interpolate(m,scale_factor=2,mode='nearest'),n),1)
        u=self.up2(join(self.up3(join(self.low(c),c)),b))
        # Three backward displacement fields register the first and two older images.
        off=F.interpolate(self.align(u).float(),scale_factor=4,mode='bilinear',align_corners=False)
        def warp(v,f,radius):
            xy=(self.grid+f.tanh()*radius).permute(0,2,3,1)
            return F.grid_sample(v,xy,padding_mode='border',align_corners=False)
        anchor,history,older=[warp(ref,f,r)for ref,f,r in zip((first,mid,far),off.chunk(3,1),(.11,.06,.11))]
        head=F.pixel_shuffle(self.mix(self.up1(join(u,a))).float(),2)
        cand=[first,anchor,near,history,older]
        energy=[gap(v-cur)for v in cand]
        logits=head[:,:5]-torch.cat(energy,1)*14.-1.1
        weights=F.softmax(torch.cat((torch.zeros_like(p),logits),1),1)
        mem=sum(w*(v-cur)for w,v in zip(weights[:,1:].split(1,1),cand))
        rec=cur+mem+.08*head[:,5:8]
        feat=torch.cat((cur,mem,rec-cur,edge(first)*weights[:,1:2]),1)
        fine=self.sharpen(F.pixel_unshuffle(feat,2).contiguous(memory_format=torch.channels_last)).float()
        return rec+.055*F.pixel_shuffle(fine,2),head[:,8:],off

def poolfit(dry,cap):
    pool=[r for r in read_rows('fit')if pred(X/'train_C4000',r).is_file()]
    disjoint={(r['task'],r['pair'])for r in read_rows('dev')+read_rows('test')}
    assert not disjoint.intersection({(r['task'],r['pair'])for r in pool})
    pool=[pool[i]for i in np.random.default_rng(417).permutation(len(pool))[:cap]]
    lens=np.array([(nframes(r)+3)//4 for r in pool])
    take=sorted(np.arange(len(pool)),key=lambda i:-lens[i])
    n=lens.sum()
    # Allocate full-size cache in both the probe and the long run.
    buf=torch.zeros((n,240,320,17),device='cuda',dtype=torch.uint8)
    initial=torch.empty((len(pool),240,320,3),device='cuda',dtype=torch.uint8)
    group=torch.empty(n,dtype=torch.long,device='cuda')
    crops=torch.empty(n,4,device='cuda')
    flag=torch.empty(n,device='cuda')
    def get(i):
        r=pool[i];ids=np.arange(0,nframes(r),4)
        y=bgr(pred(X/'train_C4000',r),np.arange(nframes(r)))
        gt=bgr(D/r['video'],ids)
        with np.load(S/'gt'/(key(r)+'.npz'))as npz:mask=npz['x'][...,7:8].copy()
        box,valid=frame_boxes(r)
        history=y[(ids-1).clip(0)]
        block=np.concatenate((y[ids],history,fk(r)[ids],gt,mask,y[(ids-16).clip(0)]),3)
        return block,gt[0],box[ids],valid[ids]
    if dry:take=take[:2]
    start=time.monotonic()
    count=0
    with ThreadPoolExecutor(3) as tp:
        active=[tp.submit(get,i)for i in take[:4]]
        for k,i in enumerate(take):
            block,first,box,ok=active.pop(0).result()
            if k+4<len(take):active.append(tp.submit(get,take[k+4]))
            sl=slice(count,count+lens[i])
            buf[sl].copy_(torch.from_numpy(block))
            initial[i].copy_(torch.from_numpy(first))
            crops[sl].copy_(torch.from_numpy(box))
            flag[sl].copy_(torch.from_numpy(ok))
            group[sl]=int(i)
            count+=int(lens[i])
    print('fit',len(take),count,n,round(time.monotonic()-start,2),flush=True)
    assert dry or count==n
    return buf,initial,crops,group,flag,count,[key(r)for r in pool]

def batch(ds,k):
    b,first,crops,g,valid,n,_=ds
    ids=torch.randint(n,(k,),device='cuda')
    x,near,arm,gt,mask,far=b[ids].permute(0,3,1,2).float().div_(255).split((3,3,4,3,1,3),1)
    m=(ids-1).clamp_min(0)
    mid=b[torch.where(g[m]==g[ids],m,ids),:,:,:3].permute(0,3,1,2).float()/255
    start=first[g[ids]].permute(0,3,1,2).float()/255
    return (x,start,arm,near,mid,far),gt,mask,crops[ids],valid[ids]

def objective(rec,masklog,off,gt,mask,box,valid,teacher):
    # Supervise RGB, texture and foreground. A frozen feature teacher only sees training crops.
    gray=rec[:,0:1]*.114+rec[:,1:2]*.587+rec[:,2:3]*.299
    rec=gray+F.interpolate(F.avg_pool2d(rec-gray,2),scale_factor=2,mode='nearest')
    v=F.max_pool2d(mask,9,1,4)
    wt=.11+v
    image=.3*torch.log1p((rec-gt).square().mean((1,2,3))/.00008).mean()
    def mae(z):return (z.abs()*wt).sum()/(3*wt.sum()+1)
    color=mae(rec-gt)
    texture=mae(edge(rec)-edge(gt))+mae((rec-smooth(rec,7))-(gt-smooth(gt,7)))
    seg=F.binary_cross_entropy_with_logits(masklog,mask,pos_weight=masklog.new_tensor([8.]))
    loss=image+5*color+2.3*texture+.08*seg+.001*off.abs().mean()
    if teacher is None:return loss
    n=6
    # Jitter scale, translation and resolution so the network cannot memorize score windows.
    r=torch.rand((n,3,1,1),device=rec.device)-.5
    a,b,c,d=box[:n,:,None,None].split(1,1)
    xx=torch.linspace(-.5,.5,154,device=rec.device)[None,None,None,:]
    yy=torch.linspace(-.5,.5,112,device=rec.device)[None,None,:,None]
    sx=((xx*(1+r[:,0:1]*.36)+.5+r[:,1:2]*.12)*c+a)/160.-1
    sy=((yy*(1+r[:,0:1]*.36)+.5+r[:,2:3]*.12)*d+b)/120.-1
    grid=torch.cat(torch.broadcast_tensors(sx,sy),1).permute(0,2,3,1)
    def extract(y):
        z=F.grid_sample(y[:n],grid,padding_mode='border',align_corners=False)
        z=(z[:,[2,1,0]]-.45)/.225
        out=teacher.get_intermediate_layers(z,n=[5,10],return_class_token=True)
        return [(F.normalize(a.float(),dim=-1),F.normalize(b.float(),dim=-1))for a,b in out]
    with torch.no_grad():target=extract(gt)
    pred=extract(rec.clamp(0,1))
    feat=sum(.45*(1-(u*w).sum(-1)).mean(1)+.55*(1-(a*b).sum(-1))for (u,a),(w,b)in zip(pred,target))
    return loss+1.20*(feat*valid[:n]).mean()

def train(name,steps,dry,cap):
    torch.manual_seed(174)
    net=Transport().cuda().to(memory_format=torch.channels_last)
    ema=deepcopy(net).eval().requires_grad_(False)
    opt=torch.optim.AdamW(net.parameters(),.00028,weight_decay=.001,fused=True)
    teacher=enc.network(os.environ['dino_code'],Path(os.environ['diroot'])/'model.safetensors')
    ds=poolfit(dry,cap)
    def layers(m):return list(m.parameters())+[x for x in m.buffers()if x.dtype==torch.float]
    left,right=layers(ema),layers(net)
    start=time.monotonic()
    for i in range(1,steps+1):
        opt.param_groups[0]['lr']=.0003*min(i/70,1.)*(.12+.88*(math.cos(math.pi*i/steps)+1)/2)
        opt.zero_grad(set_to_none=True)
        args,gt,m,box,valid=batch(ds,14)
        with torch.autocast('cuda',torch.bfloat16):
            val=objective(*net(*args),gt,m,box,valid,teacher)
        val.backward()
        norm=nn.utils.clip_grad_norm_(net.parameters(),2,error_if_nonfinite=True)
        opt.step()
        with torch.no_grad():torch._foreach_lerp_(left,right,max(.022,2/(2+i)))
        if i==1 or i%100==0 or i==steps:
            print('step',i,round(float(val.detach()),5),'grad',round(float(norm),4),'s/it',round((time.monotonic()-start)/i,4),'MiB',torch.cuda.max_memory_reserved()//1048576,flush=True)
        if i==steps or i==400:
            file=root/(name+'_'+str(i)+'.pt')
            with file.open('xb')as f:torch.save(dict(model=ema.state_dict(),keys=ds[-1],step=i),f)
    print('done',flush=True)
if __name__=='__main__':
    train(sys.argv[1],int(sys.argv[2]),'--probe'in sys.argv,int(sys.argv[3]))

