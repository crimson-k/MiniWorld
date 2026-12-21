"""Compress short, anonymous image details into a training-only patch vocabulary.
The saved vocabulary has no video labels, camera locations, task information or raw frames.
"""
from texture_retrieval import *
from fit_texel_canonical import root,loadset
from rgb_io import rows,key as known
import sys,time,math
def load_encoder():
    o=torch.load(root/'surfaceKey7200.pt',map_location='cpu',weights_only=False)
    assert set(o['keys'])==set(map(known,rows('fit')))
    model=TextureKey().cuda().to(memory_format=torch.channels_last).eval()
    model.load_state_dict(o['model'])
    return model.requires_grad_(False)
def pool(x,net,batch,amount=96):
    gt=x[:,:3]
    k=flatten(net.memory(gt))
    visible=F.avg_pool2d(x[:,3:4],4).flatten(1)
    high=flatten(patch(sharp(gt)))
    active=high.abs().mean(-1)
    odds=(visible*.99+.01).square()*(active+.008).sqrt()
    indices=torch.multinomial(odds,amount,replacement=False)
    a,b=torch.where(visible.gather(1,indices)>.84)
    c=indices[a,b]
    return torch.cat([k[a,c],high[a,c]],-1).half()
@torch.no_grad()
def learn(tag,size,steps,batch,probe):
    torch.set_num_threads(1);torch.manual_seed(6160)
    net=load_encoder()
    ds=loadset(probe)
    parts=[]
    start=time.monotonic()
    for i in torch.arange(ds[-2],device='cuda').split(batch):
        x=ds[2][i].permute(0,3,1,2).float()/255.
        with torch.autocast('cuda',torch.bfloat16):
            parts.append(pool(x,net,batch))
    bank=torch.cat(parts)
    print('samples',len(bank),round(time.monotonic()-start,2))
    keys=bank[:,:64].contiguous()
    centers=keys[torch.randint(len(keys),(size,),device='cuda')].clone()
    visits=torch.zeros(size,device='cuda')
    for j in range(steps):
        data=keys[torch.randint(len(keys),(98304,),device='cuda')]
        totals=torch.zeros(size,64,device='cuda');cnt=torch.zeros(size,device='cuda')
        for x in data.split(4096):
            c=(x@centers.T).argmax(1)
            totals.index_add_(0,c,x.float())
            cnt.index_add_(0,c,torch.ones_like(c,dtype=torch.float))
        prior=centers.float()*visits[:,None].clamp_max(39.)
        denom=(cnt+visits).clamp_min(1.)
        alive=(cnt+visits)>0.
        update=F.normalize(totals+prior,dim=1)
        centers=torch.where(alive[:,None],update,keys[torch.randint(len(keys),(size,),device='cuda')]).half()
        visits+=cnt
        if j%6==0: print('kmeans',j,round(float(alive.float().mean()),4),round(time.monotonic()-start,3),torch.cuda.max_memory_reserved()//1048576)
    sums=torch.zeros(size,48,device='cuda')
    count=torch.zeros(size,device='cuda')
    variance=sums.clone()
    agreement=[]
    for x in bank.split(4096):
        score,idx=(x[:,:64]@centers.T).max(1)
        values=x[:,64:].float()
        sums.index_add_(0,idx,values)
        count.index_add_(0,idx,torch.ones_like(idx,dtype=torch.float))
        variance.index_add_(0,idx,values.square())
        agreement.append(score)
    average=sums/count.clamp_min(1.)[:,None]
    rms=(variance/count.clamp_min(1.)[:,None]).mean(1).sqrt()
    std=average.square().mean(1).sqrt()
    gain=(rms/std.clamp_min(.004)).clamp(1.,1.32)
    ok=count>=3
    print('valid codes',int(ok.sum()),'confidence',float(torch.cat(agreement).float().mean()),round(time.monotonic()-start,3))
    with (root/(tag+'.pt')).open('xb')as f:
        torch.save(dict(keys=ds[-1],embedding=centers[ok].cpu(),detail=average[ok].cpu(),strength=gain[ok].cpu(),support=count[ok].cpu()),f)
if __name__=='__main__':learn(sys.argv[1],int(sys.argv[2]),int(sys.argv[3]),int(sys.argv[4]),'--probe'in sys.argv)

