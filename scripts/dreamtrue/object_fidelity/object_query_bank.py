from common import read_rows,key,S,pred,X,fk,bgr,nframes,np,D
from causal_transport import gap,torch,nn,stage,conv,frame_boxes,ThreadPoolExecutor,F,time,os,Path
from history_trust import HistoryTrust
import causal_transport as ct
import math,sys
from copy import deepcopy
from score_object_region import enc
root=ct.root
class GuidedBank(nn.Module):
    def __init__(self):
        super().__init__()
        self.local=HistoryTrust()
        self.aux=nn.Conv2d(96,1,1)
        self.detail=nn.Conv2d(192,64,1,bias=False)
        nn.init.zeros_(self.detail.weight)
        self.encoder=nn.Sequential(conv(3,32,5,2),conv(32,48,3,2),stage(48,1),conv(48,96,3,2),stage(96,1))
        self.query=nn.Conv2d(96,64,1)
        self.project=nn.Conv2d(96,64,1)
        self.out=nn.Sequential(conv(160,96),stage(96,2),nn.Conv2d(96,16*16,1),nn.PixelShuffle(4))
        self.decode=nn.Sequential(conv(16+4*13,48),stage(48,2),nn.Conv2d(48,16,1),nn.PixelShuffle(2))
        nn.init.zeros_(self.decode[-2].weight);nn.init.zeros_(self.decode[-2].bias)
    def forward(self,cur,first,arm,near,mid,far):
        y,m,off,logit,_=self.local(cur,first,arm,near,mid,far)
        features=self.encoder(torch.cat((cur,first,far),0).contiguous(memory_format=torch.channels_last))
        current,initial,history=features.chunk(3,0)
        # A site at the current time may retrieve texture from any patch in two past views.
        def keys(z):
            return F.normalize(self.query(z).flatten(2).transpose(1,2).float(),dim=-1).to(z.dtype)
        q=keys(current);k=torch.cat((keys(initial),keys(history)),dim=1)
        # Keep the same spatial ordering for K and V.
        v=self.project(torch.cat((initial,history),dim=2)).flatten(2).transpose(1,2)
        # Direct reference texture travels through the same retrieval as learned appearance.
        def detail(image):
            hp=image-F.avg_pool2d(image,5,1,2,count_include_pad=False)
            return F.pixel_unshuffle(hp,8)
        v=v+self.detail(torch.cat((detail(first),detail(far)),dim=2)).flatten(2).transpose(1,2)
        value=F.scaled_dot_product_attention(q[:,None].contiguous(),k[:,None].contiguous(),v[:,None].contiguous(),scale=19.)
        patches=value[:,0].transpose(1,2).reshape(len(q),64,30,40)
        feature=self.out(torch.cat((current,patches),1))
        planes=F.pixel_unshuffle(torch.cat((cur,y,near,first,m.sigmoid()),1),2)
        d=self.decode(torch.cat((planes,feature),1).contiguous(memory_format=torch.channels_last)).float()
        fresh=d[:,3:].sigmoid()
        chosen=y+(cur-y)*(.1+.65*fresh)*(1-logit.sigmoid())
        image=chosen+.044*d[:,:3]
        if self.training:
            return image,m,off,logit,(q,k,self.aux(features).float())
        return image,m,off,logit,fresh

def poolfit(dry,cap):
    source=S.parent/'causal_memory_20261216'/'native_train_C4000'
    pool=[r for r in read_rows('fit')if (source/(key(r)+'.npz')).is_file()]
    assert len(pool)==96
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
        with np.load(source/(key(r)+'.npz'))as a:
            y=a['bgr']
            assert len(y)==nframes(r) and a['episode']==r['source_episode_index']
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


def get_batch(ds,ids):
    b,first,crops,g,valid,n,_=ds
    x,near,arm,gt,mask,far=b[ids].permute(0,3,1,2).float().div_(255).split((3,3,4,3,1,3),1)
    m=(ids-1).clamp_min(0)
    mid=b[torch.where(g[m]==g[ids],m,ids),:,:,:3].permute(0,3,1,2).float()/255
    start=first[g[ids]].permute(0,3,1,2).float()/255
    return (x,start,arm,near,mid,far),gt,mask,crops[ids],valid[ids]

def train(tag,steps,probe,cap):
    torch.manual_seed(533)
    net=GuidedBank()
    state=torch.load(root/'bank_900.pt',map_location='cpu',weights_only=False)
    pending=net.load_state_dict(state['model'],strict=False)
    assert set(pending.missing_keys)=={'aux.weight','aux.bias','detail.weight'} and not pending.unexpected_keys
    net.cuda().to(memory_format=torch.channels_last)
    avg=deepcopy(net).eval().requires_grad_(False)
    opt=torch.optim.AdamW([dict(params=net.local.parameters()),dict(params=[p for k,p in net.named_parameters()if not k.startswith("local.")])],.0003,weight_decay=.001,fused=True)
    teacher=enc.network(os.environ['dino_code'],Path(os.environ['diroot'])/'model.safetensors')
    ds=poolfit(probe,cap)

    buf,_,_,group,flags,count,_=ds
    # Train-only weighting. No training labels enter the forward call.
    anchors=torch.zeros(len(ds[-1]),dtype=torch.long,device='cuda')
    anchors[group[:count].unique_consecutive()]=torch.cat((group.new_zeros(1),torch.where(group[1:count]!=group[:count-1])[0]+1))
    masks=F.avg_pool2d(buf[:count,:,:,13:14].permute(0,3,1,2).float()/255,8,8)
    orig=masks[anchors[group[:count]]]
    area=masks.flatten(1).sum(1).clamp_min(1)
    novel=(masks*(1-orig)).flatten(1).sum(1)/area
    weights=(.28+novel*1.8)*(.2+flags[:count])
    def layers(m):return list(m.parameters())+[v for v in m.buffers()if v.dtype==torch.float]
    a,b=layers(avg),layers(net)
    start=time.monotonic()
    for i in range(1,steps+1):
        rate=min(1.,i/45)*(.14+.86*(math.cos(math.pi*i/steps)+1)/2)
        opt.param_groups[0]['lr']=.00010*rate
        opt.param_groups[1]['lr']=.00032*rate
        opt.zero_grad(set_to_none=True)
        ids=torch.multinomial(weights,14,replacement=True)
        args,gt,mask,box,valid=get_batch(ds,ids)
        early=anchors[group[ids]]
        old=torch.maximum(early,ids-4)
        targets=torch.cat((masks[ids],masks[early],masks[old]),0)
        first=args[1]
        with torch.autocast('cuda',torch.bfloat16):
            y,m,off,logit,near=net(*args)
            target=(1-(gap(gt-first)-.009)/.030).clamp(0,1)
            w=.13+mask
            copy=F.binary_cross_entropy_with_logits(logit,target,weight=w,reduction='sum')/(w.sum()+1)
            loss=ct.objective(y,m,off,gt,mask,box,valid,teacher)+.24*copy
            queries,keys,aux=near
            # Train foreground queries to retrieve the target, even after large translations.
            qm,firstmask,pastmask=targets.chunk(3,0)
            keymask=torch.cat((firstmask,pastmask),dim=2).flatten(1)
            relevant=(keymask>.20).float().unsqueeze(2)
            mass=F.scaled_dot_product_attention(queries[:,None],keys[:,None],relevant.expand(-1,-1,64)[:,None].contiguous(),scale=19.)
            hit=mass[:,0,:,0].float().clamp_min(.001)
            match=-(hit.log()*qm.flatten(1)).sum()/qm.sum().clamp_min(1)
            identify=F.binary_cross_entropy_with_logits(aux,targets,pos_weight=aux.new_tensor([14.]))
            loss=loss+.048*match+.14*identify
            # Discourage overwriting a newly revealed surface with old texture.
            diff=(y-gt).square().mean(1,keepdim=True)
            loss=loss+.09*(torch.log1p(diff/.00028)*w).sum()/w.sum()
        loss.backward()
        nn.utils.clip_grad_norm_(net.parameters(),2,error_if_nonfinite=True)
        opt.step()
        with torch.no_grad():torch._foreach_lerp_(a,b,max(.018,2/(i+2)))
        if i==1 or i%100==0 or i==steps:
            print('step',i,'loss',round(float(loss.detach()),5),'s/it',round((time.monotonic()-start)/i,4),'MiB',torch.cuda.max_memory_reserved()//1048576,flush=True)
    with (root/(tag+'_'+str(steps)+'.pt')).open('xb')as f:torch.save(dict(model=avg.state_dict(),step=steps,keys=ds[-1]),f)
if __name__=='__main__':train(sys.argv[1],int(sys.argv[2]),'--probe'in sys.argv,int(sys.argv[3]))
