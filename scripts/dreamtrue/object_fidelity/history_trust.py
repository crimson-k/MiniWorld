"""Use patchwise agreement with the observed first image as supervision for causal memory.
No scoring boxes or ground-truth images reach the model at test time."""
import causal_transport as ct
from causal_transport import Transport,gap,edge,smooth,torch,nn,F,sys,root,math,deepcopy,time,enc,os,Path

class HistoryTrust(nn.Module):
    def __init__(self):
        super().__init__()
        self.main=Transport()
        self.gate=nn.Sequential(ct.conv(21,32,5,2),ct.stage(32,2),ct.conv(32,32),nn.Conv2d(32,8,1))
        nn.init.zeros_(self.gate[-1].weight)
        nn.init.zeros_(self.gate[-1].bias)
    def forward(self,cur,first,arm,near,mid,far):
        base,m,ofs=self.main(cur,first,arm,near,mid,far)
        # A seam can include a moving gripper in front of a stationary object.
        # Keep the gate local; compare appearance changes at three ages, including occlusion.
        seen=(arm[:,3:]>0).float()
        diff=first-cur
        x=torch.cat([cur,first,diff,base,base-cur,seen,m.sigmoid(),gap(diff),gap(first-near),gap(first-mid),gap(first-far)],1)
        raw=F.pixel_shuffle(self.gate(x.contiguous(memory_format=torch.channels_last)).float(),2)
        logit=raw[:,:1]+2.0-35*gap(diff)-2.0*seen
        near_w=(raw[:,1:]-1.-22*gap(near-cur)).sigmoid()
        live=base+near_w*(near-base)
        return live+(first-live)*logit.sigmoid(),m,ofs,logit,near_w

def train(tag,steps,probe,cap):
    torch.manual_seed(533)
    net=HistoryTrust()
    state=torch.load(root/'transport_1100.pt',map_location='cpu',weights_only=False)
    net.main.load_state_dict(state['model'])
    net.cuda().to(memory_format=torch.channels_last)
    avg=deepcopy(net).eval().requires_grad_(False)
    opt=torch.optim.AdamW([dict(params=net.main.parameters()),dict(params=net.gate.parameters())],.0003,weight_decay=.001,fused=True)
    teacher=enc.network(os.environ['dino_code'],Path(os.environ['diroot'])/'model.safetensors')
    ds=ct.poolfit(probe,cap)
    assert set(state['keys'])==set(ds[-1])
    def layers(m):return list(m.parameters())+[v for v in m.buffers()if v.dtype==torch.float]
    a,b=layers(avg),layers(net)
    start=time.monotonic()
    for i in range(1,steps+1):
        rate=min(1.,i/45)*(.14+.86*(math.cos(math.pi*i/steps)+1)/2)
        opt.param_groups[0]['lr']=.00014*rate
        opt.param_groups[1]['lr']=.0009*rate
        opt.zero_grad(set_to_none=True)
        args,gt,mask,box,valid=ct.batch(ds,14)
        first=args[1]
        with torch.autocast('cuda',torch.bfloat16):
            y,m,off,logit,near=net(*args)
            target=(1-(gap(gt-first)-.009)/.030).clamp(0,1)
            w=.13+mask
            copy=F.binary_cross_entropy_with_logits(logit,target,weight=w,reduction='sum')/(w.sum()+1)
            loss=ct.objective(y,m,off,gt,mask,box,valid,teacher)+.24*copy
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
