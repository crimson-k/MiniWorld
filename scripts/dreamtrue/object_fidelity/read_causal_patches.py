"""Train a new patch reader alongside the causal base's frozen short memory.
No rendering of target objects, no access to other videos or future frames.
"""
from history_patch_bank import PatchBank,poolfit as native_pool
from motion_memory import ShortMemory
from causal_transport import *
from copy import deepcopy
class PatchReader(nn.Module):
    def __init__(self):
        super().__init__()
        self.stem=ShortMemory('short')
        w=Path(os.environ['mem'])/'motion_short_s4.pt'
        spec=json.loads((w.parent/'appearance_locked.json').read_text())
        assert spec['models'][w.name]==enc.sha(w)
        self.stem.load_state_dict(torch.load(w,map_location='cpu',weights_only=True)['net'])
        self.stem.eval().requires_grad_(False)
        self.bank=PatchBank()
        self.bank.load_state_dict(torch.load(root/'bank_900.pt',map_location='cpu',weights_only=False)['model'])
        # Reuse learned patch keys but replace the local branch with the frozen short memory.
        del self.bank.local
        nn.init.zeros_(self.bank.decode[-2].weight)
        nn.init.zeros_(self.bank.decode[-2].bias)
        self.register_buffer('zero',torch.zeros(1),persistent=False)
    def forward(self,x,first,cmd,near,mid,far):
        self.stem.eval()
        with torch.no_grad():base,mask,_=self.stem(x,first,cmd,torch.stack([near,mid,far],1))
        z=self.bank
        current,initial,previous=z.encoder(torch.cat((x,first,far),0).contiguous(memory_format=torch.channels_last)).chunk(3,0)
        def query(src):return F.normalize(z.query(src).flatten(2).transpose(1,2).float(),dim=-1).to(src.dtype)
        q=query(current)
        refs=torch.cat((initial,previous),2)
        keys=query(refs); values=z.project(refs).flatten(2).transpose(1,2)
        response=F.scaled_dot_product_attention(q[:,None].contiguous(),keys[:,None].contiguous(),values[:,None].contiguous(),scale=19.)
        match=response[:,0].transpose(1,2).reshape(len(x),64,30,40)
        patch=z.out(torch.cat((current,match),1))
        local=F.pixel_unshuffle(torch.cat((x,base,near,first,mask.sigmoid()),1),2)
        step=z.decode(torch.cat((local,patch),1).contiguous(memory_format=torch.channels_last)).float()
        error=.038*step[:,:3].tanh()
        return base+error,mask,self.zero,base,step[:,3:]
def train_new(name,steps,dry):
    torch.manual_seed(1336)
    model=PatchReader().cuda().to(memory_format=torch.channels_last)
    avg=deepcopy(model).eval().requires_grad_(False)
    opt=torch.optim.AdamW(model.bank.parameters(),.0003,fused=True)
    teacher=enc.network(os.environ['dino_code'],Path(os.environ['diroot'])/'model.safetensors')
    ds=native_pool(dry,96)
    def layers(z):return list(z.bank.parameters())+[v for v in z.bank.buffers()if v.dtype==torch.float]
    a,b=layers(avg),layers(model)
    start=time.monotonic()
    for i in range(1,steps+1):
        opt.param_groups[0]['lr']=.00031*min(1,i/55)*(.11+.89*(math.cos(i*math.pi/steps)+1)*.5)
        opt.zero_grad(set_to_none=True)
        args,gt,m,box,v=batch(ds,14)
        with torch.autocast('cuda',torch.bfloat16):
            y,p,off,base,_=model(*args)
            data=objective(y,p,off,gt,m,box,v,teacher)
            # Penalize a rise in per-image MSE relative to the frozen causal branch.
            a0=(base-gt).square().mean((1,2,3))
            b0=(y-gt).square().mean((1,2,3))
            keep=F.relu((b0-a0)/(a0+.00005)).mean()
            loss=data+keep*.80
        loss.backward()
        nn.utils.clip_grad_norm_(model.bank.parameters(),2,error_if_nonfinite=True)
        opt.step()
        with torch.no_grad():torch._foreach_lerp_(a,b,max(.022,2/(i+2)))
        if i%100==0 or i in (1,steps):
            print(i,round(float(loss.detach()),4),round(float(keep.detach()),5),round((time.monotonic()-start)/i,4),torch.cuda.max_memory_reserved()//1048576,flush=True)
    with (root/(name+'_'+str(steps)+'.pt')).open('xb')as f:
        torch.save(dict(model=avg.state_dict(),step=steps,keys=ds[-1]),f)
if __name__=='__main__':train_new(sys.argv[1],int(sys.argv[2]),'--probe'in sys.argv)

