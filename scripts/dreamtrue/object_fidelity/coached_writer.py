"""One-sided adaptive writer for MiniWorld's existing 16 dynamic slots.
The dynamic writer consumes its own generated latents and predicted admission/angle only.
Fitting is separate. No camera extrinsics, frame identifiers, future poses or GT are read here.
"""
import os,json
import torch
from torch import nn
import torch.nn.functional as F
from pathlib import Path
from emitted_guard import heatmaps,load_steward,localize,utility

def aggregate(old,new,chunk,score,last):
    """old/new = [1,32,128], chunk = [k,48,15,20], score = [k,16]."""
    mean=new[:,16:].mean(1)
    prev=old[:,16:].mean(1)
    anchor=old[:,:16].mean(1)
    # Pool over current generated views and keep one reliable older descriptor.
    fresh=(score[:,4]>.37)&(score[:,6]>.6)&(score[:,12]>.64)
    good=(score[:,0]>.89)|fresh
    idx=int(torch.argmax(good.float()+score[:,0]))
    now=chunk.float()
    ph=now[idx].mean((1,2))
    ps=now[idx].std((1,2))
    selected=torch.cat([score[idx],ph,ps])
    keep=last if last is not None else selected
    feature=torch.cat([anchor[0],mean[0]-anchor[0],mean[0]-prev[0],
        selected,selected-keep,score.mean(0),good.float().mean().reshape(1)])
    return feature,(selected if bool(good[idx])else keep),good

class Writer(nn.Module):
    def __init__(self,dim):
        super().__init__()
        self.register_buffer('mu',torch.zeros(dim))
        self.register_buffer('sigma',torch.ones(dim))
        self.register_buffer('base',torch.zeros(16,128))
        self.net=nn.Sequential(nn.Linear(dim,96),nn.LayerNorm(96),nn.SiLU(),nn.Dropout(.13),
                               nn.Linear(96,128),nn.SiLU(),nn.Linear(128,128))
        self.slot=nn.Parameter(torch.zeros(16,128))
    def forward(self,x):
        z=((x-self.mu)/self.sigma).clamp(-3.2,3.2)
        rise=self.net(z)[:,None,:]
        # The slots keep their individual deviations. Only shared appearance errors
        # have enough repeated evidence in the 96 training rollouts to correct reliably.
        delta=self.base+.032*rise*(1+.15*self.slot.tanh())
        return delta
def install(mode,record_root):
    from miniworld.object_memory import ObjectMemory
    assert mode in ('coached',)
    with torch.random.fork_rng(devices=[]):
        reader=heatmaps()
        steward,_=load_steward()
        path=Path(os.environ['mem'])/'coached_writer.pt'
        item=torch.load(path,map_location='cpu',weights_only=True)
        coach=Writer(item['dim'])
        coach.load_state_dict(item['writer'])
        coach=coach.eval().requires_grad_(False).to('cuda')
    seed=ObjectMemory.begin_stream
    transition=ObjectMemory._advance
    def begin(self,first):
        seed(self,first)
        self.first_observation=self.last_observation=first[:,:,0].float().clone()
        self.raw_bank=self.snapshots[0]
        self.prior=None
    def advance(self,bank,chunk):
        b,c,t,h,w=chunk.shape
        assert (b,c,h,w)==(1,48,15,20)and t in (1,2)
        raw=self.raw_bank
        proposal=transition(self,raw,chunk)
        now=chunk[0].transpose(0,1).float()
        prev=torch.cat([self.last_observation,now[:-1]],0)
        self.last_observation=now[-1:].clone()
        first=self.first_observation.expand_as(now)
        with torch.autocast('cuda',torch.bfloat16):
            masks=localize(reader,now,prev,first)
            scores,angle,heads=steward(now,prev,first,masks)
        with torch.autocast('cuda',enabled=False):
            confidence=torch.cat([utility(scores)[:,None],angle,heads.sigmoid(),scores.sigmoid()],dim=1)
            feature,self.prior,ok=aggregate(raw.float(),proposal.float(),now,confidence,self.prior)
            delta=coach(feature[None])
            # Prevent feedback explosion. Raw write state is isolated from read compensation.
            rms=delta.square().mean().sqrt()
            delta=delta*torch.minimum(torch.ones_like(rms),.065/rms.clamp_min(1e-6))
        self.raw_bank=proposal
        output=proposal.clone()
        output[:,16:]=(proposal[:,16:].float()+delta).to(proposal.dtype)
        assert torch.equal(output[:,:16],bank[:,:16])
        with (record_root/'admission.jsonl').open('a')as f:
            f.write(json.dumps(dict(chunk=self.completed,mode=mode,accepted=ok.tolist(),deviation=float(rms),
                                    history=float(confidence[:,0].mean())))+'\n')
        return output
    ObjectMemory.begin_stream=begin
    ObjectMemory._advance=advance
