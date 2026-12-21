"""Inference-only adapters to protect the dynamic bank of an existing MiniWorld C."""
from pathlib import Path as P
import os,json,time,sys,torch
import torch.nn.functional as F
from latent_reader import LatentReader,analyze
from rgb_io import O,X,rows,sha
root=P(os.environ['mem'])

def install(power,cut,mode):
    from miniworld.object_memory import ObjectMemory
    # Install on this isolated sampler only. Do not alter the generator state dict, the seed or CUDA noise.
    with torch.random.fork_rng(devices=[]):
        rec=torch.load(root/'reader.pt',map_location='cpu',weights_only=True)
        head=LatentReader().eval().requires_grad_(False)
        head.load_state_dict(rec['net'])
        head=head.cuda().to(memory_format=torch.channels_last)
    original=ObjectMemory.begin_stream
    def begin(self,first):
        original(self,first)
        self.gate_first=self.gate_last=first[:,:,0]
    def update(self,bank,chunk):
        b,c,t,h,w=chunk.shape
        now=chunk.transpose(1,2)
        prev=torch.cat([self.gate_last[:,None],now[:,:-1]],1)
        first=self.gate_first[:,None].expand_as(now)
        self.gate_last=now[:,-1]
        with torch.autocast('cuda',torch.bfloat16):
            logits=head(*(v.flatten(0,1).float() for v in [now,prev,first]))
            prob,conf,ok=analyze(logits,cut)
        anchor,old=bank.chunk(2,dim=1)
        keys=self.input(chunk.movedim(1,-1).flatten(2,3))+self.spatial
        keys=keys.flatten(1,2)
        # Avoid re-writing a hidden object. Penalize background tokens and reject unreliable intervals.
        mask=prob.view(b,t,300)*ok.view(b,t,1)
        peak=mask.max(dim=-1,keepdim=True).values.clamp_min(.12)
        relevance=(mask/peak).clamp(0,1)
        weights=(.002+relevance).log()*power
        if mode=='pause':weights=weights*0
        attn_mask=weights.reshape(b,1,1,t*300).expand(-1,self.refresh.num_heads,16,-1)
        attn_mask=attn_mask.reshape(-1,16,t*300).to(keys.dtype)
        evidence=self.refresh(anchor+old,keys,keys,need_weights=False,attn_mask=attn_mask)[0]
        proposal=self.dynamic_norm(anchor+evidence)
        amount=self.mix(torch.cat((old,proposal),dim=-1)).sigmoid()
        trust=ok.view(b,t).any(1)[:,None,None]
        dynamic=torch.where(trust, old+amount*(proposal-old),old)
        return torch.cat((anchor,dynamic),1)
    ObjectMemory.begin_stream=begin
    ObjectMemory._advance=update

def main():
    step,kind,rank,mode,tag,power,cut=sys.argv[1:8]
    assert kind in ['B','C','pause','focus'] and mode in ('probe','dev','testprobe','test')
    family='B' if kind=='B' else 'C'
    a=json.loads((O/(step+'step')/family/'launch.json').read_text())['args']
    assert a[:3]==[sys.executable,'-m','miniworld.sample']
    assert not any(k in a for k in ('--asset_contours','--appearance_reference','--joint_target_root','--joint_guidance_strength'))
    def setarg(name,v):a[a.index('--'+name)+1]=str(v)
    assert a[a.index('--history_len')+1]=='1' and a[a.index('--seed')+1]=='42'
    a+=['--robotwin_work_queue']
    if mode in ('dev','probe'):
        source=X/('train_C'+step)/(('h0' if step=='3000' else ('r0' if rank=='0' else 's0'))+'__'+rank+'_roll.jsonl')
        group=list(map(json.loads,source.read_text().splitlines()))
        assert all(r['split']=='train' for r in group)
        f=lambda r:r['task']+'/'+str(r['source_episode_index'])
        dev=set(map(f,rows('dev')))
        keep=[r for r in group if f(r) in dev]
        if mode=='probe':keep=sorted(keep,key=lambda r:r['raw_length'],reverse=True)[:1]
        assert keep
        setarg('dataset_metadata_path',source)
        setarg('sample_num_videos',len(group))
        dst=root/('train_'+tag+step)
        a+=['--appearance_train_pairs','--appearance_keys',*map(f,keep)]
    else:
        dst=root/('test_'+tag+step)
        if mode=='testprobe':
            selected=max((r for r in rows('test') if r['source_episode_index']>=900000),key=lambda r:r['raw_length'])
            a+=['--episode_subset',str(selected['source_episode_index'])]
    setarg('sample_dir',dst)
    dst.mkdir(exist_ok=True)
    config=dict(args=a,mode=mode,kind=kind,reader=sha(root/'reader.pt'),power=power,threshold=cut)
    (dst/(mode+'_worker'+rank+'.json')).write_text(json.dumps(config,indent=2))
    if kind in ('pause','focus'):install(float(power),float(cut),kind)
    from miniworld import sample
    sys.argv=['miniworld.sample',*a[3:]]
    sample.main()
if __name__=='__main__':main()
