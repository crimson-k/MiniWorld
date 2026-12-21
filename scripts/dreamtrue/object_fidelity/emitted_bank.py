"""Trainable read/write protection for previously emitted, possibly malformed history.
Process-local MiniWorld adapter. No RGB reference after the observed still; no task ID, physical
state, annotation, future latent, or simulator object lookup enters a token update.
"""
import torch
import torch.nn.functional as F
from emitted_guard import heatmaps,load_steward,localize,utility
import json

def install(mode,record_root):
    from miniworld.object_memory import ObjectMemory
    assert mode in ('keep','recall','trusted','trustsoft','refresh','lock','topview','pause')
    with torch.random.fork_rng(devices=[]):
        reader=heatmaps()
        steward,limits=load_steward()
    seed=ObjectMemory.begin_stream
    transition=ObjectMemory._advance
    def begin(self,first):
        seed(self,first)
        self.anchor_photo=self.last_photo=first[:,:,0].float().clone()
        self.history_views=[]
        self.seen_tags=[]
    def advance(self,bank,chunk):
        n,c,t,h,w=chunk.shape
        assert n==1 and (c,h,w)==(48,15,20)and t in (1,2)
        proposal=transition(self,bank,chunk)
        # The bank above is the untouched default update, so an accepted chunk need
        # not change any predicted pixel unless a past update was already filtered.
        now=chunk[0].transpose(0,1).float()
        previous=torch.cat((self.last_photo,now[:-1]),0)
        self.last_photo=now[-1:].clone()
        anchor=self.anchor_photo.expand_as(now)
        with torch.autocast('cuda',torch.bfloat16):
            masks=localize(reader,now,previous,anchor)
            scores,angle,heads=steward(now,previous,anchor,masks)
        trust=utility(scores)
        data=scores.sigmoid()
        fresh=heads.sigmoid()[:,0]
        clean=trust>.89
        safe_new=(fresh>.37)&(data[:,0]>.60)&(data[:,6]>.64)
        ok=clean|safe_new
        if mode=='lock':ok=trust>limits['quality']
        if mode=='pause':ok=data[:,6]>limits['visible']
        if not self.seen_tags:ok[0]=True
        use=bool(ok.any().item())
        score=float(trust.max().item())
        anchor_token,updated=proposal.chunk(2,dim=1)
        prev=bank[:,16:]
        # Keys are appearance summaries of this episode's generated, already completed latent.
        vis=masks[:,0:1].float()
        color=F.normalize((now*vis).sum((2,3))/vis.sum((2,3)).clamp_min(.01),dim=1)
        desc=F.normalize(torch.cat((color,angle*.65),1),dim=1)
        hit=-1
        if use:
            ix=int((trust+ok.float()).argmax())
            self.history_views.append((desc[ix].detach().clone(),score,updated.detach().clone(),self.completed))
            choice=updated
            if mode=='refresh' and t>1 and not bool(ok.all()):
                # Narrow attention to the trusted view for a mixed-quality chunk.
                ix=int(ok.float().argmax())
                choice=transition(self,bank,chunk[:,:,ix:ix+1])[:,16:]
        else:
            choice=prev
            if mode in ('recall','trusted','trustsoft') and self.history_views:
                patterns=torch.stack([v[0]for v in self.history_views]).float()
                quality=patterns.new_tensor([v[1]for v in self.history_views])
                target=desc[trust.argmax()].float()
                match=(patterns*target).sum(1)
                i=int((match+.12*quality).argmax().item())
                if match[i]>.64:
                    hit=self.history_views[i][3]
                    found=self.history_views[i][2]
                    conf=((match[i]-.64)/.28).clamp(0.,1.)
                    choice=prev+(found-prev)*conf.to(prev.dtype)*.72
            if mode in ('trustsoft','trusted'):
                # Retain the scene context, attenuate updates to the object-only bank.
                alpha=.35 if mode=='trusted'else .17
                choice=updated+alpha*(choice-updated)
        out=torch.cat([anchor_token,choice],1)
        assert torch.equal(out[:,:16],bank[:,:16])
        self.seen_tags.append(dict(chunk=self.completed,history=hit,update=use))
        with (record_root/'admission.jsonl').open('a')as f:
            f.write(json.dumps(dict(chunk=self.completed,mode=mode,wrote=use,read=hit,q=trust.tolist(),
                novel=safe_new.tolist(),accept=ok.tolist(),visible=data[:,6].tolist()))+'\n')
        return out
    ObjectMemory.begin_stream=begin
    ObjectMemory._advance=advance
