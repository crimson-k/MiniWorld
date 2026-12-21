"""C's 24-step sliding sampler with differentiable re-evaluation; no parameter updates here."""
from __future__ import annotations
import torch
from torch.utils.checkpoint import checkpoint

class Forward:
    def __init__(self, impl):
        self.impl = impl
    def __getattr__(self, key):
        return getattr(self.impl,key)

class Memory(Forward):
    def finish_chunk(self, index, chunk):
        # z_global is written in place by the sampler. Preserve this exact view for backward.
        self.impl.finish_chunk(index,chunk.clone())

class StreamNet(Forward):
    def __init__(self, net, monitor=False):
        super().__init__(net)
        self.object_memory = Memory(net.object_memory)
        self.count = 0
        self.commits = 0
        self.monitor=monitor
        self.records={}
    def forward_with_cache(self, x, t, cond, *, past_kv_list, current_position_offset, render_start, return_kv, chunk_size):
        # Capture the correct bank and command render at each step, including on recomputation.
        net = self.impl
        def f(z,bank,render,kv):
            prev,ctx=net.object_memory.bank,net.vace.context
            net.object_memory.bank=bank
            net.vace.context=render
            try:
                return net._window_forward(z,t,cond,past_kv_list=kv,
                    current_position_offset=current_position_offset,return_kv=return_kv,
                    chunk_size=chunk_size,render_start=render_start)
            finally:
                net.object_memory.bank=prev
                net.vace.context=ctx
        vel,keys=checkpoint(f,x.clone() if return_kv else x,
            net.object_memory.bank,net.vace.context,past_kv_list,
            use_reentrant=False,preserve_rng_state=False)
        if return_kv:
            self.commits+=1
        else:
            i=self.count
            self.count+=1
            if self.monitor:
                def receive(g):
                    self.records[i]=g.float().norm().detach()
                vel.register_hook(receive)
        return vel,keys

def rollout(den, first, rgbd, mask, noise, monitor=False):
    assert not den.training and den.steps==24 and den.df_chunk_size==2 and den.cfg_scale==1
    b,_,length,h,w=noise.shape
    assert first.shape[2]==1 and length<=32 and (h,w)==(15,20)
    den.net.vace.condition(rgbd,mask)
    proxy=Forward(den)
    proxy.net=StreamNet(den.net,monitor)
    # Unwrap only the no_grad decorator. Use the production FIFO, step schedule,
    # context pinning, KV commits and object-memory timing, without preview decoding.
    fn=type(den).generate_eval_latents_streaming.__wrapped__
    result=fn(proxy,first.expand_as(noise),noise.new_empty(b,length,0),
        total_len=length,history_len=1,max_cache_chunks=12,
        inflight_chunks=4,sink_frames=1,noise=noise)
    assert result.requires_grad and torch.equal(result[:,:,:1],first)
    return result,proxy.net
