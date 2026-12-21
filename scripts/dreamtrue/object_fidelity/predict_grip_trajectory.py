"""Causal pose stream readout from a generated RGB clip and projected commands.
The encoded predictions are saved first; evaluation runs in a separate process.
"""
from render_lit_robot import capture,suite,base_model,root,key,rows,S,length,np,torch
from grip_observer import MovementObserver,cat
from collect_response_trace import input_view
from pathlib import Path
import sys,time
def reader(tag):
    c=torch.load(root/(tag+'.pt'),map_location='cpu',weights_only=False)
    assert set(c['keys'])==set(map(key,rows('fit')))
    net=MovementObserver(c['mode']).eval().cuda()
    net.load_state_dict(c['model'])
    return net
@torch.inference_mode()
def feed(net,packet):
    image,pose,tf,origin,first=packet
    args=(image[None].float()/255.,pose[None],tf[None],origin[None],first[None].float()/255.)
    (P,R,Q,qual),(A,t,logits,alpha,Po,Ro,_,_)=net(*args)
    forecast=cat(P,Q.expand_as(P),R.flatten(-2),pose[None,:,15:16])
    assert torch.isfinite(forecast).all()
    return forecast[0],(A[0],t[0],qual[0].sigmoid(),logits[0].softmax(-1),alpha[0,:,0])
def run(tags,probe):
    torch.set_num_threads(1)
    models=base_model(),suite()
    nets={tag+'_contact'+('_trial' if probe else ''):reader(tag)for tag in tags}
    for v in nets:(root/v).mkdir(exist_ok=False)
    pool=sorted(rows('dev'),key=length,reverse=True)
    assert len(pool)==48
    t=time.monotonic()
    for j,r in enumerate(pool[:1 if probe else 48]):
        with np.load(S/'native_dev_4000'/'raw'/(key(r)+'.npz'))as f:
            assert f['task']==r['task'] and f['episode']==r['source_episode_index']
            frames=f['bgr']
        assert len(frames)==length(r)
        torch.set_float32_matmul_precision('high');torch.backends.cudnn.allow_tf32=True
        y,(x,uv,g,ref,origin,pose,top,link,*_)=capture(models,r,frames)
        torch.set_float32_matmul_precision('highest');torch.backends.cudnn.allow_tf32=False
        inp=input_view(x,pose,link,origin,ref[0])
        for tag,net in nets.items():
            prediction,(A,k,conf,select,ret)=feed(net,inp)
            if j==0:
                h=len(x)//2
                short,_=feed(net,(*[a[:h] for a in inp[:-1]],inp[-1]))
                gap=(prediction[:h]-short).abs().amax().item()
                print('truncation difference',tag,gap);assert gap<.0003
            np.save(root/tag/(key(r)+'.npy'),prediction.cpu().numpy())
            np.savez(root/tag/(key(r)+'.npz'),A=A.cpu().numpy(),k=k.cpu().numpy(),
                    confidence=conf.cpu().numpy(),choice=select.cpu().numpy(),retention=ret.cpu().numpy())
        if j%6==0:print('pictures',j,key(r),round(time.monotonic()-t,2),torch.cuda.max_memory_reserved()//1048576)
if __name__=='__main__':run([t for t in sys.argv[1:]if not t.startswith('--')],'--probe'in sys.argv)

