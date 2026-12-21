"""Cache causal, predicted poses only, in the original order of training observations."""
from fit_calibrated_view import loadset,calibrated,cache
from register_forecast import ShapeRegister,read_volume,register,root,torch,chw
import time,sys,numpy as np
@torch.no_grad()
def run(tag,probe):
    torch.set_num_threads(1);torch.set_float32_matmul_precision('high')
    x=torch.load(root/(tag+'.pt'),map_location='cpu',weights_only=False)
    vol=read_volume(x['volume'])
    model=ShapeRegister().cuda().to(memory_format=torch.channels_last).eval()
    model.load_state_dict(x['weight'])
    d=loadset(probe)
    q=calibrated(d,x['volume'])
    images,origins,_,_,poses,_,_,_,index,size,keys=d
    assert set(keys)<=set(x['keys'])
    t=time.monotonic()
    output=[]
    for i in range(0,size,24):
        b=slice(i,min(i+24,size))
        with torch.autocast('cuda',torch.bfloat16):
            obs=chw(images[b]).float()/255.
            v=tuple(z[index[b]]for z in q)
            steps=register(model,vol,obs,poses[b],origins[b],v,x['rounds'])
        out,err=steps[-1]
        output.append(torch.cat([out,err],1))
        if i%4800==0:print(i,round(time.monotonic()-t,2))
    z=torch.cat(output)
    assert z.shape==(size,17)and torch.isfinite(z).all()
    print('cached',size,round(time.monotonic()-t,2),torch.cuda.max_memory_reserved()//1048576)
    if not probe:
        with (cache/('registered_'+tag+'.npz')).open('xb')as fp:
            np.savez(fp,pose=z.cpu().numpy(),keys=keys,index=index[:size].cpu().numpy())
if __name__=="__main__":run(sys.argv[1],"--probe"in sys.argv)
