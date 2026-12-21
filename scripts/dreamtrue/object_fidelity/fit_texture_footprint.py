"""Estimate footprint shape from the same masked FIT RGB photographs as the
existing point model. Keep positions and widths fixed so that only appearance
learning is assessed. A second control has no per-point spatial derivatives.
"""
from fit_moving_radiance import obs,cols,root
from texture_footprint import ColourFootprint,torch
import sys,time,math
def run(tag,mode,total,batch,probe):
    torch.set_num_threads(1);torch.manual_seed(6121701)
    torch.set_float32_matmul_precision("highest")
    ds,grid=obs(probe)
    parent=torch.load(root/'pointFine_14600.pt',weights_only=False,map_location='cpu')
    assert set(parent['keys'])==set(ds[-1])
    net=ColourFootprint(len(grid['volume']),parent["points"],mode).cuda()
    missing,extra=net.load_state_dict(parent['model'],strict=False)
    assert 'tex' in missing and not extra
    net.requires_grad_(False)
    params=[(net.c,.018),(net.light,.0055)]
    if mode!='flat':params+=[(net.tex,.062)]
    if mode=='ridge':params+=[(net.curve,.032)]
    opt=torch.optim.Adam([dict(params=[x.requires_grad_(True)],lr=y)for x,y in params],fused=True)
    t=time.monotonic()
    for i in range(1,total+1):
        f=.12+.88*math.cos((i-1)/total*math.pi*.5)**2
        for j,v in enumerate(opt.param_groups):v['lr']=f*params[j][1]
        opt.zero_grad(set_to_none=True)
        loss,aux=cols(net,ds,batch)
        loss=loss+.0016*net.tex.square().mean()
        if mode=='ridge':loss=loss+.0012*net.curve.square().mean()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(net.parameters(),1.,error_if_nonfinite=True)
        opt.step()
        if i in (1,10,total) or i%600==0:
            print('step',i,[round(float(u.detach()),6)for u in [loss,*aux]],'seconds',round((time.monotonic()-t)/i,5),'MiB',torch.cuda.max_memory_reserved()//1048576)
        if (i==total//2 and not probe)or i==total:
            with (root/(tag+'_'+str(i)+'.pt')).open('xb')as f:
                torch.save(dict(model=net.state_dict(),keys=ds[-1],mode=mode,points=net.n,steps=i,parent="pointFine_14600"),f)
if __name__=='__main__':run(sys.argv[1],sys.argv[2],int(sys.argv[3]),int(sys.argv[4]),'--probe'in sys.argv)

