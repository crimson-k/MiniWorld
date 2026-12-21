"""Audit a single prediction with its first-view evidence. GT is loaded only in offline display."""
from emit_print_surface import *
import cv2
@torch.inference_mode()
def run(probe):
    import os
    torch.set_num_threads(1);cv2.setNumThreads(1)
    scene=base_model(),suite()
    rows_dev=sorted(rows('dev'),key=length,reverse=True)
    # All tasks pass the same function. Only which crops are shown varies.
    meta=[];out=[];start=time.monotonic()
    for j,r in enumerate(rows_dev[:1 if probe else 48]):
        with np.load(S/'native_dev_4000'/'raw'/(key(r)+'.npz'))as st:raw=st['bgr']
        n=length(r)
        ids=np.array([int((n-1)*v)for v in (.38,.55,.73,.90)])
        i=torch.as_tensor(ids,device='cuda')
        torch.set_float32_matmul_precision('high')
        y,s,uv,origin,coarse,ref,top=deploy(*scene,r,raw)
        p=packet(r,'combined')[0]
        torch.set_float32_matmul_precision('highest')
        data=s[i].permute(0,3,1,2).float()/255.
        values=estimate(data,ref,top.float(),origin[i],p[i],'visual')
        donor,fg,vis,geo,err,diff,depth,_=values
        partial=compose(data,values,'solid')
        pt=origin[i]
        # No information from the following code is returned to the render process.
        gt=batchval(read_video(D/r['video'],ids))
        mask=torch.cat([fg,data[:,3:4],vis*data[:,4:5]],1)
        projection=fg*donor+(1.-fg)*.72
        predicted=byte(torch.cat([ref[:,:3].expand_as(donor),crop(gt,pt),data[:,5:8],data[:,:3],projection,mask,data[:,:3]+partial],3)).cpu().numpy()
        meta.append([key(r),geo.flatten().cpu().tolist(),err.flatten().cpu().tolist(),ids.tolist()])
        out.append(predicted)
        if j%6==0:print(j,key(r),time.monotonic()-start)
    if not probe:
        final=root/'views_after_motion.npz'
        with final.open('xb')as f:np.savez(f,photos=np.stack(out),meta=json.dumps(meta))
if __name__=='__main__':run('--probe'in sys.argv)

