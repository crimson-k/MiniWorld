"""Per-clip initial-view calibration for the 432 training episodes. No ground truth is read."""
from prepare_surface_labels import train_examples,root,key,nframes
from fuse_texel_volume import read_volume
from invert_texel_volume import fit_one
import numpy as np,torch,time,sys
def run(tag,n,i,probe):
    torch.set_num_threads(1);torch.set_float32_matmul_precision('highest')
    net=read_volume(tag)
    directory=root/('calibration_'+tag+('_trial'if probe else ''))
    directory.mkdir(exist_ok=True)
    jobs=sorted(train_examples(),key=nframes,reverse=True)[i::n]
    t=time.monotonic();err=[]
    for j,r in enumerate(jobs[:2]if probe else jobs):
        name=key(r)+'.npz'
        with np.load(root/'capture_texel_fit'/name)as f:
            ref=torch.tensor(f['first'],device='cuda').float().permute(0,3,1,2)/255.
            top=torch.tensor(f['top'],device='cuda').float()[None]
            Q=torch.tensor(f['pose'][0,3:6],device='cuda').float()
        latent,basis,move,loss=fit_one(net,ref,top,Q)
        assert torch.isfinite(loss).all()
        err.append(loss.cpu().numpy())
        dst=directory/name
        with dst.open('xb')as f:np.savez(f,latent=latent.cpu().numpy()[0],orientation=basis.cpu().numpy()[0],shift=move.cpu().numpy()[0],error=err[-1])
        if j%24==0 or probe:print(j,len(jobs),np.mean(err,axis=0).round(4).tolist(),round(time.monotonic()-t,2))
    print(len(err),np.mean(err,axis=0).round(4).tolist(),round(time.monotonic()-t,2),torch.cuda.max_memory_reserved()//1048576)
if __name__=='__main__':run(sys.argv[1],int(sys.argv[2]),int(sys.argv[3]),'--probe'in sys.argv)
