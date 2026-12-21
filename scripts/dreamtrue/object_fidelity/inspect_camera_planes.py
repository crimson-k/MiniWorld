"""Inspect layer outputs on eight development videos without reading reference annotations."""
from emit_rigid_trial import *
import cv2
from scipy.spatial.transform import Rotation
@torch.inference_mode()
def show(dry):
    torch.set_num_threads(1);torch.backends.cudnn.allow_tf32=True
    torch.set_float32_matmul_precision('high')
    loc=reader();angle=load_cmd('motion_first_5100');prior=camera()
    state=torch.load(root/'triplane_8000.pt',map_location='cpu',weights_only=False)
    net=Layered().cuda().eval().to(memory_format=torch.channels_last)
    net.load_state_dict(state['model'])
    ks={(x['task'],x['episode'])for x in json.loads((area/'development_inputs.json').read_text())}
    work=sorted([r for r in rows('dev')if(r['task'],r['source_episode_index'])in ks],key=length,reverse=True)
    grid=[]
    for r in work[:1 if dry else 8]:
        x,f,top,base,_=packet(r,loc)
        p,R,q,c=command_infer(angle,cmd_packet(r,loc))
        meta=torch.cat([top,base.expand(len(x),-1),p,q.expand(len(x),-1),R.flatten(1),c[:,None]],1)
        with np.load(S/'native_dev_4000'/'raw'/(key(r)+'.npz'))as im:y=batchval(im['bgr'])
        ref=batchval(read_video(D/r['video'],[0]))
        cmd=batchval(robot(r,range(len(x))))
        idx=(torch.tensor([.58,.95],device='cuda')*(len(x)-1)).long()
        with torch.autocast('cuda',torch.bfloat16):
            direct=crop(prior.integrate(y[idx],ref.expand(2,-1,-1,-1),cmd[idx],y[idx-1],1),top[idx].long()).clamp(0,1)
            out,det=net(torch.cat([x[idx],direct],1),f.expand(2,-1,-1,-1),meta[idx])
        full,sil,dens,_,flow,seen,layer,quality=det
        show=full*sil.sigmoid()+.5*(1-sil.sigmoid())
        gate=seen.sigmoid()*quality
        print(key(r),gate.mean().item(),gate.max().item(),(direct-out).abs().mean().item())
        values=[f[:,:3].expand(2,-1,-1,-1),direct,show,layer*seen.sigmoid()+.5*(1-seen.sigmoid()),gate.expand(-1,3,-1,-1),out]
        grid.append(torch.cat(values,3).permute(0,2,3,1).reshape(256,-1,3).clamp(0,1).cpu().numpy())
    if not dry:
        image=(np.concatenate(grid)*255).round().astype('uint8')
        assert cv2.imwrite(str(area/'work'/'inspectPlanes.jpg'),image,[1,94])
if __name__=='__main__':show('--probe'in sys.argv)

