"""Offline visualization: first held-out training input, inferred volume and discharged forecast.
No future views, segmentation labels, GT object names or poses are read.
"""
from sample_actor_view import *
from invert_texel_volume import fit_one,plane
from texel_volume import CameraVolume
from surface_patches import root
from score_closed_dev import area
from particle_observations import logical_crop
from infer_command_motion import command_infer,arm_frames
import cv2,json,sys
from torch.nn import functional as F
def load_vol(tag,pilot):
    st=torch.load(root/(tag+'.pt'),map_location='cpu',weights_only=False)
    assert not set(st['keys']) & set(map(key,rows('dev')+rows('test')))
    if not pilot:assert set(st['keys'])==set(map(key,rows('fit')))
    model=CameraVolume().to(memory_format=torch.channels_last,device='cuda').eval()
    model.load_state_dict(st['model'])
    return model
def flat(y,mask):
    return y*mask+.83*(1.-mask)
@torch.no_grad()
def run(tag,pilot):
    torch.set_num_threads(1);torch.set_float32_matmul_precision('high')
    net=load_vol(tag,pilot).requires_grad_(False)
    locator,angles=reader(),load_cmd('motion_first_5100')
    select={(x['task'],x['episode'])for x in json.loads((area/'development_inputs.json').read_text())}
    work=sorted([r for r in rows('dev')if(r['task'],r['source_episode_index'])in select],key=length,reverse=True)
    assert len(work)==8;out=[]
    for r in work[:1 if pilot else 8]:
        im=batchval(read_video(D/r['video'],[0]))
        arm=batchval(robot(r,[0]))
        first,top=anchor(locator,im,arm)
        n=length(r)
        q=torch.tensor(arm_frames(r,range(n)),device='cuda')
        pos,rot,start,prob=command_infer(angles,(F.avg_pool2d(first,2),top.float(),q[None]))
        idx=torch.linspace(0,n-1,6,device='cuda').round().long()
        p=torch.cat([pos,start.expand(n,-1),rot.flatten(1),prob[:,None]],1)[idx]
        origin=logical_crop(p).float()
        ids,basis,shift,loss=fit_one(net,first,top.float(),start)
        print('loss at frame0',loss.detach().cpu().tolist())
        with torch.autocast('cuda',torch.bfloat16):
            x,m,*_=net.render(plane(net,ids).expand(len(p),-1,-1,-1,-1),ids.expand(len(p),-1),p,origin,basis.expand(len(p),-1,-1),shift.expand(len(p),-1))
        panel=torch.cat([flat(first[:,:3],first[:,4:5]),flat(x,m.sigmoid())])
        assert torch.isfinite(panel).all()
        out.append(panel.permute(2,0,3,1).flatten(1,2).cpu().numpy())
        print(key(r),float((m>0).sum()/6))
    assert cv2.imwrite(str(area/'work'/('inv_'+tag+'.jpg')),(np.vstack(out).clip(0,1)*255).round().astype('u1'),[1,94])
if __name__=='__main__':run(sys.argv[1],'--probe'in sys.argv)
