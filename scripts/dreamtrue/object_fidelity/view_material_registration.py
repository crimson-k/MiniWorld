"""Inspection-only sparse contact sheet of RGB-generated point predictions. No fitting."""
from render_aligned_radiance import *
from pathlib import Path
import cv2,numpy as np
def run(probe):
    model=pointModel('pointFine_14600')
    pool=sorted(rows('dev'),key=length,reverse=True)
    choose=pool[:1] if probe else pool
    target=Path(root)/'point_observations_preview'
    if not probe:target.mkdir(exist_ok=False)
    for k,r in enumerate(choose):
        y,pack=read(r,"4000")
        t=deployment(r)
        idx=torch.linspace(0,len(y)-1,7,device=y.device).round().long()
        x,uv,ref,origin,pose,m,tf=get(pack,idx,(0,))
        fields=surface(model,t,idx,pack[2][idx],origin[:,0],ref,m,False)
        ids=addr(pack[4][idx].long())
        font=torch.cat([x[:,0,5:8],x[:,0,:3],fields[:,:3]*fields[:,3:4],fields[:,14:17]*fields[:,3:4]],2)
        image=font.permute(2,0,3,1).flatten(1,2).clamp(0.,1.).mul(255.).round().byte().cpu().numpy()
        print(key(r),int(t[1][0]),round(float(t[-1]),4),torch.cuda.max_memory_reserved()//1048576) 
        if not probe:cv2.imwrite(str(target/(key(r)+'.jpg')),image,[1,98])
if __name__=='__main__':run('--probe'in sys.argv)

