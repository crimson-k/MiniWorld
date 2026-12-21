"""Execute the trained causal servo model followed by the frozen arm-only rasterizer.
Independent of simulated object poses and labels. The only robot input is the command stream.
"""
from hand_response import *
from surface_patches import batchval,anchor
from rgb_io import read_video,robot
import ctypes as ct

@torch.inference_mode()
def predict(net,r,ref,base,check=False):
    q,tr=commands(r)
    x=torch.from_numpy(inputs(q,tr)).cuda().unsqueeze(0)
    ref=F.avg_pool2d(ref,2)
    # Keep rotation/translation and small finger offsets at full precision.
    out=net(ref,base.float(),x)[0][0]
    assert torch.isfinite(out).all()
    if check:
        j=len(q)//2
        y=x.clone()
        y[:,j:]=y[:,j:].flip(1)
        diff=(net(ref,base.float(),y)[0][0,:j]-out[:j]).abs().max().item()
        assert diff==0.,diff
        print('future replacement max',diff)
    change=out.cpu().numpy()
    # Physical slide limits only, no clipping of commanded rotation channels.
    return change,tracked(tr,q[:,:,6],change)
class ArmRenderer:
    def __init__(self):
        self.tri=np.load(FK.parent/'tri.npy')
        assert self.tri.flags.c_contiguous and self.tri.dtype==np.float32
        self.call=ct.CDLL(str(FK.parent/'renderer.so')).render
        self.call.argtypes=[ct.c_void_p,ct.c_int,ct.c_void_p,ct.c_void_p,ct.c_int,ct.c_void_p]
    def __call__(self,poses,ids):
        xf,opening=[np.ascontiguousarray(x[ids],dtype='f') for x in poses]
        n=len(xf);assert xf.shape==(n,2,10,3,4) and opening.shape==(n,2)
        out=np.empty((n,240,320,4),'u1')
        if self.call(self.tri.ctypes.data,len(self.tri),xf.ctypes.data,opening.ctypes.data,n,out.ctypes.data):raise RuntimeError('Arm rendering')
        return out
def sample(net,camera,r):
    img=batchval(read_video(D/r['video'],[0]))
    command=batchval(robot(r,[0]))
    ref,base=anchor(camera,img,command)
    return predict(net,r,ref,base)

