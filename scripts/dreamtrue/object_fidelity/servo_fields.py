"""Supersampled arm cues for a causal RGB decoder. Robot link mesh comes from command FK.
The renderer has no knowledge of target objects. Empty pixels have all eight channels set to zero.
"""
from infer_hand_response import ArmRenderer,commands,tracked,ct,np,FK
from surface_patches import root
class Fields(ArmRenderer):
    def __init__(self):
        self.tri=np.load(FK.parent/'tri.npy')
        assert self.tri.flags.c_contiguous and self.tri.dtype==np.float32
        self.call=ct.CDLL(str(root/'servo_fields.so')).surface_render
        self.call.argtypes=[ct.c_void_p,ct.c_int,ct.c_void_p,ct.c_void_p,ct.c_int,ct.c_void_p]
    def __call__(self,poses,ids):
        xf,opening=[np.ascontiguousarray(x[ids],dtype='f') for x in poses]
        n=len(xf);assert xf.shape==(n,2,10,3,4) and opening.shape==(n,2)
        out=np.empty((n,240,320,8),'u1')
        if self.call(self.tri.ctypes.data,len(self.tri),xf.ctypes.data,opening.ctypes.data,n,out.ctypes.data):
            raise RuntimeError('Arm surface rasterizer')
        return out

