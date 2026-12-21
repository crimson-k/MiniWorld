"""Fit a first-image volume. RGB and physical training annotations supervise its projections only.
The camera transform of any future object pose is unavailable to the deployment code.
"""
from fit_texel_volume import *
def measurements(ds):
    targets=[]
    for k in ds[-1]:
        with np.load(S/'gt'/(k+'.npz'))as z:x=z['pose']
        R=E[None,:,:3]@Rotation.from_quat(x[:,[4,5,6,3]]).as_matrix()
        pos=x[:,:3]@E[:,:3].T+E[:,3]
        targets.append(np.concatenate((pos,R.reshape(-1,9)),1))
    assert sum(map(len,targets))==ds[-2]
    return torch.as_tensor(np.concatenate(targets,0),device='cuda',dtype=torch.float)
def observe(model,ds,tgt,batch,indirect):
    x,c,y,u,m,ref,top,flow,index,n,keys=ds
    i=torch.randint(n,(batch,),device='cuda')
    j=index[i]
    norm=lambda x:chw(x).float()/255.
    first=norm(ref[j])
    # This is the entire inference model for predicting appearance in the object's coordinates.
    planes,code,view,off=model.represent(first,top[j],m[i,3:6])
    # Training loss measured by projecting this volume onto timestamp-specific training rays.
    target=tgt[i]
    init_coords=torch.searchsorted(index[:n].contiguous(),j)
    source=tgt[init_coords]
    if indirect:
        eye=torch.eye(3,device='cuda').view(1,9)
        sensor=torch.cat([target[:,:3],source[:,:3],eye.expand(batch,-1),m[i,15:]],1)
        projected=model.render(planes,code,sensor,c[i],target[:,3:].reshape(-1,3,3),torch.zeros_like(off),0.)
    else:
        projected=model.render(planes,code,m[i],c[i],view,off,.12)
    measured=norm(y[i])
    out=(*projected,view,off+m[i,3:6],code)
    loss,parts=terms(out,(measured,source[:,3:].reshape(-1,3,3),source[:,:3]))
    rgb,ell,extra,_=projected
    raw,v,full=measured.split((3,1,1),1)
    # Prioritise small markings without treating occluder outlines as markings.
    inside=(-F.max_pool2d(-v,3,1,1))
    def hf(a):
        return (a-F.avg_pool2d(a,5,1,2,count_include_pad=False))*inside
    a,d=hf(rgb),hf(raw)
    def rms(a):
        return torch.sqrt(F.avg_pool2d(a.square(),7,3,3)+1.e-5)
    detail=mean((a-d).abs(),v)+mean((rms(a)-rms(d)).abs(),F.avg_pool2d(v,7,3,3))
    val=loss+5.5*detail
    return val,[*parts,detail]
def run(tag,n,b,probe):
    torch.manual_seed(7428);torch.set_num_threads(1);torch.set_float32_matmul_precision('high')
    train=loadset(probe)
    labels=measurements(train)
    model=CameraVolume().cuda().to(memory_format=torch.channels_last)
    init=torch.load(root/"cameraAtlas_6400.pt",map_location="cpu",weights_only=False)
    assert set(train[-1])<=set(init["keys"])
    model.load_state_dict(init["model"])
    copycat=copy.deepcopy(model).eval().requires_grad_(False)
    selector=lambda m:list(m.parameters())+[v for v in m.buffers()if v.dtype==torch.float]
    left,right=selector(copycat),selector(model)
    planes=[model.planes,model.base]
    rest=[q for q in model.parameters() if all(q is not plane for plane in planes)]
    optimizer=torch.optim.AdamW([{'params':rest},{'params':planes}],.00032,fused=True,weight_decay=.001)
    start=time.monotonic()
    for i in range(1,n+1):
        val=min(1.,i/120)*(.6+.4*math.cos(i*math.pi/n))
        optimizer.param_groups[0]['lr']=.00015*val
        optimizer.param_groups[1]['lr']=.0017*val
        optimizer.zero_grad(set_to_none=True)
        indirect=sys.argv[4]=="rigid"
        with torch.autocast('cuda',torch.bfloat16):
            objective,track=observe(model,train,labels,b,indirect)
        objective.backward()
        nn.utils.clip_grad_norm_(model.parameters(),2.,error_if_nonfinite=True)
        optimizer.step()
        with torch.no_grad():torch._foreach_lerp_(left,right,max(.012,2./(i+2)))
        if i in (1,10,n)or i%400==0:
            print(i,'loss',round(float(objective.detach()),4),[round(float(x.detach()),5)for x in track],round((time.monotonic()-start)/i,4),'s/step',torch.cuda.max_memory_reserved()//1048576)
        if i==n or (not probe and i==n//2):
            with (root/(tag+'_'+str(i)+'.pt')).open('xb')as file:torch.save(dict(model=copycat.state_dict(),keys=train[-1],objective=sys.argv[4]),file)
if __name__=='__main__':run(sys.argv[1],int(sys.argv[2]),int(sys.argv[3]),'--probe'in sys.argv)

