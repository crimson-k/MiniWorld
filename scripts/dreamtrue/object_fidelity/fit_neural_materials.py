"""Learn per-ray object surface geometry and texture transport on training trajectories."""
from neural_material_layers import Parallax,torch,nn,F,hw,ch
from common import S,E
from scipy.spatial.transform import Rotation
from fit_causal_surface import mean,root
from prepare_surface_labels import train_examples,nframes,key,root as cache
from patch_feature_teacher import make_teacher,compare
from concurrent.futures import ThreadPoolExecutor
import sys,time,copy,math,numpy as np
def loadset(probe):
    directory=cache/('surfaceobs_trial'if probe else 'surfaceobs_fit')
    pool=sorted(train_examples(),key=nframes,reverse=True)
    keys=list(map(key,pool))
    n=sum((nframes(r)+3)//4 for r in pool)
    def zeros(*s,t=torch.float):return torch.zeros(*s,dtype=t,device='cuda')
    x=zeros(n,128,128,18,t=torch.uint8); y=zeros(n,128,128,5,t=torch.uint8)
    truth=zeros(n,15);c=zeros(n,2);m=zeros(n,16);idx=zeros(n,t=torch.long)
    u=zeros(n,128,128,3,t=torch.int16)
    f=zeros(len(keys),128,128,5,t=torch.uint8)
    top=zeros(len(keys),2);hull=zeros(len(keys),128,128,3)
    def read(i):
        with np.load(directory/(keys[i]+'.npz'))as z:
            values=tuple(z[k]for k in ('images','origin','target','uv','pose','first','top'))
        with np.load(S/'gt'/(keys[i]+'.npz'))as label:
            p=label['pose']
            R=E[:,:3]@Rotation.from_quat(p[:,[4,5,6,3]]).as_matrix()
            P=p[:,:3]@E[:,:3].T+E[:,3]
            transform=np.concatenate([P,P[:1].repeat(len(p),axis=0),(R@R[0].T).reshape(-1,9)],1).astype('f')
        return values+(np.load(cache/'rayfit'/(keys[i]+'.npy')),transform)
    valid=[i for i,k in enumerate(keys)if (directory/(k+'.npz')).exists()]
    assert len(valid)>=3 and (probe or len(valid)==432)
    t=time.monotonic();q=0
    with ThreadPoolExecutor(3)as p:
        todo=[p.submit(read,j)for j in valid[:4]]
        for i,j in enumerate(valid):
            arr=todo.pop(0).result()
            if i+4<len(valid):todo.append(p.submit(read,valid[i+4]))
            size=len(arr[0]);s=slice(q,q+size)
            for v,w in zip([x[s],c[s],y[s],u[s],m[s],f[j:j+1],top[j],hull[j],truth[s]],arr):
                v.copy_(torch.from_numpy(w))
            idx[s]=j;q+=size
    print('cached',len(valid),q,n,round(time.monotonic()-t,2))
    return x,c,y,u,m,f,top,hull,truth,idx,q,[keys[i]for i in valid]
def get_inputs(ds,batch):
    x,c,y,u,m,f,top,hull,truth,idx,n,keys=ds
    k=torch.randint(n,(batch//2,),device='cuda')
    s=torch.randint(1,4,k.shape,device='cuda')
    p=torch.where((k>=s)&(idx[k]==idx[(k-s).clamp_min(0)]),k-s,k+s)
    assert torch.equal(idx[p],idx[k])
    k=torch.cat([p,k]);j=idx[k];pos=c[k]
    unpack=lambda a:a.permute(0,3,1,2).float()
    norm=lambda a:unpack(a)/255.
    g=norm(y[k])
    item=m[k].clone()
    item[:,:3]+=torch.randn_like(item[:,:3])*.0016
    return (norm(x[k]),norm(f[j]),top[j],item,pos),(g[:,:3],g[:,3:],unpack(u[k]),truth[k])
@torch.no_grad()
def train_registration(net,pose,truth,origin):
    # Loss-only: find where a labelled surface would project at the predicted rigid motion.
    # The auxiliary renderer learns texture without averaging the colour across misaligned pixels.
    # Neither the target pose nor this grid enters the forward pass.
    with torch.autocast('cuda',enabled=False):
        b=len(pose)
        p0,s0,r0=truth.split([3,3,9],1)
        p,s,r,_=pose.split([3,3,9,1],1)
        u=hw(net.grid)*64.+63.5+origin[:,None,None]
        ray=torch.cat([(u-net.k)/358.64218,torch.ones_like(u[...,:1])],-1)
        x=ray*p0[:,None,None,2:3]-p0[:,None,None]
        source=x.flatten(1,2)@r0.view(b,3,3)+s0[:,None]
        approx=(source-s[:,None])@r.view(b,3,3).transpose(1,2)+p[:,None]
        loc=approx[:,:,:2]/approx[:,:,2:3].clamp_min(.13)*358.64218+net.k
        match=loc.view_as(u)-u
        reliable=((p0-p).norm(dim=1)<.05)&((r-r0).norm(dim=1)<.50)
        align=hw(net.grid)+(match/64. if net.register else torch.zeros_like(match))
        on_screen=ch((align.abs().amax(3,True)<.965).float())
        return align,on_screen*reliable[:,None,None,None]
def compute(net,ins,labels,teacher):
    gt,mask,links,truth=labels
    visible,whole=mask.split(1,1)
    crop,ref,top,pose,origin=ins
    frame,logits,texture,body,uv,active,exposed,shift,source,mix=net(*ins)
    grid,reliable=train_registration(net,pose,truth,origin)
    raw=torch.cat([texture,body,ch(uv),active],1)
    compare_at=F.grid_sample(raw,grid,mode='bilinear',padding_mode='border',align_corners=False)
    mat,solid,still,active0=compare_at.split([3,1,2,1],1)
    w=reliable*visible
    patch=F.max_pool2d(whole,9,1,4)
    follow=links[:,2:]
    target=links[:,:2]/32.-top[:,:,None,None]
    transfer=mean(torch.log1p((64*(still+1)-.5-target).abs()),follow*reliable)
    coverage=mean(F.binary_cross_entropy_with_logits(solid,whole,reduction='none'),reliable*(.02+patch))
    address=mean(F.binary_cross_entropy_with_logits(active0,follow,reduction='none'),w)
    pigment=mean((mat-gt).abs(),w)
    both=torch.minimum(w[:,:,1:],w[:,:,:-1])
    t=mat-gt
    print_loss=mean((t[:,:,1:]-t[:,:,:-1]).abs(),both)+mean((t[:,:,:,1:]-t[:,:,:,:-1]).abs(),torch.minimum(w[:,:,:,1:],w[:,:,:,:-1]))
    coverage+=mean(F.binary_cross_entropy_with_logits(logits,mask,reduction='none'),patch+.036)
    track=mean(torch.log1p((64*(source+1)-.5-target).abs()),follow)
    err=frame-gt
    pix=mean(err.square(),.035+patch)
    edge=mean((err[:,:,1:]-err[:,:,:-1]).abs(),.038+patch[:,:,1:])+mean((err[:,:,:,1:]-err[:,:,:,:-1]).abs(),.038+patch[:,:,:,1:])
    def contrast(a):
        hi=a-smooth(a)
        return torch.sqrt(F.avg_pool2d(hi.square().mean(1,True),7,2,3)+.00005)
    pattern=mean((contrast(frame)-contrast(gt)).abs(),F.avg_pool2d(patch+.05,7,2,3))
    img,diff_time=compare(teacher,frame,gt,whole,True)
    render_loss=2.4*pigment+1.5*print_loss+.34*coverage+.075*transfer+.05*address
    scene_loss=.066*track+.0029*mean(shift.abs(),patch)+62.*pix+3.8*edge+10.*pattern+2.5*img+.87*diff_time
    return render_loss+scene_loss,[pix,edge,pigment,print_loss,transfer,track,coverage,img,diff_time]
def smooth(x):return F.avg_pool2d(x,5,1,2,count_include_pad=False)
def run(tid,count,batch,probe,volume):
    torch.manual_seed(6027)
    torch.set_num_threads(1)
    torch.backends.cudnn.allow_tf32=True
    torch.set_float32_matmul_precision('high')
    net=Parallax(volume).cuda().to(memory_format=torch.channels_last)
    avg=copy.deepcopy(net).eval().requires_grad_(False)
    params=lambda x:list(x.parameters())+[k for k in x.buffers()if k.dtype==torch.float]
    a,b=params(avg),params(net)
    opt=torch.optim.AdamW(net.parameters(),lr=.00032,weight_decay=.003,fused=True)
    teacher=make_teacher();ds=loadset(probe);t=time.monotonic()
    for j in range(1,count+1):
        opt.param_groups[0]['lr']=.00032*min(1.,(j+3)/160.)*(.15+.85*(math.cos(j*math.pi/count)+1.)*.5)
        opt.zero_grad(set_to_none=True)
        obs,targets=get_inputs(ds,batch)
        with torch.autocast('cuda',torch.bfloat16):
            loss,values=compute(net,obs,targets,teacher)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(net.parameters(),2.,error_if_nonfinite=True)
        opt.step()
        with torch.no_grad():torch._foreach_lerp_(a,b,max(.015,2./(j+2)))
        if j in (1,20,count)or j%250==0:print('it',j,round(loss.item(),4),[round(v.item(),5)for v in values],'sec/it',round((time.monotonic()-t)/j,4),'MiB',torch.cuda.max_memory_reserved()//1048576)
        if j==count or (j==count//2 and not probe):
            with (root/(tid+'_'+str(j)+'.pt')).open('xb')as file:
                torch.save(dict(weights=avg.state_dict(),keys=ds[-1],volume=volume,step=j),file)
if __name__=='__main__':run(sys.argv[1],int(sys.argv[2]),int(sys.argv[3]),'--probe'in sys.argv,'--unaligned'not in sys.argv)

