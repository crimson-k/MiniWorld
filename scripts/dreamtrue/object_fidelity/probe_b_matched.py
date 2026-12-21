"""Frozen B matched counterfactuals. Apply the same linear L16 R1 displacement direction only inside active updates."""
from probe_b_motion import *
from common import video_write
R=J/'steer16'
ids=[920042,920096,920140,920190,920196,920291]
mode=sys.argv[1]
phase=sys.argv[2]
assert mode in ('zero','1R','1L','1P','1N','24R','24L','24P','24N')
dest=R/'matched'/mode
dest.mkdir(exist_ok=True,parents=True)
class Tap:
    @torch.autocast('cuda',enabled=False)
    def __init__(self,net):
        a=np.load(R/'axis.npz')
        self.g=torch.from_numpy(a['G']).cuda()
        self.delta=torch.from_numpy(a['x' if mode[-1] in 'RL' else 'rand']).view(1,300,1152).cuda()
        self.delta*=0 if mode=='zero' else (1 if mode[-1] in 'RP' else -1)
        # Fourth axis has units of 5 cm-equivalent activation norm. It is null for all three readouts.
        v=torch.from_numpy(a['rand']).cuda()
        self.basis=torch.cat((self.g,(v*.05/v.square().sum())[None]),0)
        self.inv=torch.linalg.solve(self.basis@self.basis.T,self.basis)
        self.want=self.delta.flatten(1)@self.basis.T
        self.reps=24 if mode.startswith('24') else 1
        self.on=False
        f=net.forward_with_cache
        def catch(x,t,*a,**kw):
            self.on=False
            if not kw.get('return_kv',False):
                start=kw['render_start']
                scope=sys._getframe(1).f_locals
                flags=scope['host_flags'][scope['step']]
                assert start==scope['win_sf']
                self.i=[];self.j=[];self.k=[]
                for i in range(x.shape[2]):
                    k=start+i
                    if not k or not flags[k//2]:continue
                    self.n[k]+=1
                    if self.n[k]<=self.reps:
                        self.i.append(i);self.k.append(k-1);self.j.append(self.n[k]-1)
                self.on=bool(self.i)
            return f(x,t,*a,**kw)
        net.forward_with_cache=catch
        def hook(module,inputs,out):
            if not self.on:return
            z=out[0] if isinstance(out,tuple) else out
            view=z.reshape(-1,300,1152)
            old=view[self.i].float()
            with torch.autocast('cuda',enabled=False):
                edit=self.delta
                for a in range(5):
                    new=(old+edit).to(z.dtype)
                    dx=(new.float()-old).flatten(1)
                    achieved=dx@self.basis.T
                    if a<4:edit=edit+((self.want-achieved)@self.inv).view_as(old)
                self.effect[self.j,self.k]=achieved[:,:3]
                self.ctrl[self.j,self.k]=achieved[:,3]
            self.scale[self.j,self.k]=torch.stack((old.flatten(1).norm(dim=1),dx.norm(dim=1)),dim=1)
            self.dtype=str(z.dtype)
            if mode=='zero':return
            changed=view.clone()
            changed[self.i]=new
            value=changed.reshape_as(z)
            return (value,)+out[1:] if isinstance(out,tuple) else value
        net.blocks[15].register_forward_hook(hook)
    def reset(self,n):
        self.n=[0]*n
        self.effect=torch.full((self.reps,n-1,3),torch.nan,device='cuda')
        self.ctrl=torch.full((self.reps,n-1),torch.nan,device='cuda')
        self.scale=torch.full((self.reps,n-1,2),torch.nan,device='cuda')
    def seal(self,row,y,rgb):
        assert set(self.n[1:])=={24}
        effects=self.effect.cpu().numpy()*100
        scale=self.scale.cpu().numpy()
        assert np.isfinite(effects).all()
        raw=(((rgb[0].permute(1,2,3,0).clamp(-1,1)+1)*127.5).to(torch.uint8)).cpu().numpy()[...,::-1].copy()
        code=sha(y.half().contiguous().cpu().numpy().tobytes())
        match=code==str(np.load(K/(key(row)+'.npz'))['latent_hash'])
        if mode=='zero':assert match,(key(row),code)
        stem=dest/str(row['episode_index'])
        np.savez(stem.with_suffix('.npz'),cm=effects,ctrl=self.ctrl.cpu().numpy()*100,norm=scale,hash=code,same=match,rgb_hash=sha(raw.tobytes()),dtype=self.dtype)
        np.save(stem.with_suffix('.npy'),raw)
        video_write(stem.with_suffix('.mp4'),raw,14)
        print('EDIT_OK',mode,key(row),len(raw),self.dtype,'cm',effects.mean((0,1)),'norm',scale.mean((0,1)),'same',match,'s',round(time.monotonic()-self.start,2),'MiB',torch.cuda.max_memory_reserved()//1048576,flush=True)
def run(split,selected,decode):
    global proj
    launch=json.loads((B/'launch.json').read_text())
    args=launch['args'][3:].copy()
    assert launch['group']=='B' and launch['step']==4000 and args[args.index('--seed')+1]=='42'
    pool=rows(split)
    def put(opt,v):args[args.index('--'+opt)+1]=str(v)
    put('sample_dir',dest/'run')
    put('dataset_metadata_path',D/('metadata_'+split+'.jsonl'));put('sample_num_videos',len(pool))
    if split=='train':args+=['--appearance_train_pairs']
    args+=['--benchmark_no_save']
    sys.argv=['sample']+args
    torch.set_num_threads(1)
    proj=torch.linalg.qr(torch.randn((1152,32),generator=torch.Generator().manual_seed(133)))[0].cuda()
    orig=sample.build_denoiser
    ctx={}
    def loader(dataset,**kwargs):
        assert [key(r) for r in dataset.episodes]==[key(r) for r in pool]
        for i,r in enumerate(pool):
            if r['episode_index'] in selected:
                ctx['idx']=i
                yield torch.utils.data.default_collate([dataset[i]])
    def build(*a,**kw):
        model=orig(*a,**kw)
        generate=model.generate_eval_latents_streaming
        def capture(z,cond,**opts):
            i=ctx['idx'];r=pool[i]
            if not 'tap' in ctx:ctx['tap']=Tap(model.net)
            tap=ctx['tap'];tap.start=time.monotonic()
            for j in range(ctx.get('prev',-1)+1,i):
                torch.randn(1,z.shape[1],count(pool[j]),*z.shape[-2:],device=z.device,dtype=z.dtype)
            ctx['prev']=i
            assert z.shape[2]==count(r)
            tap.reset(count(r))
            if not decode:opts['stream_decoder']=None
            res=generate(z,cond,**opts)
            y,rgb=res if decode else (res,None)
            tap.seal(r,y,rgb)
            return y,rgb
        model.generate_eval_latents_streaming=capture
        return model
    sample.build_denoiser=build
    sample.DataLoader=loader
    sample.main()

    assert all((dest/(str(k)+'.mp4')).is_file() for k in selected)
if __name__=='__main__':
    sub=ids[:1] if phase=='pilot' else ids[1:] if phase=='rest' else ids
    if len(sys.argv)>3:sub=list(map(int,sys.argv[3:]))
    sub=[i for i in sub if not (dest/(str(i)+'.mp4')).exists()]
    if sub:run('test',sub,True)

