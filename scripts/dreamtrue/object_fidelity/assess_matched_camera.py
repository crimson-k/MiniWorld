"""Offline round-trip characterization on development clips only.
No model rollout. No video retained. Never expose controls to production readers.
All comparisons are against the original GT stream with its original decoded length.
"""
from pathlib import Path as P
import os,sys,time,tempfile,json,hashlib,subprocess as sp
import numpy as np
import cv2
import torch
from decord import VideoReader,cpu
from miniworld.vae.codec import load_wan22_vae,StreamingVAEDecoder,vae_encode
from score_memento import extract,network
from score_paired_subject import SETTINGS,metrics
from material_windows import p,cases
from rgb_io import key,rows,length,read_video,D,sha,O
from eval_rgb import write

def stream(vae,rgb):
    x=torch.from_numpy(rgb).cuda().float().div_(255).mul_(2).sub_(1)
    v=x.permute(3,0,1,2).contiguous()[None]
    with torch.autocast('cuda',torch.bfloat16):
        clean=vae_encode(vae,v[:,:,:1].contiguous())
        seq=vae_encode(vae,v.contiguous())
        assert seq.shape[2]==(len(rgb)-1)//4+1
        first_only_error=float((clean-seq[:,:,:1]).abs().max())
        seq[:,:,:1]=clean
        def decode(z):
            session=StreamingVAEDecoder(vae)
            session.begin()
            try:
                decoded=torch.cat([session.step(piece)for piece in z.split(2,dim=2)],dim=2)
            finally:
                session.end()
            return ((decoded[0].permute(1,2,3,0).clamp(-1,1)+1.)*127.5).to(torch.uint8).cpu().numpy()
        out=decode(seq)
        return out,clean,first_only_error

def roundtrip(dest,bgr):
    write(dest,bgr,0)
    return read_video(dest,range(len(bgr)))

def quality(tst,gt):
    ps=float(np.mean([cv2.PSNR(a,b)for a,b in zip(tst,gt)]))
    err=tst.astype('f')-gt.astype('f')
    return dict(psnr=ps,mae=float(np.abs(err).mean()),bias=float(err.mean()),f0_psnr=float(cv2.PSNR(tst[0],gt[0])),f0_bias=float(err[0].mean()))

@torch.inference_mode()
def main():
    mode=sys.argv[1]
    assert mode in ('probe','run')
    torch.set_num_threads(2);cv2.setNumThreads(1)
    torch.backends.cuda.matmul.allow_tf32=False
    torch.backends.cudnn.allow_tf32=False
    torch.backends.cudnn.benchmark=False
    reports=p/'subject_dev4000'/'codec_diagnostic'
    reports.mkdir(exist_ok=True)
    manifest=json.loads((p/'subject_dev4000'/'development_firstround.json').read_text())
    args=json.loads((O/'4000step'/'C'/'launch.json').read_text())['args']
    checkpoint=args[args.index('--vae_checkpoint')+1]
    assert args[args.index('--history_len')+1]=='1'and args[args.index('--resize_w')+1]=='320'and args[args.index('--resize_h')+1]=='240'
    featroot=O/'paired_subject'/'features'/hashlib.sha256(json.dumps(SETTINGS,sort_keys=True).encode()).hexdigest()[:16]
    gtrows={(z['task'],z['episode']):z for z in manifest if z['tag']=='GT'}
    ccrows={(z['task'],z['episode']):z for z in manifest if z['tag']=='C'}
    clips=sorted([r for r in rows('dev')if (r['task'],r['source_episode_index'])in gtrows],key=length,reverse=True)
    assert len(clips)==8 and all(r['split']=='train'for r in clips)
    clock=time.monotonic()
    back=network(os.environ['dino_code'],P(os.environ['diroot'])/'model.safetensors')
    vae=load_wan22_vae(dict(vae_checkpoint=checkpoint))
    for r in clips[:1]if mode=='probe'else clips:
        save=reports/(key(r)+'.json')
        if save.exists():
            assert json.loads(save.read_text())['checker']==sha(P(__file__))
            continue
        n=length(r)
        gt,cc=[z[r['task'],r['source_episode_index']]for z in (gtrows,ccrows)]
        gtfile=D/r['video']
        assert sha(gtfile)==gt['sha256']
        ref=read_video(gtfile,range(n))
        reference_location=featroot/(gt['sha256']+'_'+str(n)+'.npz')
        with np.load(reference_location)as a:truth=torch.from_numpy(a['features'])
        src=np.ascontiguousarray(VideoReader(str(gtfile),ctx=cpu(0),num_threads=1,width=320,height=240).get_batch(list(range(n))).asnumpy())
        raw=P(os.environ['scene'])/'native_dev_4000'/'raw'/(key(r)+'.npz')
        with np.load(raw)as y:
            c=y['bgr']
            z=y['latent']
        dev=read_video(P(cc['source']),range(n))
        summary=dict(name=key(r),task=r['task'],episode=r['source_episode_index'],frames=n,source=gt['sha256'],
             checker=sha(P(__file__)),stats={},semantic={})
        with tempfile.TemporaryDirectory(dir=os.environ['mc'],prefix='codec_check_')as tmp:
            d=P(tmp)
            recompressed=roundtrip(d/'gt.mp4',ref)
            same=roundtrip(d/'prediction.mp4',c)
            assert np.array_equal(same,dev)
            decoded,first,delta=stream(vae,src)
            summary['whole_vs_first_only_latent']=delta
            compare=decoded[:1,:,:,::-1].copy()
            summary['first_latent_maxerr']=float(np.abs(z[:,:,:1].astype('f')-first.half().float().cpu().numpy()).max())
            summary['first_rgb_maxerr']=int(np.max(np.abs(compare.astype('i')-c[:1].astype('i'))))
            summary['C_reencoded_equal']=np.array_equal(same,dev)
            decoded=decoded[:,:,:,::-1].copy()
            yuv=roundtrip(d/'vae.mp4',decoded)
            values={'decord':np.ascontiguousarray(src[:,:,:,::-1]),'codec':recompressed,'vae':decoded,'vae_codec':yuv,
                    'C_precodec':c,'C':dev}
            for k,tst in values.items():
                summary['stats'][k]=quality(tst,ref)
                if np.array_equal(tst,ref):ft=truth
                elif k=='C':
                    with np.load(featroot/(cc['sha256']+'_'+str(n)+'.npz')) as f:ft=torch.from_numpy(f['features'])
                else:
                    ft=extract(back,tst[:,:,:,::-1].copy(),64)
                v=metrics(ft,truth)
                v['f0_gt']=float(torch.nn.functional.cosine_similarity(ft[0].double(),truth[0].double(),dim=0))
                summary['semantic'][k]=v
        save.write_text(json.dumps(summary,indent=2))
        print(key(r),n,round(time.monotonic()-clock,1),summary['first_latent_maxerr'],summary['first_rgb_maxerr'],round(torch.cuda.max_memory_reserved()/2**20),flush=True)
    data=[json.loads((reports/(key(r)+'.json')).read_text())for r in clips if (reports/(key(r)+'.json')).exists()]
    print('clips',len(data))
    if mode=='run':assert len(data)==8
    for k in data[0]['semantic']:
        avg=lambda collection,name:np.mean([row[collection][k][name]for row in data])
        print(k,np.round([avg('semantic',m)for m in ['subject_consistency','same_frame','adjacent','f0_gt']]+[avg('stats',m)for m in ['psnr','mae','bias','f0_psnr']],7))
if __name__=='__main__':main()
