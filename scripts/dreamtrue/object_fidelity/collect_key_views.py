"""Continuous causal VLM retrieval for the 8 previously inspected development trajectories.
No task text, identity, future frame, simulated object state or unseen reference is permitted.
Every key is a single visible frame. Selected candidates always precede the current query.
"""
import os,sys,time,json
import numpy as np,cv2,torch
from pathlib import Path as P
import torch.nn.functional as F
from PIL import Image
from rgb_io import key,D,rows,robot,length,read_video,sha
from carry_surface import edge_reader,patches,read_net,load_model,read,native,tensor
from material_windows import cases,compose
from encode_surface_views import PoseReader,question,resize
from collect_material_features import zoom
from rank_surface_views import criteria,modelroot
home=P(os.environ['mc'])/'continuous_views_l4'
def selection():
    entries=[r for r in rows('dev') if r['task']+'__'+str(r['source_episode_index'])in cases]
    assert len(entries)==8 and all(r['split']=='train'for r in entries)
    return sorted(entries,key=length,reverse=True)
def earlier(f):
    assert f>=12
    # At the 4-frame phase use exactly the same four chronological candidates as the sparse experiment.
    a=[0,4*round(.42*f/4),4*round(.74*f/4),f-8]
    if a!=sorted(set(a)):a=[0,round((f-8)/3),round((f-8)*2/3),f-8]
    assert len(set(a))==4 and 0<=min(a) and max(a)<f
    return a
def file(r):return home/(key(r)+'.npz')
def all_inputs(r):
    source=native('dev','4000')/(key(r)+'.npz')
    with np.load(source)as f:
        gen=f['bgr']
    assert len(gen)==length(r)
    return gen,read_video(D/r['video'],[0]),robot(r,range(len(gen)))
def windows(frames,first,robot,models):
    cur=tensor(frames);first=tensor(first);arm=tensor(robot)
    net,info,detector,edge=models
    mr=read(net,cur,first,arm,['all'],info['offsets'])['all']
    sig=[];bbox=[]
    for ix,q,boxes,signals in patches(first,cur,arm,mr,detector,edge,1,0):
        sig.append(signals[:len(ix),:12].clamp(0,1).mul(255.).round().byte())
        bbox.append(boxes[:len(ix)])
    return (torch.cat(sig).permute(0,2,3,1).cpu().numpy(),torch.cat(bbox).cpu().numpy(),
        mr.mul(255).round().clamp(0,255).byte().permute(0,2,3,1).cpu().numpy())
class ViewReader(PoseReader):
    def batch(self,imgs,prompt,system,codes):
        assert len(imgs)<=8
        pix=[Image.fromarray(cv2.cvtColor(a,cv2.COLOR_BGR2RGB))for a in imgs]
        messages=[{'role':'system','content':system},{'role':'user','content':[{'type':'image'},{'type':'text','text':prompt}]}]
        text=self.processor.apply_chat_template(messages,tokenize=False,add_generation_prompt=True)+'Answer:'
        data=self.processor(text=[text]*len(pix),images=pix,return_tensors='pt').to('cuda')
        data['pixel_values']=data['pixel_values'].bfloat16()
        assert (data.input_ids.shape[0]==len(imgs))
        out=self.model(**data,use_cache=False,output_hidden_states=codes,return_dict=True)
        y=out.logits[:,-1].float()
        def tok(t):return self.processor.tokenizer(t,add_special_tokens=False).input_ids[0]
        z=torch.stack([torch.logaddexp(y[:,tok(c)],y[:,tok(' '+c)])for c in 'ABCDX'],1).softmax(1)
        self.calls+=len(imgs)
        return z,out.hidden_states,data.input_ids==self.model.config.image_token_id
    def query_frames(self,sig,raw,idx,targets):
        coded=[];unit=[];boxes=[];checks=[]
        N=len(sig)
        for start in range(0,N,8):
            block=range(start,min(N,start+8));prepared=[resize(raw[j],sig[j])for j in block]
            pr,hidden,mask=self.batch([a[0]for a in prepared],question,'You are an accurate visual analyst.',True)
            assert (mask.sum(1)==144).all()
            for i,j in enumerate(block):
                _,fg,coverage,area=prepared[i]
                boxes.append(zoom(raw[j],sig[j])[1])
                area_mask=torch.from_numpy(cv2.resize(fg,(12,12),interpolation=cv2.INTER_AREA)).cuda().clamp(0,1)
                prompt=[];vis=[];tokens=[]
                for layer in (0,7,15,23,28):
                    h=hidden[layer][i].float()
                    if layer:prompt.append(F.normalize(h[-1],dim=0))
                    if layer not in (0,7):continue
                    patch=F.normalize(h[mask[i]],dim=1)
                    tokens.append(patch.bfloat16())
                    for size in (1,3):
                        cell=patch.view(12,12,-1)*area_mask[:,:,None]
                        desc=cell.view(size,12//size,size,12//size,-1).sum((1,3))
                        vis.append(F.normalize(desc.flatten(),dim=0))
                coded.append((pr[i],torch.stack(prompt),vis,coverage,area))
                unit.append(torch.stack(tokens))
            del hidden
        unit=torch.stack(unit)
        assert (idx<targets[:,None]).all()
        cross=[];records=[]
        for f,sel in zip(targets,idx):
            r=self.compare(coded[f],[coded[j] for j in sel])
            records.append(r)
            v=unit[sel].transpose(-1,-2)
            val=unit[f][None]@v
            assert val.shape==(4,2,144,144)
            cross.append(val.transpose(0,1).half().cpu().numpy())
        pair=[]
        for i in range(0,len(idx),2):
            thumbs=[compose(raw,sig[:,:,:,3],[j,f],['OLD','NOW'])
                for f,k in zip(targets[i:i+2],idx[i:i+2]) for j in k]
            prob=self.batch(thumbs,criteria,'You are a precise visual inspector. Select one option. Use only the pictured target object.',False)[0]
            pair.append(prob.reshape(-1,4,5).cpu().numpy())
            if i%80==0:print('pair',i,N,round(time.monotonic()-self.start,2),flush=True)
        return dict(boxes=np.stack(boxes),matches=np.stack(cross),descriptors=json.dumps(records),pair=np.concatenate(pair))
    def query(self,sig,raw):
        times=np.arange(12,len(sig),4)
        ids=np.array([earlier(f)for f in times])
        sel=np.unique(np.r_[times,ids.flatten()])
        target=np.searchsorted(sel,times)
        rank=np.searchsorted(sel,ids)
        out=self.query_frames(sig[sel],raw[sel],rank,target)
        assert np.array_equal(sel[rank],ids)
        # Refresh the orientation and directional memory every 4 original frames.
        # In between, update only the geometric correspondence using the current prediction.
        out['indices']=ids
        out['boxes']=np.asarray([zoom(r,m)[1]for r,m in zip(raw,sig)])
        out['keys']=times
        return out
@torch.inference_mode()
def main():
    mode=sys.argv[1]
    # Keep peak limits and output shape identical in the longest-clip pilot and subsequent clips.
    home.mkdir(exist_ok=True)
    torch.set_num_threads(1)
    t=time.monotonic()
    models=(*load_model('short_s4'),read_net(),edge_reader())
    reader=ViewReader();reader.start=t
    print('model',modelroot,round(time.monotonic()-t,2),flush=True)
    sel=selection()
    if mode=='probe':sel=sel[1:2]
    elif mode=='run':sel=sel[1:]
    else:raise ValueError(mode)
    for row in sel:
        dest=file(row)
        if dest.exists():continue
        frames,first,arm=all_inputs(row)
        s,rect,whole=windows(frames,first,arm,models)
        raw=s[:,:,:,:3].copy()
        x,y=rect[0]
        raw[0]=first[0,y:y+128,x:x+128]
        if mode=='probe':
            # The prefix must be invariant to the presence of later pictures.
            partial=windows(frames[:61],first,arm[:61],models)
            for a,b in zip(partial,(s,rect,whole)):
                print('causal prefix max delta',np.abs(a.astype(float)-b[:61]).max())
                assert np.array_equal(a,b[:61])
        code=reader.query(s,raw)
        assert len(code['indices'])==len(range(12,len(frames),4))
        with dest.with_suffix('.writing').open('wb')as f:
            np.savez(f,signal=s,rect=rect,first=raw[0],whole=whole,script=sha(P(__file__)),**code)
        dest.with_suffix('.writing').rename(dest)
        print('captured',key(row),len(frames),reader.calls,round(time.monotonic()-t,1),'peak',torch.cuda.max_memory_reserved()//2**20,flush=True)
if __name__=='__main__':main()
