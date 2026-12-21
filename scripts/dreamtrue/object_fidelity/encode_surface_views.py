"""Ask Cosmos about one object view, then compare the text-conditioned state at the
viewpoint query, and the image tokens of the predicted foreground. Filenames never
enter any question. No pose from the simulator is used for retrieval or selection.
"""
from rank_surface_views import modelroot,SurfaceReader,torch,Image
from material_windows import *
question="""Inspect the brightly lit object. The dim parts are a robot gripper or the background. What view of the target object do you see? Consider which physical surface is visible and how the object is tilted.
A: Mostly top or a face seen straight on, looking into an opening or at a printed surface.
B: Looking diagonally from above with a roughly equal view of the top and side.
C: Side view, a vertically facing opening or a very narrow face.
D: Mostly underside, edge-on, or back.
X: Cannot see the target, blocked or almost completely out of the image.
Only answer with A, B, C, D, or X."""
def resize(frame,sig):
    occ=sig[:,:,3].astype('f')/255.;whole=sig[:,:,4].astype('f')/255.
    m=np.maximum(whole,occ)
    keep=(m>.42).astype('uint8')
    x,y,w,h=cv2.boundingRect(keep)
    if w*h==0:x,y,w,h=0,0,128,128
    span=max(22,min(125,int(1.30*max(w,h))))
    x0=max(0,min(128-span,x+w//2-span//2))
    y0=max(0,min(128-span,y+h//2-span//2))
    def get(a):return cv2.resize(a[y0:y0+span,x0:x0+span],(336,336),interpolation=cv2.INTER_CUBIC)
    edge=cv2.GaussianBlur(cv2.dilate(occ,np.ones((3,3),np.uint8)),(5,5),1.)
    a=.11+.89*np.clip(get(edge),0,1)
    image=np.clip(a[:,:,None]*get(frame)+(1-a[:,:,None])*128,0,255).astype('uint8')
    return image,get(occ),float(occ.sum()/max(1.,m.sum())),float(occ.sum())
class PoseReader(SurfaceReader):
    @torch.inference_mode()
    def frame(self,photo,signal):
        frame,m,coverage,area=resize(photo,signal)
        image=Image.fromarray(cv2.cvtColor(frame,cv2.COLOR_BGR2RGB))
        messages=[{'role':'system','content':'You are an accurate visual analyst.'},
                  {'role':'user','content':[{'type':'image'}, {'type':'text','text':question}]}]
        text=self.processor.apply_chat_template(messages,tokenize=False,add_generation_prompt=True)+'Answer:'
        data=self.processor(text=[text],images=[image],return_tensors='pt').to('cuda')
        data['pixel_values']=data['pixel_values'].bfloat16()
        output=self.model(**data,use_cache=False,output_hidden_states=True,return_dict=True)
        mask=data.input_ids[0]==self.model.config.image_token_id
        assert int(mask.sum())==144
        area_mask=torch.from_numpy(cv2.resize(m,(12,12),interpolation=cv2.INTER_AREA)).cuda().clamp(0,1)
        # No resizing over time, every record is a single independently described image.
        prompt=[];visual=[]
        for layer in (0,7,15,23,28):
            f=output.hidden_states[layer][0].float()
            if layer:prompt.append(torch.nn.functional.normalize(f[-1],dim=0))
            patch=f[mask]
            if layer in (0,7):
                patch=torch.nn.functional.normalize(patch,dim=1).view(12,12,-1)
                for size in (1,3):
                    u=(patch*area_mask[:,:,None]).view(size,12//size,size,12//size,-1).sum((1,3))
                    visual.append(torch.nn.functional.normalize(u.flatten(),dim=0))
        logits=output.logits[0,-1].float()
        tok=lambda t:self.processor.tokenizer(t,add_special_tokens=False).input_ids[0]
        z=torch.stack([torch.logaddexp(logits[tok(c)],logits[tok(' '+c)])for c in 'ABCDX']).softmax(0)
        self.calls+=1
        return z,torch.stack(prompt),visual,coverage,area
    @torch.inference_mode()
    def compare(self,target,priors):
        view,t,v,coverage,area=target
        description=[z[0].cpu().numpy().tolist()for z in priors]+[view.cpu().numpy().tolist()]
        frames=torch.stack([z[1]for z in priors])
        prompt=(frames*t[None]).sum(-1)
        texture=torch.stack([torch.stack([(a*b).sum()for a,b in zip(v,z[2])])for z in priors])
        return dict(pose_probs=description,texture=texture.mean(1).tolist(),prompt=prompt.mean(1).tolist(),
                    summary=prompt.tolist(),appearance=texture.tolist(),coverage=[z[3]for z in priors]+[coverage],
                    area=[z[4] for z in priors]+[area])
def main():
    probe=sys.argv[1]=='probe'
    torch.set_num_threads(1);t=time.monotonic()
    model=PoseReader()
    print('loaded',round(time.monotonic()-t,1),flush=True)
    chosen=cases if not probe else {'move_playingcard_away__920125':[124],'dump_bin_bigbin__920234':[184]}
    data=dict(model=str(modelroot),code=sha(Path(__file__)),index=sha(Path('material_windows.py')),question=question,results=[])
    file=p/('cosmos_pose_codes'+('_probe' if probe else '')+'.json')
    saved={}
    for r,f,imgs,sig,rect in videos(chosen):
        assert len(imgs)==f//4+1
        idx=choose_frames(imgs)
        for j in idx+[f//4]:
            assert j<=f//4
            uid=key(r),j
            if uid not in saved:saved[uid]=model.frame(imgs[j],sig[j])
        result=model.compare(saved[key(r),f//4],[saved[key(r),j]for j in idx])
        result.update(episode=key(r),query=f,frames=[4*j for j in idx])
        data['results'].append(result)
        print('query',key(r),f,round(time.monotonic()-t,1),np.round(result['pose_probs'][-1],2),np.round(result['prompt'],4),np.round(result['texture'],3),flush=True)
        file.write_text(json.dumps(data,indent=2))
    assert len(data['results'])==(2 if probe else 24)
    print('calls',model.calls,'seconds',round(time.monotonic()-t,2),'gpu_MiB',torch.cuda.max_memory_allocated()//2**20)
if __name__=='__main__':main()
