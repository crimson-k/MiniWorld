"""Compare pose-based retrieval with recent-frame and sharpness-only searches.
The evaluator receives predicted results before the trajectory's labels are loaded.
"""
from material_windows import *
from restore_visible_texture import enhance
from measure_objects import region
from transfer_material_features import mixture

def main():
    probe=sys.argv[1]=='probe'
    suffix='_probe'if probe else ''
    tmp=p/('cosmos_patch_transfer'+suffix)
    load=lambda f:{(a['episode'],a['query']):a for a in json.load(open(p/f))['results']}
    direct=load('cosmos_surface_views.json')
    records=load('cosmos_pose_codes.json')
    assert set(direct)==set(records) and len(records)==24
    bank=np.load(p/"cosmos_material_features.npz")
    pictures={};details=[];t=time.monotonic();changed={}
    chosen=cases if not probe else {'move_playingcard_away__920125':[124],'dump_bin_bigbin__920234':[184]}
    for row,frame,raw,signal,rect in videos(chosen):
        i=frame//4;ep=key(row)
        img,choice,config=enhance(direct[ep,frame],records[ep,frame],raw,signal)
        stem=ep+'__'+str(frame)
        idx=bank[stem+'_frames']//4
        assert list(4*idx)==records[ep,frame]['frames']
        img.update(mixture(raw,signal,idx,records[ep,frame],bank[stem+'_similarities'].astype('f'),bank[stem+'_zoom'],img))
        for name,v in img.items():changed[name]=changed.get(name,0)+int(np.any(v!=img['ML']))
        x,y=rect[-1]
        # Offline scoring only. Never transport ground truth pixels.
        with np.load(Path(os.environ['scene'])/'gt'/(ep+'.npz'))as f:label=f['x'][i,y:y+128,x:x+128]
        mask=label[:,:,7]
        fn=region(label[:,:,:3],mask,label[:,:,8],label[:,:,3])
        score={k:fn(v)for k,v in img.items()if k not in ('selected','mask','memory_source')}if fn else {}
        image=dict(GT=label[:,:,:3],**img)
        pictures[ep+'_'+str(frame)]=np.stack(list(image.values()))
        delta=np.abs(img['view'].astype('f')-img['ML'].astype('f')).mean(2)
        chosen=delta[delta>=1]
        details.append(dict(uid=ep,task=row['task'],ep=row['source_episode_index'],frame=frame,columns=list(image),choice=choice,config=config,
            score=score,change_pixels=int(len(chosen)),mean_changed=float(chosen.mean() if len(chosen) else 0),
            delta_max=int(delta.max()),coverage=int(np.count_nonzero(mask))))
    assert len(details)==(2 if probe else 24)
    for k in ['C','MR','ML','latest','best','question','code','view','neutral','dense','strong','material']:
        v=np.nanmean([s['score'][k]for s in details if k in s['score']],0)
        used=sum(int(q['choice'][k]['active'])for q in details) if k in details[0]['choice']else changed[k]
        print(k,used,'views',np.round(v,5),flush=True)
    np.savez_compressed(tmp.with_suffix('.npz'),**pictures)
    meta=dict(used='Cosmos-Reason1-7B',tag='dev only / before encoding',code=sha(Path('transfer_material_features.py')),rows=details)
    tmp.with_suffix('.json').write_text(json.dumps(meta,indent=2))
    print('finished',len(details),round(time.monotonic()-t,2))
if __name__=='__main__':main()
