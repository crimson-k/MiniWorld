"""Trajectory-level summaries. Evaluation only; the model and layer choices are fixed first."""
from probe_b_score import *
def build(mode):
    a=np.load(J/(mode+'_predictions.npz'))
    trans=int(a['pick']);rotpick=int(a['devscores'][:49,1].argmin())
    assert np.array_equal(a['labels'],np.asarray(labels))
    chosen=[trans,rotpick,49+trans%7,49+rotpick%7,56,57]
    lut={key(r):r for r in sets['test']}
    pos=[];ori=[];items=[];pairs=[];calp=[];calr=[]
    for j,name in enumerate(a['keys']):
        r=lut[name]
        if not r['source_episode_index']>=920000:continue
        if not (J/'observed'/(name+'.npz')).exists():continue
        b,g,z,good,ok,hit,d,rb,dr=cal(r)
        with np.load(J/'observed'/(name+'.npz'))as w:rg=w['refrot'][4::4]
        vis=angle(rg,dr); deg=angle(rb,dr)
        can=ok&(vis<15)&(deg>=40)
        can&=(np.r_[False,can[:-1]]|np.r_[can[1:],False])
        calp+=list(norm(g-z)[ok]*100);calr+=list(vis[ok])
        pr=a['pred'][:,a['groups']==j]
        xyz=pr[:,:,:3]; rr=np.stack([rot(u) for u in pr])
        e=norm(xyz-z[None])*100;eb=norm(xyz-b[None])*100
        de=angle(rr,dr[None]);deb=angle(rr,rb[None])
        q={'id':int(r['source_episode_index']),'task':r['task'],'n':len(z),'frames':np.arange(4,4*len(z)+1,4).tolist(),'position':np.flatnonzero(hit).tolist(),'rotation':np.flatnonzero(can).tolist()}
        def stats(mask,errors,other,gap,store):
            if not mask.any():return
            t=errors[:,mask];v=other[:,mask]
            ds=np.stack([t.mean(1),v.mean(1),(t<v).mean(1),np.full(len(t),gap[mask].mean()),(t<gap[mask]*.5).mean(1)],1)
            store.append(ds)
            return ds.round(4).tolist()
        q['pstat']=stats(hit,e,eb,norm(b-z)*100,pos)
        q['rstat']=stats(can,de,deb,deg,ori)
        q['delta']=np.stack([z,b,g,xyz[trans],xyz[56],xyz[57]]).astype(float).round(5).tolist()
        q['GTrot']=angle(dr,np.eye(3)[None]).round(2).tolist()
        q['rotErr']=np.stack([deg,vis,de[rotpick],de[56],de[57]]).round(2).tolist()
        if q['id']==920190:
            axis=np.array([0.,.8,-.6])
            u=np.stack([dr,rb,rg,*rr])@axis
            i=(np.arange(len(z))*4+4>=88)&(np.arange(len(z))*4+4<=128)
            q['hammer']=u[:,:,0].round(4).tolist()
            print('hammer tip horizontal projection 88:128',[(i0,(u[k,i,0]<0).sum(),u[k,i,0].mean().round(3))for k,i0 in enumerate(['GT','B','GT_video']+labels)if k in [0,1,2,3+rotpick,3+trans,59,60]])
        items.append(q)
    result=dict(samples=items,keys=labels,trans=trans,rot=rotpick,chosen=chosen,dev=a['devscores'].tolist(),mode=mode,n=len(items),calp=float(np.median(calp)),calr=float(np.median(calr)))
    for kind,results,pk in [('position',pos,trans),('rotation',ori,rotpick)]:
        if not results:continue
        avg=np.mean(results,0)
        print(kind,len(results),'trajectories',[(labels[k],avg[k].round(3).tolist())for k in [pk,49+pk%7,56,57]])
        result[kind]=avg.round(5).tolist()
    print('calibration',len(items),result['calp'],result['calr'])
    (J/(mode+'_motion.json')).write_text(json.dumps(result,allow_nan=False))
if __name__=='__main__':build(sys.argv[1])

