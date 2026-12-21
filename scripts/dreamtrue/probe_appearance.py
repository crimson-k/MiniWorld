import sys,os,json,subprocess as sp,time,hashlib
from pathlib import Path
root=Path(os.environ["out"])/"4000step/C"
base=Path(os.environ["trial"])
args=json.loads((root/"launch.json").read_text())["args"]
def run(name,episodes,mode=None,ck=None):
    dest=base/name
    dest.mkdir(exist_ok=True)
    a=args.copy()
    a[a.index("--sample_dir")+1]=str(dest)
    if ck:
        a[a.index("--checkpoint")+1]=str(ck)
    a+=["--robotwin_work_queue","--episode_subset",*map(str,episodes)]
    if mode:a+=["--memory_probe",mode]
    print(time.ctime(),name,'starting',flush=True)
    (dest/'launch.json').write_text(json.dumps(a))
    with (dest/"inference.log").open("a") as log:
        sp.run([sys.executable,os.environ["dc"]+"/measure.py",*a],stdout=log,stderr=sp.STDOUT,check=True,env=dict(os.environ,PROBE_STATS=str(dest/"memory.json")))
    m=json.loads((dest/"memory.json").read_text())
    print(time.ctime(),name,m,flush=True)
    assert m["exit"]==0 and min(m["min_free_MiB"])>2000
    for i in episodes:assert len(list((dest/'pred').glob('*/episode%d.mp4'%i)))==1
if __name__=="__main__":
    probe=[920245]
    run("verify",probe)
    def digest(d):return hashlib.sha256((d/'pred/dump_bin_bigbin/episode920245.mp4').read_bytes()).hexdigest()
    assert digest(base/"verify")==digest(root/'inference')
    print("matched C serial",flush=True)
    for m in ["off","anchor","exclude_arm"]:
        run(m,probe,m)
        run(m,[920143,920297],m)

