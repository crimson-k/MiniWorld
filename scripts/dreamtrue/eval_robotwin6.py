"""Evaluate one command-only MiniWorld run on the 120 held-out RoboTwin episodes."""
import csv, fcntl, hashlib, json, math, os, shutil, subprocess, sys, time
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
from evaluation.final_video import strict_rgb_frames, json_safe

group, gpu, step = sys.argv[1:]
run = Path(os.environ[group])
output = Path(os.environ["out"])/f"{step}step"/group
output.mkdir(parents=True, exist_ok=True)
cfg = json.loads((run/"launch.json").read_text())
dataset = Path(cfg["dataset"])
stat = dataset/"stat.json"
test = dataset/"metadata_test.jsonl"
rows = list(map(json.loads, test.read_text().splitlines()))
env = dict(os.environ, CUDA_VISIBLE_DEVICES=gpu, CUDA_DEVICE_ORDER="PCI_BUS_ID",
           PYTHONUNBUFFERED="1", PYTORCH_CUDA_ALLOC_CONF="expandable_segments:True")
python = sys.executable
measure = Path(os.environ["dc"])/"measure.py"


def status(value):
    (output/"status.txt").write_text(value+"\n")
    print(time.strftime("%FT%T%z"), value, flush=True)


def save(name, obj):
    p = output/name
    tmp = p.with_suffix(".tmp")
    tmp.write_text(json.dumps(json_safe(obj), indent=2)+"\n")
    tmp.replace(p)


def wait_checkpoint():
    status("waiting_for_checkpoint")
    pattern = f"epoch_*_step_{int(step):08d}.pt"
    while True:
        found = list(run.glob(pattern))
        if found:
            # Training renames a finished .pt.partial to .pt before logging.
            if len(found)!=1 or found[0].stat().st_size < 10**9:
                raise ValueError(found)
            return found[0]
        if (run/"status.txt").read_text().startswith("training failed"):
            raise RuntimeError("Training failed before checkpoint")
        time.sleep(5)


def sample_args(ck, dest, manifest, count):
    args = [python,"-m","miniworld.sample","--dataset","robotwin","--data_root",dataset,
            "--dataset_metadata_path",manifest,"--action_stat_path",stat,
            "--vae_checkpoint",vae,"--checkpoint",ck,"--sample_dir",dest,
            "--wm_model","0.5B","--resize_h","240","--resize_w","320","--df_chunk_size","2",
            "--df_ardiff_step","6","--num_sampling_steps","24","--cfg_scale","1.0",
            "--history_len","1","--stream_inflight_chunks","4","--stream_max_cache_chunks","12",
            "--stream_sink_size","1","--seed","42","--save_fps","30","--sample_num_videos",str(count)]
    if group=="D":
        args.extend(["--surface_dir",cfg["surface_dir"]])
    if group in ("B","C","D"):
        args.extend(["--dreamtrue_frames",cfg["args"][cfg["args"].index("--dreamtrue_frames")+1]])
    return list(map(str,args))


def score_one(root, row):
    task, episode = row["task"], row["source_episode_index"]
    n = row["raw_length"]
    frames = n - (n-1)%4
    generated = root/"pred"/task/f"episode{episode}.mp4"
    gt = (x for i,x in enumerate(strict_rgb_frames(dataset/row["video"],n,30,(320,240))) if i < frames)
    pred = strict_rgb_frames(generated,frames,30,(320,240))
    values = []
    for a,b in zip(gt,pred,strict=True):
        mse = np.square(a.astype(np.float32)-b.astype(np.float32)).mean(dtype=np.float64)
        values.append(math.inf if mse==0 else 10*math.log10(255**2/mse))
    assert len(values)==frames
    return task, episode, frames, sum(values)/frames


def capacity():
    ram = next(int(x.split()[1])//1024 for x in Path("/proc/meminfo").read_text().splitlines() if x.startswith("MemAvailable:"))
    shm = shutil.disk_usage("/dev/shm").free//2**20
    vram = int(subprocess.check_output(["nvidia-smi","-i",gpu,"--query-gpu=memory.free","--format=csv,noheader,nounits"]))
    return ram, shm, vram


def probe(ck):
    # Exercise the longest episode with the same model, resolution and output codec.
    row = max(rows,key=lambda r:r["raw_length"])
    while True:
        ram,shm,vram = capacity()
        if ram < 16000 or shm < 1500 or vram < 34000:
            status("waiting_for_resources")
            time.sleep(60)
            continue
        status("memory_probe")
        with TemporaryDirectory(dir=output) as temp:
            p = Path(temp)
            one = p/"test.jsonl"
            one.write_text(json.dumps(row)+"\n")
            report = output/"memory_probe.json"
            with (output/"probe.log").open("a") as log:
                rc = subprocess.call([python,measure,*sample_args(ck,p,one,1)],
                    env=dict(env,PROBE_STATS=str(report)),stdout=log,stderr=subprocess.STDOUT)
            if rc:
                if 'out of memory' in (output/"probe.log").read_text().lower()[-3000:]:
                    status("waiting_for_resources")
                    time.sleep(120)
                    continue
                raise RuntimeError("Inference probe failed, see probe.log")
            print("Probe video",score_one(p,row),flush=True)
            peak = json.loads(report.read_text())
            print(peak,flush=True)
        if min(peak["min_free_MiB"])>1500 and all(a>b for a,b in zip(capacity(),peak["peak_delta_MiB"])):
            return
        status("waiting_for_resources")
        time.sleep(60)


def main():
    assert len(rows)==len({(r["task"],r["source_episode_index"]) for r in rows})==120
    assert set(Counter(r["task"] for r in rows).values())=={20}
    assert all(r["split"]=="test" and r["action_type"]=="robotwin_joint_commands_v2" for r in rows)
    assert not {r["pair"] for r in rows}.intersection(json.loads(s)["pair"] for s in (dataset/"metadata_train.jsonl").read_text().splitlines())
    assert hashlib.sha256(stat.read_bytes()).hexdigest()==cfg["action_digest"]
    assert cfg["mode"]==dict(A="commands", B="full_pretrained", C="memento_pretrained",D="surface_pretrained")[group]
    assert vae.is_file() and measure.is_file() and shutil.which("ffmpeg")
    ck = wait_checkpoint()
    dest = output/"inference"
    args = sample_args(ck,dest,test,len(rows))
    save("launch.json",dict(training_run=str(run),checkpoint=str(ck),step=int(step),group=group,
         dataset=str(dataset),metadata_sha256=hashlib.sha256(test.read_bytes()).hexdigest(),
         action_stat_sha256=cfg["action_digest"],heldout=len(rows),gpu=int(gpu),args=args))
    probe(ck)
    status("inference")
    with (output/"inference.log").open("a") as log:
        subprocess.run(args,env=env,stdout=log,stderr=subprocess.STDOUT,check=True)
    score_all(dest,ck)

def score_all(dest,ck):
    status("scoring")
    with ThreadPoolExecutor(max_workers=3) as pool:
        scores = list(pool.map(lambda row:score_one(dest,row),rows))
    tasks = sorted({s[0] for s in scores})
    by_task = {t:dict(mean_psnr_db=float(np.mean([s[3] for s in scores if s[0]==t]))) for t in tasks}
    with (output/"psnr_by_episode.csv").open("w") as f:
        w=csv.writer(f)
        w.writerow(["task","episode","aligned_frames","mean_psnr_db"])
        w.writerows(scores)
    with (output/"psnr_by_task.csv").open("w") as f:
        w=csv.writer(f)
        w.writerow(["task","mean_psnr_db"])
        w.writerows((t,by_task[t]["mean_psnr_db"]) for t in tasks)
    save("summary.json",dict(model="MiniWorld",group=group,step=int(step),checkpoint=str(ck),
         complete_episodes=len(scores),mean_psnr_db=float(np.mean([s[3] for s in scores])),by_task=by_task))
    status("completed")



def queue_inputs():
    record=json.loads((output/"launch.json").read_text())
    assert record["group"]==group and record["step"]==int(step) and record["training_run"]==str(run)
    assert hashlib.sha256(test.read_bytes()).hexdigest()==record["metadata_sha256"]
    assert hashlib.sha256(stat.read_bytes()).hexdigest()==cfg["action_digest"]==record["action_stat_sha256"]
    assert len(rows)==len({(r["task"],r["source_episode_index"]) for r in rows})==120
    root=output/"inference"
    expected=[root/"pred"/r["task"]/f'episode{r["source_episode_index"]}.mp4' for r in rows]
    args=record["args"]
    assert sample_args(record["checkpoint"],root,test,len(rows))==args
    return expected, args


def join_queue(assist=False):
    expected, args = queue_inputs()
    while True:
        if all(f.is_file() for f in expected):
            return
        if assist and (output/"status.txt").read_text().strip()!="inference":
            return
        # The workers share an immutable manifest and independent, locked episode outputs.
        logfile="inference.log" if not assist else f"assist_gpu{gpu}.log"
        with (output/logfile).open("a") as log:
            subprocess.run(args+["--robotwin_work_queue"],env=dict(env,MW_EVAL_MMAP="1"),
                           stdout=log,stderr=subprocess.STDOUT,check=True)
        if assist:
            return
        # Another worker may still own a final video. If it exits without publishing, retry.
        with (output/"inference"/".episode_locks").open("a+b") as locks:
            while True:
                retry=False
                for idx,f in enumerate(expected):
                    if f.exists():
                        continue
                    try:
                        fcntl.lockf(locks,fcntl.LOCK_EX|fcntl.LOCK_NB,1,idx)
                    except BlockingIOError:
                        continue
                    fcntl.lockf(locks,fcntl.LOCK_UN,1,idx)
                    if not f.exists():
                        retry=True
                        break
                if retry:
                    break
                if all(f.is_file() for f in expected):
                    return
                time.sleep(3)


def shared_main():
    expected,args=queue_inputs()
    status("inference")
    join_queue()
    assert all(f.stat().st_size>0 for f in expected)
    score_all(output/"inference",args[args.index("--checkpoint")+1])



def assist_after():
    other=output.parent/os.environ["MW_AFTER_GROUP"]
    print(time.ctime(),"waiting for",other,flush=True)
    while not (other/"summary.json").exists():
        if (other/"status.txt").read_text().strip()=="failed":
            raise RuntimeError(f"Dependency failed: {other}")
        time.sleep(10)
    expected,args=queue_inputs()
    def ready():
        # Never join a legacy serial writer that lacks the episode locks.
        return ((output/"inference"/".episode_locks").exists()
                and (output/"status.txt").read_text().strip()=="inference"
                and sum(not f.exists() for f in expected)>1)
    if not ready():
        return
    while ready():
        ram,shm,vram=capacity()
        if ram>=13500 and shm>=2500 and vram>=24000:
            break
        time.sleep(30)
    if not ready():
        return
    # Validate a complete rollout on this GPU and compare to the serial output.
    report=output/f"speed_exact{gpu}.log"
    if not report.exists():
        with TemporaryDirectory(dir=output) as tmp:
            root=Path(tmp)
            first=expected[0].relative_to(output/"inference")
            second=expected[1].relative_to(output/"inference")
            (root/first).parent.mkdir(parents=True,exist_ok=True)
            os.link(expected[0],root/first)
            probe_args=args.copy()
            probe_args[args.index("--sample_dir")+1]=tmp
            probe_args[args.index("--sample_num_videos")+1]="2"
            with report.open("x") as log:
                t=time.monotonic()
                subprocess.run([python,measure,*probe_args,"--robotwin_work_queue"],
                               env=dict(env,MW_EVAL_MMAP="1"),stdout=log,stderr=subprocess.STDOUT,check=True)
                digest=lambda f:hashlib.sha256(f.read_bytes()).hexdigest()
                print(time.monotonic()-t,digest(root/second),digest(expected[1]),file=log)
    lines=report.read_text().splitlines()
    _,got,ref=lines[-1].split()
    stats=json.loads(lines[-2])
    assert stats["gpu"]==[int(gpu)] and stats["exit"]==0 and got==ref and len(got)==64
    if min(stats["min_free_MiB"])<1500:
        raise RuntimeError(stats)
    print(time.ctime(),group,"probe ok",stats,flush=True)
    if ready() and all(a>b+1500 for a,b in zip(capacity(),stats["peak_delta_MiB"])):
        join_queue(assist=True)


if __name__=="__main__":
    vae = Path(cfg["args"][cfg["args"].index("--vae_checkpoint")+1])
    if os.getenv("MW_SHARED_EVAL")=="assist":
        assist_after()
        sys.exit(0)
    lock = (output/".controller.lock").open("a")
    fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    if (output/"summary.json").exists():
        sys.exit(0)
    try:
        shared_main() if os.getenv("MW_SHARED_EVAL")=="resume" else main()
    except Exception:
        status("failed")
        raise

