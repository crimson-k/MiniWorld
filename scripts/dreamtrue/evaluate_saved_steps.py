"""Run a local evaluator on atomically published checkpoints without polling.

Only watches the run directory. Call once per training job. No cron, no
timer, no restart of training, no modification or deletion of checkpoints.
"""
import argparse,os,subprocess,sys,ctypes,time
from pathlib import Path

def main():
    ap=argparse.ArgumentParser()
    ap.add_argument('run',type=Path)
    ap.add_argument('entry',type=Path)
    ap.add_argument('steps',nargs='+',type=int)
    opt=ap.parse_args()
    path=opt.run.resolve(strict=True);entry=opt.entry.resolve(strict=True)
    assert path.is_dir() and entry.is_file()
    lib=ctypes.CDLL(None,use_errno=True)
    fd=lib.inotify_init1(os.O_CLOEXEC)
    if fd<0:raise OSError(ctypes.get_errno(),'inotify_init1 failed')
    try:
        # IN_MOVED_TO | IN_CLOSE_WRITE. Partial checkpoints are not matched.
        if lib.inotify_add_watch(fd,os.fsencode(path),0x80|0x08)<0:
            raise OSError(ctypes.get_errno(),'inotify_add_watch failed')
        failures=[]
        for step in opt.steps:
            pattern=f'epoch_*_step_{step:08d}.pt'
            print(time.strftime('%FT%T'),'queued',step,flush=True)
            while not list(path.glob(pattern)):
                os.read(fd,8192)
            item,=path.glob(pattern)
            if not item.is_file() or item.is_symlink():raise ValueError(item)
            print(time.strftime('%FT%T'),'ready',step,item,flush=True)
            result=subprocess.run(['bash',str(entry),str(step)],cwd=path)
            print(time.strftime('%FT%T'),'done',step,'code',result.returncode,flush=True)
            if result.returncode:failures.append(step)
        if failures:raise RuntimeError(f'Evaluation failed at {failures}')
    finally:os.close(fd)
if __name__=='__main__':main()
