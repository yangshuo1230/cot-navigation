"""Render static paper figures as frozen test receipts become available."""
import fcntl,json,os,subprocess,sys,time
from pathlib import Path
ROOT=Path(__file__).resolve().parents[2];OUT=ROOT/'outputs/dfs_n64_short300k_20261122';HERE=Path(__file__).parent
def main():
    dest=OUT/'paper_results';dest.mkdir(exist_ok=True)
    lock=(dest/'render.lock').open('w');fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    env=os.environ.copy();env.update(OMP_NUM_THREADS='1',MKL_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1',PYTHONUNBUFFERED='1')
    while True:
        statuses=[json.loads((OUT/f'test_queue_host{h}/status.json').read_text()) for h in [0,1]]
        done=all(not s['running'] and not s['pending'] for s in statuses)
        for script,extra in [('summarize_test.py',[]),('plot_test.py',['--font',str(HERE/'paper_font.ttc')])]:
            subprocess.run([sys.executable,str(HERE/script),'--root',str(OUT),*extra],cwd=ROOT,env=env,check=True)
        (dest/'render_status.json').write_text(json.dumps(dict(time=time.time(),queue_finished=done,failed=sum(len(s['failed']) for s in statuses))))
        if done:break
        time.sleep(300)
if __name__=='__main__':main()
