"""The first real step of an unwrap (./run.sh unroll --mode wsm SCROLL SCAN plan) on every scan that is published only in the compact format: HerculeX as it is, then with the patch.
HerculeX is built from source with the CUDA compiler; this computer has no graphics card. The curl is set to 1 and the centre line is a straight line, both only so that the step starts: plan does not use them."""
import json,os,subprocess,sys,time,signal,shutil,tempfile,numpy as np
MAIN=os.environ['HERCULEX_BEFORE']; NEW=os.environ['HERCULEX']; CATALOG=os.environ['CATALOG']; W=os.getcwd(); os.makedirs('slices',exist_ok=True)
T=tempfile.mkdtemp(prefix='ba_',dir=W); lib=T+'/library'; os.makedirs(lib+'/catalog'); shutil.copy(CATALOG,lib+'/catalog/')
env=dict(os.environ,HERCULEX_LIBRARY=lib,HERCULEX_OUTPUTS=T+'/outputs'); m=json.load(open(lib+'/catalog/metadata.json'))['samples']
def keep(w,s,k):   # one slice for the picture, then the large level 4 files of this run are deleted
    v=np.load(w+'/ct_L4.npy',mmap_mode='r'); q=np.load(w+'/papyrus_mask_L4.npy',mmap_mode='r'); a=q.reshape(len(q),-1).sum(1); z=int(np.argsort(-a)[len(a)//10]); z=len(q)//2 if a[len(q)//2]>a.max()*.5 else z; np.savez_compressed(f'{W}/slices/{s}_{k}.npz',ct=np.asarray(v[z]),mask=np.asarray(q[z]),z=z,shape=v.shape); del v,q
    for f in ('ct_L4.npy','papyrus_mask_L4.npy','papyrus_mask_L4.u8','papyrus_mask_L4.npz'): os.remove(f'{w}/{f}')
def run(d,*a):
    t=time.time(); r=subprocess.run(['/usr/bin/time','-f','PEAK %M','./run.sh',*a],cwd=d,env=env,capture_output=True,text=True); x=(r.stdout+r.stderr).strip().splitlines(); p=[l for l in x if l.startswith('PEAK')]; x=[l for l in x if not l.startswith(('PEAK','Command exited'))]; return r.returncode,x,time.time()-t,int(p[-1].split()[1])/1048576 if p else 0
scans=[l.split()[0].split(':') for l in subprocess.run([sys.executable,'-I',NEW+'/scans/transfer/compact_scans.py','--catalog',CATALOG,'--list'],capture_output=True,text=True,check=True).stdout.splitlines()]; out=[]
for s,k in scans:
    run(MAIN,'curl',s,k,'1'); d=f'{T}/outputs/unwrapping/level/{s}/{k}/sheet'; os.makedirs(d,exist_ok=True); json.dump([[0,4000,4000],[20000,4000,4000]],open(d+'/axis.json','w'))
for s,k in scans:
    rc,x,t,_=run(MAIN,'unroll','--mode','wsm',s,k,'plan'); print(f'before {s:14s} {k} exit {rc}: {x[-1] if x else ""}',flush=True); out.append(dict(scroll=s,scan=k,rebuilt="vctomo" in m[s]["volumes"][k]["long_id"],before_exit=rc,before=x[-1] if x else ''))
srv=subprocess.Popen(['./run.sh','compact-scans'],cwd=NEW,env=env,stdout=subprocess.PIPE,text=True); print(srv.stdout.readline().strip(),flush=True)
def peak(): return int([l for l in open(f'/proc/{srv.pid}/status') if l.startswith('VmHWM')][0].split()[1])/1048576
try:
    for r in out:
        s,k=r['scroll'],r['scan']; rc,x,t,g=run(NEW,'unroll','--mode','wsm',s,k,'plan'); w=f'{lib}/cache/unroll/{s}-{k}'; u=len(json.load(open(w+'/units_plan.json'))) if os.path.exists(w+'/units_plan.json') else 0
        if u: keep(w,s,k)
        r.update(after_exit=rc,after=x[-1] if x else '',units=u,seconds=round(t,1),plan_gb=round(g,2),server_gb=round(peak(),2)); print(f'after  {s:14s} {k} exit {rc}: {x[-1] if x else ""} | {u} units planned, {t:.0f} s, plan {g:.2f} GB, server so far {peak():.2f} GB',flush=True)
finally: srv.send_signal(signal.SIGINT); srv.wait(30)
json.dump(dict(folder=T,rows=out),open(W+'/before_after.json','w'),indent=1); same=json.load(open(lib+'/catalog/metadata.json'))==json.load(open(CATALOG)); b=[r for r in out if r['rebuilt']]
print(f"{len(out)} scans, {len(b)} of them rebuilds of {len({r['scroll'] for r in b})} scrolls | before: {sum(r['before_exit']==0 for r in out)} start | after: {sum(r['after_exit']==0 and r['units']>0 for r in out)} start | catalogue as before: {same}")
