"""Speed of HerculeX's own chunk reader (unroll/atlas_ct.c, 32 connections, 2 CPU cores): the old scan of PHerc0211 straight from the bucket, and the rebuilt one through the server. Same boxes, places nobody read before. usage: speed.py CHUNK_Z [rounds]"""
import os,subprocess,sys,json,ctypes as ct,numpy as np,time,shutil,tempfile,signal
HX=os.environ['HERCULEX']; T=tempfile.mkdtemp(prefix='speed_',dir=os.getcwd()); shutil.copy(os.environ['CATALOG'],T+'/metadata.json')
p=subprocess.Popen([sys.executable,'-I',HX+'/scans/transfer/compact_scans.py','--catalog',T+'/metadata.json','--port','8767'],stdout=subprocess.PIPE,text=True); p.stdout.readline()
L=ct.CDLL(os.environ.get('ATLAS',HX+'/runtime/bin/libatlas-ct.so')); L.hx_ct_open.restype=ct.c_void_p; L.hx_ct_open.argtypes=(ct.c_char_p,ct.c_int); L.hx_ct_read.argtypes=(ct.c_void_p,ct.c_void_p,ct.c_int,ct.c_void_p)
B='https://vesuvius-challenge-open-data.s3.us-east-1.amazonaws.com/PHerc0211/volumes/'; z=int(sys.argv[1]); st=lambda k:int([l for l in open(f'/proc/{p.pid}/status') if l.startswith(k)][0].split()[1])/1048576; cpu=lambda:sum(map(int,open(f'/proc/{p.pid}/stat').read().rsplit(')',1)[1].split()[11:13]))/100
R={}
try:
    for r in range(int(sys.argv[2]) if len(sys.argv)>2 else 3):
        for name,url in (('old scan, bucket',B+'20250821151803-9.362um-1.2m-113keV-masked.zarr/0'),('rebuilt scan, server','http://127.0.0.1:8767/PHerc0211/volumes/20261223201402-9.362um-1.2m-113keV-vctomo-pag1000-masked.zarr/0')):
            h=L.hx_ct_open(url.encode(),32); k=np.array([[a,y,x] for a in(z+2*r,z+2*r+1) for y in range(28,36) for x in range(26,34)],np.int32); o=np.empty((len(k),128,128,128),np.uint8); c=cpu(); t=time.time(); rc=L.hx_ct_read(h,k.ctypes.data,len(k),o.ctypes.data); t=time.time()-t; R.setdefault(name,[]).append(o.size/t/1e6); print(f'{name}: rc {rc}, {len(k)} chunks in {t:.1f} s = {o.size/t/1e6:.0f} million voxels a second, processor time of the server {cpu()-c:.1f} s',flush=True)
    print({n:f'{np.median(v):.0f} million voxels a second, middle of {len(v)}' for n,v in R.items()}); print(f'server memory: {st("VmRSS"):.2f} GB now, {st("VmHWM"):.2f} GB at most')
finally: p.send_signal(signal.SIGINT); p.wait(20)
