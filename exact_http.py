"""Scans published in both forms: every chunk read through the server from the compact copy, against the team's own plain copy. For the test the plain product is taken out of a copy of the catalogue, so that the server offers these scans."""
import json,os,sys,subprocess,signal,tempfile,time,random,urllib.request,urllib.error,numpy as np,numcodecs
T=tempfile.mkdtemp(prefix='exact_',dir=os.getcwd()); m=json.load(open(os.environ['CATALOG'])); B='https://vesuvius-challenge-open-data.s3.us-east-1.amazonaws.com/'; both=[]
for s,e in m['samples'].items():
    for k,v in (e.get('volumes') or {}).items():
        d={p['type']:p for p in v.get('data',[])}
        if 'ome-zarr' in d and 'ome-zarr-vcd3d' in d: both.append((s,k,d['ome-zarr']['origins'][0]['path'].strip('/'),v)); v['data']=[p for p in v['data'] if p['type']!='ome-zarr']
json.dump(m,open(T+'/metadata.json','w')); rnd=random.Random(0); must=[b for b in both if b[1] in('20261202110721','20261206143101','20261202112005')]; pick=must+rnd.sample([b for b in both if b not in must],20-len(must))
p=subprocess.Popen([sys.executable,'-I',os.environ['HERCULEX']+'/scans/transfer/compact_scans.py','--catalog',T+'/metadata.json','--port','8770'],stdout=subprocess.PIPE,text=True); print(p.stdout.readline().strip(),'|',len(both),'scans are published in both forms,',len(pick),'tested',flush=True)
def get(u):
    for a in range(5):
        try: return urllib.request.urlopen(u,timeout=120).read()
        except urllib.error.HTTPError as x:
            if x.code in(403,404): return None
        except OSError: pass
        time.sleep(2**a)
    raise SystemExit('cannot read '+u)
tot=bad=n=empty=0
try:
    for s,k,path,v in pick:
        line=[]
        for l in (0,1,3,5):
            z=get(f'{B}{path}/{l}/.zarray')
            if z is None: continue
            z=json.loads(z); q=json.loads(get(f"http://127.0.0.1:8770/{s}/volumes/{v['long_id']}/{l}/.zarray")); assert z['shape']==q['shape'],(s,l)
            c=z['chunks']; g=[-(-a//128) for a in q['shape']]; sep=z.get('dimension_separator','.'); co=numcodecs.get_codec(z['compressor']) if z['compressor'] else None
            for t in range(3 if l==0 else 1):
                key=[rnd.randrange(int(a*.3),max(int(a*.7),int(a*.3)+1)) for a in g]; r=get(f"http://127.0.0.1:8770/{s}/volumes/{v['long_id']}/{l}/"+'/'.join(map(str,key))); r=np.zeros((128,)*3,np.uint8) if r is None else np.frombuffer(r,np.uint8).reshape(128,128,128)
                o=np.zeros((128,)*3,np.uint8)
                if c!=[128]*3: line.append(f'L{l}: plain chunks {c}, left out'); continue
                b=get(f'{B}{path}/{l}/'+sep.join(map(str,key))); 
                if b is not None: o=np.frombuffer(co.decode(b) if co else b,np.uint8).reshape(128,128,128)
                hi=[min(128,a-128*i) for a,i in zip(q['shape'],key)]; o=o[:hi[0],:hi[1],:hi[2]]; r=r[:hi[0],:hi[1],:hi[2]]; d=int((o!=r).sum()); tot+=o.size; bad+=d; n+=1; empty+=not o.any(); line.append(f'L{l}: {d}')
        print(s,k,', '.join(line),flush=True)
finally: p.send_signal(signal.SIGINT); p.wait(30)
print(f'{len(pick)} scans, {n} chunks, {tot} voxels through the server against the plain copy: {bad} differ ({empty} chunks empty in the plain copy)')
