from data import *
import re,struct,subprocess,io,functools
from paired import buf
EXE=ROOT/'run'/('edit.exe' if os.name=='nt' else 'edit')
PS={'edit':26}

def calc(f,tag,nt,ns,p):
    import tempfile
    args=[str(EXE),str(nt),str(p)]
    with tempfile.TemporaryFile(dir='run') as out:
        res=subprocess.run(args,stdout=out,stderr=subprocess.PIPE,env=dict(os.environ,OMP_NUM_THREADS='4'),**({'input':f} if isinstance(f,bytes) else {'stdin':f}))
        if res.returncode:raise RuntimeError((res.returncode,res.stderr.decode(errors='replace')[-500:]))
        assert out.tell()==ns*48*90*4
        out.seek(0)
        z=np.empty((ns,48,90),np.float16)
        for i in range(0,ns,1024):
            n=min(1024,ns-i)
            z[i:i+n]=np.frombuffer(out.read(n*48*90*4),np.float32).reshape(n,48,90)
    assert np.isfinite(z).all()
    return z,res.stderr.decode().strip()

def audit(tags):
    a=['A test repeated repeated repeated. 中文开头！','Text revised: 2020 - 2030.','A test repeated repeated. 中文','A test repeated 2020 2020.','new Text.','A test repeated. test','An odd phrase.','repeated 2020.','A test: 中文']
    for tag in tags:
        @functools.lru_cache(None)
        def encode(s):return buf(s,'w')
        def tiny(t,n):return calc(b''.join(map(encode,t)),tag,n,len(t),14)[0]
        x=tiny(a+a[:3],9);z=tiny(a+['Other\n\x1a','Bad',a[2],a[0],a[1]],9)
        assert np.array_equal(x[:9],z[:9]) and np.array_equal(x[9:],z[[12,13,11]])
        for j in range(0,9,3):
            removed=tiny(a[:j]+a[j+3:]+a[j:j+3],6)
            assert np.array_equal(x[j:j+3],removed[6:])
            for i in range(j,j+3):
                m=a.copy()
                for k in range(j,j+3):
                    if k!=i:m[k]='other words. Completely different. 测试'
                assert np.array_equal(x[i],tiny(m,9)[i])
        log(tag,'PASS matched-group exclusion, held-out order, independence')

def features(texts,keys,tags,extra=None):
    for mode in ('w','c'):
        channels=[t for t in tags if 'w'==mode]
        if not channels:continue
        encoded=[buf(s,mode) for s in texts]
        for k in keys:
            d=Path('run')/k
            d.mkdir(parents=True,exist_ok=True)
            tr,va=split(k)
            order=np.r_[tr,va]
            assert np.array_equal(tr,expand(tr[::3]//3)) and not set(tr//3)&set(va//3)
            if k in ('all','infer'):assert extra is not None
            else:assert extra is None
            path=d/('edit_'+mode+'.bin')
            def pack(f):
                for i in order:f.write(encoded[i])
                if extra is not None:
                    for s in extra:f.write(buf(s,mode))
            todo=[t for t in channels if not (d/(t+'.npy')).exists()]
            if todo:atom(path,pack)
            for t in todo:
                tic=time.time()
                power=PS[t]-(1 if len(tr)<40000 else 0)
                for p in range(power,29):
                    try:
                        with path.open('rb') as f: x,msg=calc(f,t,len(tr),len(order)+(len(extra) if extra is not None else 0),p)
                        break
                    except RuntimeError as e:
                        if 'increase power' not in str(e) or p>=27:raise
                        log(k,t,'grow',p+1)
                target=d/(t+'.npy')
                save(target,x)
                log(k,t,msg,'elapsed',round(time.time()-tic,2),sha(target))
            if path.exists():path.unlink()
        del encoded
