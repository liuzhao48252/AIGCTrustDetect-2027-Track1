from data import *
import struct,subprocess
from concurrent.futures import ThreadPoolExecutor
EXE=ROOT/'run'/('grams.exe' if os.name=='nt' else 'grams')
LENS=[3,6,11]

def stream(rows):
    for s in rows:
        b=s.encode('utf-8')
        yield struct.pack('<I',len(b))+b

def tiny(rows,n,ntrain):
    return np.frombuffer(subprocess.check_output([str(EXE),str(n),str(ntrain)],input=b''.join(stream(rows))),np.float32).reshape(len(rows),66)

def audit():
    a=['the original sentence\n\x1a','completely different text','an original sentence','the second sentence','all the other examples','changed second sentence']
    for n in LENS:
        r=tiny(a+[a[0],a[2]],n,6)
        x=tiny(a+[a[2],'junk example',a[0]],n,6)
        assert np.array_equal(r[6:],x[[8,6]]) and np.array_equal(r[:6],x[:6])
        assert np.array_equal(r[0],tiny([a[0],a[0],a[0]]+a[3:],n,6)[0])
        # Literal exclusion of every training group == target row as independent evaluation.
        for i in range(0,6,3):
            zz=tiny(a[:i]+a[i+3:]+a[i:i+3],n,3)
            assert np.array_equal(zz[3:],r[i:i+3])
        log('v2 audit PASS',n,'permutation, no evaluation feedback, literal group removal')

def gramrows(texts,tr,va,k,extra=None):
    """Rows are in tr then va order (or extra only for approved final inference)."""
    dest=Path('run')/k
    dest.mkdir(parents=True,exist_ok=True)
    p=dest/'bytes.bin'
    if extra is None:extra=[]
    size=len(tr)+len(va)+len(extra)
    assert len(tr)%3==0 and np.array_equal(tr,expand(tr[::3]//3))
    def stage(f):
        for buf in stream(texts[i] for i in np.r_[tr,va]):f.write(buf)
        for buf in stream(extra):f.write(buf)
    if any(not (dest/f'z{n}.npy').exists() for n in LENS):
        atom(p,stage)
    def one(n):
        fn=dest/f'z{n}.npy'
        if not fn.exists():
            t=time.time()
            with open(p,'rb') as f:
                b=subprocess.check_output([str(EXE),str(n),str(len(tr))],stdin=f,env=dict(os.environ,OMP_NUM_THREADS='2'))
            arr=np.frombuffer(b,np.float32).reshape(size,66)
            assert np.isfinite(arr).all() and np.allclose(arr[:,::11].sum(1),1,atol=1e-5)
            save(fn,arr)
            log(k,n,'saved',sha(fn),'seconds',round(time.time()-t,2))
        z=np.load(fn,mmap_mode='r')
        assert z.shape==(size,66) and z.dtype==np.float32
    with ThreadPoolExecutor(3) as ex:list(ex.map(one,LENS))
    if p.exists():p.unlink()
    log(k,'grams ready')

def matrix(k,style,order):
    z=[np.load(Path('run')/k/f'z{n}.npy',mmap_mode='r') for n in LENS]
    return np.column_stack([style[order],*z])
