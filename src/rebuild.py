"""Build the submitted five-branch system from training data and the released calibrated heads."""
from serve5 import *
from assets import provision
from multiprocessing import Pool
OUT=Path('private/export_phase')
def build():
    compiler=os.environ.get('CXX','g++')
    flags=['-std=c++17','-O3','-fopenmp']
    if os.name=='nt':flags.append('-static')
    for m in [grams,paired,lm,edit]:
        src=Path('src')/(m.__name__+'.cpp')
        subprocess.run([compiler,*flags,str(src),'-o',str(m.EXE)],check=True)
        if m is grams:m.audit()
        else:m.audit(list(m.PS))
def cache():
    import subwords5,token5
    texts=dataset()[0]
    with Pool(4) as pool:
        for path,func,dtype in [('style',features,'d'),('style_more',typography.style,'f')]:
            mat=np.asarray(pool.map(func,texts,chunksize=48),dtype=dtype)
            assert len(mat)==57600 and np.isfinite(mat).all()
            save('run/'+path+'.npy',mat)
            log('Style',mat.shape)
    raw,_=token5.encode(texts)
    save('run/tokens_raw.npy',raw)
    del texts,raw
    subwords5.convert()
    prepare('phase','all')
def seal():
    cfg=protected()
    names=['lex.joblib','format.joblib','miniRaw.pt','xEdit.pt']
    names+=['ed_'+t+'_'+v+'.npy' for t in ['tab','seq'] for v in ['mean','scale']]
    names+=['editB_'+str(ep)+'.pt' for ep in [12,15,18]]
    files={name:sha(OUT/name) for name in sorted(names)}
    js(OUT/'ready.json',dict(files=files,training_key='all',train_rows=57600,
        model_lock=sha('evidence/model_lock.json'),heads=cfg['heads']))
    check_ready(OUT,'all')
def run():
    if not __debug__:raise RuntimeError('Use Python without -O')
    cfg=protected()
    for dest in [OUT,Path('run/all'),Path('output')]:dest.mkdir(exist_ok=True,parents=True)
    steps=['build','cache','statistical','miniRaw','xEdit','seal']
    step=sys.argv[1] if len(sys.argv)==2 else 'all'
    if step not in steps+['all']:raise SystemExit('Use one step or all')
    if step=='build':build();return
    if (OUT/'ready.json').exists():raise RuntimeError('Sealed model present. Start a new checkout for a new fit.')
    if step=='all':
        provision()
        for name in steps:
            subprocess.run([sys.executable,'-B','-u','src/rebuild.py',name],check=True)
    elif step=='cache':cache()
    elif step=='statistical':fit_stats(OUT,'all',cfg['candidate']['names'])
    elif step in ['miniRaw','xEdit']:
        from serve_encoder5 import train_model
        train_model(step,'all',OUT)
    elif step=='seal':seal()
if __name__=='__main__':run()
