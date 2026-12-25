"""Inference from the frozen V5 bundle. No network or fitting in this entry point."""
from serve5 import *
P2_SHA='755e97c91a1feaa4b8bd9215b3c35f1cef3f1e7ba2407e0b26e86c07250f1139'
def run_phase2():
    assert __debug__ and sha('input/testp2.json')==P2_SHA
    assert sha('input/train.json')==DATASHA
    cfg=protected()
    names=cfg['candidate']['names']
    assert names==['lex','format','editB','miniM','xSpan'] and cfg['gate']=='broad' and cfg['view']=='clean'
    p=Path('private/export_phase')
    ready=check_ready(p,'all')
    assert ready['train_rows']==57600 and ready['heads']==cfg['heads']
    log('Validated frozen model',sha(p/'ready.json'))
    test=rd('input/testp2.json')
    assert type(test)==list and len(test)==1000
    assert all(set(r)=={'id','text'} and type(r['text'])==str and r['text'].strip() and type(r['id']) in [int,str] for r in test)
    ids=[r['id'] for r in test]
    assert len(set(ids))==len(ids)
    docs=[basic(r['text']) for r in test]
    assert all(docs)
    log('Start Phase 2, independent rows',len(ids))
    query='query_p2'
    o=describe_stats(query,'all',docs)
    log('Training references verified, running fixed statistical branches')
    a=query_stats(p,query,'all',names,docs)
    for kind in ['miniRaw','xEdit']:
        log('Encoder',kind)
        subprocess.run([sys.executable,'-B','-u','src/phase2.py','encode',kind],input=json.dumps(docs,ensure_ascii=False).encode('utf8'),check=True)
        with np.load(p/(kind+'_prob.npz')) as f:
            for n in f.files:a[n]=f[n]
    assert set(a)==set(names)
    q=probabilities(a,o,cfg['candidate'],ready['heads'],cfg['gate'])
    assert q.shape==(1000,3) and np.isfinite(q).all() and np.allclose(q.sum(1),1)
    out=[dict(id=i,label=int(y)) for i,y in zip(ids,q.argmax(axis=1))]
    assert all(type(z['label'])==int and z['label'] in (0,1,2) for z in out)
    path=Path('output/prediction.json')
    buf=json.dumps(out,ensure_ascii=False,separators=(',',':')).encode('utf8')
    if path.exists():assert path.read_bytes()==buf
    else:atom(path,lambda f:f.write(buf))
    js('output/inference.json',dict(model=sha(p/'ready.json'),config=sha('evidence/model_lock.json'),input_sha=P2_SHA,rows=len(out),prediction_sha=sha(path)))
    log('PASS Phase 2',len(out),'IDs in original order, labels valid',sha(path))
if __name__=='__main__':
    if len(sys.argv)==1:run_phase2()
    else:
        from serve_encoder5 import values
        assert sys.argv[1]=='encode' and sys.argv[2] in ('miniRaw','xEdit')
        kind=sys.argv[2]
        docs=json.loads(sys.stdin.buffer.read().decode('utf8'))
        values(kind,['miniM' if kind=='miniRaw' else 'xSpan'],Path('private/export_phase'),docs)
