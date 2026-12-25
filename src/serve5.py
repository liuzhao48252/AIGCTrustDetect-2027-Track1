from shift5 import *
import joblib,subprocess
from sklearn.linear_model import SGDClassifier
import models,grams,paired,edit,lm,lexical,typography
from token5 import basic


def prepare(mode,k):
    if mode=='demo':return
    texts,_,_=dataset();tr,va=split(k)
    assert k=='all' and len(tr)==57600 and len(va)==0
    grams.gramrows(texts,tr,va,k)
    for m in [paired,lm,edit]:m.features(texts,[k],list(m.PS),extra=[])

def fit_stats(p,k,names):
    tr,va=split(k);y=tr%3
    if 'lex' in names:
        x=lexical.cache()
        e=SGDClassifier(loss='log_loss',alpha=4.e-7,max_iter=22,tol=None,random_state=311,average=True).fit(x[tr],y)
        atom(p/'lex.joblib',lambda f:joblib.dump(e,f,compress=1))
        del x,e
    if 'format' in names:
        z=models.assemble(k,np.r_[tr,va],models.SPECS['format'][0])
        m=models.fit_estimator('format',z[:len(tr)],y)
        atom(p/'format.joblib',lambda f:joblib.dump(m,f,compress=1));del m,z
    import export_nn5
    export_nn5.export(p,k,names)

def describe_stats(query,k,docs):
    tr,va=split(k);root=Path('run')/query;root.mkdir(exist_ok=True)
    original=dataset()[0]
    mark=hashlib.sha256(json.dumps(docs,ensure_ascii=False).encode()).hexdigest()
    fingerprint='evidence/model_lock.json'
    stablejs(root/'inputs.json',dict(n=len(docs),sha=mark,lock=sha(fingerprint)))
    tests=np.arange(len(original),len(original)+len(docs))
    def new_split(tag):
        assert tag==query
        return tr,tests
    texts=original+docs
    grams.gramrows(texts,tr,tests,query)
    for m in [paired,lm,edit]:
        old=m.split;m.split=new_split
        try:m.features(texts,[query],list(m.PS))
        finally:m.split=old
    for name in ['z3','z6','z11',*paired.PS,*lm.PS,*edit.PS]:
        a=np.load(Path('run')/k/(name+'.npy'),mmap_mode='r')
        b=np.load(root/(name+'.npy'),mmap_mode='r')
        assert len(b)==len(tr)+len(docs)
        for i in range(0,len(tr),1024):
            end=min(i+1024,len(tr));assert np.array_equal(a[i:end],b[i:end]),name
    log('PASS evaluation input cannot change training statistics',len(tr),len(docs))
    return np.stack([np.load(root/(n+'.npy'),mmap_mode='r')[len(tr):,2] for n in ['w1','w2']],1)

def query_stats(p,query,k,names,docs):
    tr,_=split(k);sty=np.array([features(x) for x in docs])
    typo=np.array([typography.style(x) for x in docs],np.float32)
    a={}
    if 'lex' in names:a['lex']=joblib.load(p/'lex.joblib').predict_proba(lexical.transform(docs)).astype('d')
    if 'format' in names:
        z=models.assemble(query,tr,models.SPECS['format'][0],sty,typo)[len(tr):].copy()
        a['format']=joblib.load(p/'format.joblib').predict_proba(z);del z
    small=models.assemble(query,tr,'base pair typo lm',sty,typo)[len(tr):].astype('f')
    import export_nn5
    a.update(export_nn5.predict(p,query,small,names,len(tr)))
    return a

def check_ready(model,k):
    doc=rd(model/'ready.json')
    assert doc['training_key']==k and doc['model_lock']==sha('evidence/model_lock.json')
    for n,h in doc['files'].items():assert sha(model/n)==h
    return doc
