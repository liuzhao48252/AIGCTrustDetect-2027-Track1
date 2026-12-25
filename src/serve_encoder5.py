from serve5 import *

def train_model(task,k,folder):
    tr=split(k)[0]
    if task.startswith('mini'):
        import mini5 as module
        x=np.load('run/tokens_'+('raw' if task=='miniRaw' else 'norm')+'.npy',mmap_mode='r')[tr]
        model=module.train(x)
    else:
        import xlm5 as module
        x=np.load('run/tokens_norm.npy',mmap_mode='r')[tr]
        model=module.train(x,module.labels(tr),task)
    state={n:p.detach().cpu() for n,p in model.named_parameters() if p.requires_grad}
    atom(folder/(task+'.pt'),lambda f:module.torch.save(state,f))

def values(task,names,folder,docs):
    if task.startswith('mini'):
        import mini5 as module
        model=module.Detector()
    else:
        import cover5 as module
        model=module.Local()
    params={k:v for k,v in model.named_parameters() if v.requires_grad}
    weights=module.torch.load(folder/(task+'.pt'),map_location='cpu',weights_only=True)
    assert set(weights)==set(params)
    with module.torch.no_grad():
        for n,p in params.items():p.copy_(weights[n])
    model=model.eval().to(module.DEVICE);result={}
    if task.startswith('mini'):
        assert names==['miniM']
        for m in set(names)&{'miniN','miniM'}:
            x,_=module.encode([module.standardized(t) for t in docs] if m=='miniN' else docs)
            result[m]=module.inference(model,x)['miniM']
    else:
        if set(names)&set(module.COV):
            items=module.predict_all(model,module.encode_ids(docs))
            for m in names:
                if m in items:result[m]=items[m]
        if task in names:
            x,_=module.encode([module.standardized(t) for t in docs])
            result[task]=module.inference(model,x,task)[task]
    assert set(names)==set(result)
    for v in result.values():assert v.shape==(len(docs),3) and np.isfinite(v).all() and np.allclose(v.sum(1),1.)
    savez(folder/(task+'_prob.npz'),**result)
