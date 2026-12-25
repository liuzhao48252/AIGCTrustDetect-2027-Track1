from core5 import *
from neural import *

def prepare(d_out,k,order,n,series,test_style=None,test_type=None,edited=False):
    x=assemble(k,order,'base pair typo lm',test_style,test_type).astype(np.float32)
    if edited:x=np.column_stack([x,edit_features(Path('run')/k)])
    scaler=StandardScaler(copy=False).fit(x[:n])
    if d_out is not None:
        save(str(d_out)+'/'+('ed' if edited else 'std')+'_tab_mean.npy',scaler.mean_)
        save(str(d_out)+'/'+('ed' if edited else 'std')+'_tab_scale.npy',scaler.scale_)
    x=scaler.transform(x)
    x=np.arcsinh(np.clip(x,-20.,20.))
    x=torch.from_numpy(np.require(x,dtype=np.float32,requirements='C')).to(DEVICE)
    if not series:return x,None
    d=Path('run')/k
    if edited:
        a=np.load(d/'edit.npy',mmap_mode='r');b=a[:,:,45:];a=a[:,:,:45]
    else:
        a=np.load(d/'pfword.npy',mmap_mode='r');b=np.load(d/'pfchar.npy',mmap_mode='r')
    assert len(a)==len(b)==len(x)
    sc=StandardScaler()
    for i in range(0,n,2048):
        z=np.concatenate([a[i:min(i+2048,n)],b[i:min(i+2048,n)]],axis=-1)
        sc.partial_fit(z.reshape(-1,90))
    mean=sc.mean_.astype('f');scale=sc.scale_.astype('f')
    if d_out is not None:
        save(str(d_out)+'/'+('ed' if edited else 'std')+'_seq_mean.npy',mean)
        save(str(d_out)+'/'+('ed' if edited else 'std')+'_seq_scale.npy',scale)
    seq=torch.empty((len(a),90,48),device=DEVICE,dtype=torch.float16)
    for i in range(0,len(a),2048):
        z=np.concatenate([a[i:i+2048],b[i:i+2048]],axis=-1)
        z=np.clip((z-mean)/scale,-6,6)
        seq[i:i+len(z)]=torch.from_numpy(z.transpose(0,2,1)).to(DEVICE,dtype=torch.float16)
    return x,seq

def train(d_out,k,name,x,b,n):
    seed,series,alpha=NNSET[name]
    torch.manual_seed(seed)
    random.seed(seed)
    rng=np.random.default_rng(seed)
    model=Detector(x.shape[1],series).to(DEVICE)
    optimizer=torch.optim.AdamW(model.parameters(),lr=.0028,weight_decay=.025,foreach=False)
    epochs=18;ng=n//3;batch=112
    steps=(ng+batch-1)//batch
    sched=torch.optim.lr_scheduler.OneCycleLR(optimizer,max_lr=.003,epochs=epochs,steps_per_epoch=steps,pct_start=.13,div_factor=8,final_div_factor=20)
    target=torch.arange(3,device=DEVICE).repeat(batch)
    vals=[]
    for ep in range(epochs):
        model.train()
        order=expand(rng.permutation(ng))
        ids=torch.from_numpy(order.astype(np.int64)).to(DEVICE)
        running=torch.zeros((),device=DEVICE)
        for r in ids.split(batch*3):
            optimizer.zero_grad(set_to_none=True)
            logits=model(x[r],None if b is None else b[r].float())
            y=target[:len(r)]
            ce=F.cross_entropy(logits,y)
            loss=ce
            if alpha:
                # Training-only source contrast. Inference is always an independent sample.
                rank=F.cross_entropy(logits.reshape(-1,3,3).transpose(1,2).reshape(-1,3),y)
                loss=(1-alpha)*ce+alpha*rank
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(),3.)
            optimizer.step();sched.step();running+=ce.detach()*len(r)
        if ep in (0,5,11,17):log(k,name,'epoch',ep+1,'training CE',round(float(running/n),6))
        if ep in (11,14,17):
            model.eval()
            assert len(x)==n
            atom(d_out/(name+'_'+str(ep+1)+'.pt'),lambda f:torch.save(model.state_dict(),f))

def export(d_out,k,names):
    tr,va=split(k);n=len(tr);order=np.r_[tr,va]
    for edit in [False,True]:
        todo=[m for m in names if m in NNSET and m.startswith('edit')==edit]
        if not todo:continue
        x,b=prepare(d_out,k,order,n,any(NNSET[m][1] for m in todo),edited=edit)
        for name in todo:train(d_out,k,name,x[:n],b[:n] if b is not None else None,n)
        del x,b

def predict(d_out,query,tab,names,nt):
    d=Path('run')/query
    result={}
    for edit in (False,True):
        todo=[n for n in names if n in NNSET and n.startswith('edit')==edit]
        if not todo:continue
        prefix='ed' if edit else 'std'
        a=np.column_stack([tab,edit_features(d)[nt:]]) if edit else tab.copy()
        a-=np.load(d_out/(prefix+'_tab_mean.npy'));a/=np.load(d_out/(prefix+'_tab_scale.npy'))
        a=np.arcsinh(np.clip(a,-20.,20.))
        x=torch.from_numpy(np.require(a,dtype=np.float32,requirements='C')).to(DEVICE)
        seq=None
        if any(NNSET[n][1] for n in todo):
            assert edit
            z=np.load(d/'edit.npy',mmap_mode='r')[nt:]
            z=np.clip((z-np.load(d_out/(prefix+'_seq_mean.npy')))/np.load(d_out/(prefix+'_seq_scale.npy')),-6,6)
            seq=torch.from_numpy(z.transpose(0,2,1)).to(DEVICE,dtype=torch.float16).contiguous()
        for name in todo:
            model=Detector(x.shape[1],NNSET[name][1]).to(DEVICE)
            pred=[]
            for ep in (12,15,18):
                model.load_state_dict(torch.load(d_out/f'{name}_{ep}.pt',map_location=DEVICE,weights_only=True))
                model.eval()
                with torch.inference_mode():
                    # Independent records. Fixed inference batch only accelerates the separate forward evaluations.
                    z=torch.cat([model(x[i:i+256],seq[i:i+256].float() if model.series else None) for i in range(0,len(x),256)])
                    one=model(x[:1],seq[:1].float() if model.series else None)
                    assert torch.allclose(one,z[:1],atol=.0002,rtol=.0002)
                    pred.append(z.cpu().numpy())
            result[name]=softmax(np.mean(pred,axis=0).astype(float),axis=1)
            log('tabular output',name,len(x))
        del x,seq
    return result
