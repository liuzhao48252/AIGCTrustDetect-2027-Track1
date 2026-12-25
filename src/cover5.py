from xlm5 import *
from scipy.special import expit
COV=['xSpan','xPeak','xTok']

def encode_ids(texts):
    path=Path('weights/xlmr/sentencepiece.bpe.model')
    sp=spm.SentencePieceProcessor(model_file=str(path))
    return [np.asarray(mapids(v),np.int32) for v in sp.encode([standardized(t) for t in texts],out_type=int,num_threads=4)]

def cover(v):
    n=len(v);m=min(n,126);nw=min(9,max(1,(n+125)//126))
    x=np.full((nw,128),1,'i')
    for j,start in enumerate(np.linspace(0,n-m,nw,dtype=int)):
        x[j,0]=0;x[j,1:m+1]=v[start:start+m];x[j,m+1]=2
    return x

@torch.inference_mode()
def predict_all(model,docs):
    model.eval();pred={n:[] for n in COV};nwindow=0
    for start in range(0,len(docs),256):
        batch=[cover(v) for v in docs[start:start+256]]
        ptr=np.r_[0,np.cumsum([len(b) for b in batch])]
        x=torch.as_tensor(np.vstack(batch),device=DEVICE,dtype=torch.long)
        nwindow+=int(len(x));z=[];u=[]
        for a in x.split(48):
            with amp():p,t=model(a)
            z.append(p.float())
            m=(a>2).unsqueeze(-1)
            u.append((t.float().softmax(2)*m).sum(1)/m.sum(1).clamp_min(1))
        z=torch.cat(z).cpu().numpy().astype('d')
        u=torch.cat(u).cpu().numpy().astype('d')
        for i,j in zip(ptr,ptr[1:]):
            # All reductions involve only this record's windows.
            q=z[i:j].mean(0);avg=u[i:j].mean(0)
            sp0=softmax(q)
            pred['xSpan'].append(sp0)
            delta=z[i:j,2]-z[i:j,0]
            r=expit(.7*delta.mean()+.3*delta.max())
            pred['xPeak'].append([(1.-sp0[1])*(1-r),sp0[1],(1.-sp0[1])*r])
            g=avg[3];r=(avg[2]+1.e-5)/(avg[1]+avg[2]+2.e-5)
            pred['xTok'].append([(1.-g)*(1-r),g,(1.-g)*r])
    log('independent windows',nwindow,'rows',len(docs))
    return {n:np.asarray(p) for n,p in pred.items()}
