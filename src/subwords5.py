from token5 import *
from rapidfuzz.distance import LCSseq
PAD=-100

def convert():
    texts,*_=dataset()
    path=Path('weights/xlmr/sentencepiece.bpe.model')
    assert sha(path)==sha('weights/mini/sentencepiece.bpe.model')=='cfc8146abe2a0488e9e2a0c56de7952f7c11ab059eca145a0a727afce0db2865'
    sp=spm.SentencePieceProcessor(model_file=str(path))
    n=len(texts);lengths=np.empty(n,np.int32);x=np.empty((n,3,128),np.int32);ids=[]
    for j in range(0,n,512):
        docs=[standardized(t) for t in texts[j:j+512]]
        rows=sp.encode(docs,out_type=int,num_threads=4)
        for u,row in enumerate(rows):
            i=j+u; v=mapids(row);ids.append(np.asarray(v,'i'))
            lengths[i]=len(v);x[i]=windows(v)
    assert (lengths>0).all()
    save('run/tokens_norm.npy',x);save('run/nsub_norm.npy',lengths)
    save('run/ids_norm.npy',np.concatenate(ids))

    log('converted per document',x.shape,sha('run/tokens_norm.npy'))

def label_pair(a,b):
    # identical tokens get 0, human deletions 1, refined additions 2. LCS flags are never inference inputs.
    h=np.full(len(a),1,'b');r=np.full(len(b),2,'b')
    for tag,i,j,u,v in LCSseq.opcodes(a,b):
        if tag=='equal':h[i:j]=0;r[u:v]=0
    return h,r

def target_window(a):
    y=windows(a).astype(np.int8)
    y[:,0]=PAD;y[:,min(len(a)+1,127):]=PAD
    return y

def labels(tr):
    assert np.array_equal(tr,expand(tr[::3]//3))
    lens=np.load('run/nsub_norm.npy')
    data=np.load('run/ids_norm.npy',mmap_mode='r')
    off=np.r_[0,np.cumsum(lens,dtype=np.int64)]
    def ids(i):return data[off[i]:off[i+1]].tolist()
    y=np.full((len(tr),3,128),PAD,'b')
    for j,i in enumerate(tr[::3]):
        h,r=label_pair(ids(i),ids(i+2))
        y[j*3]=target_window(h);y[j*3+2]=target_window(r)
        y[j*3+1,:,1:min(lens[i+1]+1,127)]=3
    x=np.load('run/tokens_norm.npy',mmap_mode='r')[tr]
    assert np.array_equal(y!=PAD,x>2)
    log('training labels only',len(tr),np.bincount(y[y>=0]).tolist())
    return y
