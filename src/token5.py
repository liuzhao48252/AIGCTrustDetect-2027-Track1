from core5 import *
import unicodedata,re
sys.path.insert(0,str(ROOT/'tools/hf'))
os.environ.update(HF_HUB_OFFLINE='1',TRANSFORMERS_OFFLINE='1',HF_HUB_DISABLE_TELEMETRY='1',HF_HOME=str(ROOT/'private/hf'),TOKENIZERS_PARALLELISM='false',USE_TF='0',USE_FLAX='0')
import sentencepiece as spm

def standardized(s):
    s=unicodedata.normalize('NFKC',s)
    s=re.sub(r'[\u200b-\u200f\u202a-\u202e\ufeff]','',s)
    s=re.sub(r'\*{2,}|_{2,}|[\x60]+','',s)
    return ' '.join(s.split()).strip()

def basic(s):
    # A deliberately stronger stress transform for single-text inference, never a feature of another row.
    return ' '.join(s.replace('**','').replace('\u00a0',' ').split())

def mapids(v):
    return [3 if i==0 else i+1 for i in v]

def windows(ids,L=128):
    assert L>=32
    out=np.full((3,L),1,np.int32)
    n=len(ids);m=min(L-2,n)
    for u,i in enumerate([0,(n-m)//2,n-m]):
        out[u,0]=0;out[u,1:m+1]=ids[i:i+m];out[u,m+1]=2
    return out

def encode(texts,L=128):
    p=Path('weights/mini/sentencepiece.bpe.model')
    assert sha(p)=='cfc8146abe2a0488e9e2a0c56de7952f7c11ab059eca145a0a727afce0db2865'
    sp=spm.SentencePieceProcessor(model_file=str(p))
    a=np.empty((len(texts),3,L),np.int32);lens=np.empty(len(texts),np.int32)
    for j in range(0,len(texts),512):
        rows=sp.encode(texts[j:j+512],out_type=int,num_threads=4)
        for u,r in enumerate(rows):
            m=mapids(r);a[j+u]=windows(m,L);lens[j+u]=len(m)
    return a,lens
