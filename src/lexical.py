from data import *
import argparse,re

from paired import TOK
from sklearn.linear_model import SGDClassifier
from sklearn.preprocessing import normalize
from sklearn.feature_extraction.text import HashingVectorizer

def transform(texts):
    # Token boundaries for CJK characters, punctuation and words, digits folded to a placeholder.
    cleaned=(re.sub(r'\d+','0',t.casefold()) for t in texts)
    v=HashingVectorizer(n_features=2**22,token_pattern=TOK.pattern,ngram_range=(1,3),alternate_sign=False,lowercase=False,dtype=np.float32,norm=None)
    x=v.transform(cleaned)
    x.data**=.5
    return normalize(x,copy=False)

def cache():
    path=Path('run/lexical.npz')
    if not path.exists():
        texts,_,_=dataset()
        x=transform(texts)
        atom(path,lambda f:sp.save_npz(f,x,compressed=False))
        log('stateless',x.shape,x.nnz,sha(path))
        return x
    return sp.load_npz(path)
