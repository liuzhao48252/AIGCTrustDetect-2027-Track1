import os,sys,hashlib,json,time,zipfile
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
os.chdir(ROOT)
for name,val in [('OPENBLAS_NUM_THREADS',1),('OMP_NUM_THREADS',4),('MKL_NUM_THREADS',1),('NUMEXPR_NUM_THREADS',1)]:
    os.environ[name]=str(val)

import numpy as np,scipy,scipy.sparse as sp,sklearn
from sklearn.model_selection import GroupShuffleSplit, KFold
from sklearn.feature_extraction.text import HashingVectorizer
from baseline import features
DATASHA='621a4648674b1674b5258fe1ec459aa7543291ed0150d6cb12051bcfefa5aa9b'
FIELDS=['human_written_text','llm_generated_text','llm_refined_text']

def log(*args):
    print(time.strftime('%Y-%m-%d %H:%M:%S'),*args,flush=True)

def sha(path):
    with open(path,'rb') as f: return hashlib.file_digest(f,'sha256').hexdigest()

def atom(path,func):
    path=Path(path)
    path.parent.mkdir(exist_ok=True,parents=True)
    temp=path.with_name(path.name+'.part')
    with temp.open('wb') as f: func(f)
    temp.replace(path)

def save(path,x): atom(path,lambda f:np.save(f,x,allow_pickle=False))

def savez(path,**kwargs): atom(path,lambda f:np.savez(f,**kwargs))

def js(path,d): atom(path,lambda f:f.write((json.dumps(d,indent=2,ensure_ascii=False)+'\n').encode('utf-8')))

def dataset():
    p=Path('input/train.json')
    assert sha(p)==DATASHA
    data=json.loads(p.read_text(encoding='utf8'))
    assert len(data)==19200 and all(set(r)==set(FIELDS+['group_id']) for r in data)
    texts=[r[k] for r in data for k in FIELDS]
    assert all(isinstance(x,str) and x.strip() for x in texts)
    ids=np.asarray([r['group_id'] for r in data])
    assert len(np.unique(ids))==len(data) and len(texts)==57600
    return texts,np.tile(np.arange(3),len(data)),np.repeat(ids,3)

def expand(gidx):return (3*gidx[:,None]+np.arange(3)).ravel()

def split(k):
    if k!='all':raise ValueError('The release fits only the full training set')
    return np.arange(57600),np.empty(0,dtype=int)
