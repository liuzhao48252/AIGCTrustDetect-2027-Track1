from data import *
import collections,re,unicodedata as U,math,zlib,csv
from multiprocessing import Pool
from paired import TOK
PATS={
 'compound_split':r'[^\W\d_][‐–-]\s+[^\W\d_]', 'glued':r'[a-zäöüßà-ÿ][A-ZÄÖÜ]', 'no_stop_space':r'[.!?:;,][^\W\d_]', 
 'stop_before_closer':r'[.?!] [\])}”»]', 'space_before_stop':r'\s[.,!?;:]', 'space_after_open':r'[(\[“«] ', 
 'initial_single':r'\b[^\W\d_]\. ', 'digit_embedded':r'[^\W\d_]\d|\d[^\W\d_]', 'digit_space':r'\d \d', 
 'arabic_marks':r'[\u064b-\u065f]', 'arabic_punct':r'[؟؛،]', 'fullwidth':r'[\uff01-\uff60]', 
 'han_space_han':r'[\u3400-\u9fff] [\u3400-\u9fff]', 'han_ascii':r'[A-Za-z0-9][\u3400-\u9fff]|[\u3400-\u9fff][0-9A-Za-z]',
 'nonascii_dash':r'[‐‑‒–—―−]', 'smartquote':r'[“”‘’«»„]', 'ascii_quote':r"""['"]""", 'list_marks':r'[·•●▪▸▶★☆※]', 
 'star_pair':r'\*\*', 'heading':r'(?:^| )#{1,6} ', 'url':r'(?:https?://|www\.)', 'slash':r'[/\\]', 'ellip':r'\.{2,}|…',
 'adjacent_marks':r'[^\w\s]{2,}', 'repeat_mark':r'([^\w\s])\1+', 'digits':r'\d+', 'bracket_num':r'\[\s*\d+\s*\]', 
 'broken_bytes':r'[ÂÃ�]', 'time':r'\d+[:：]\d+', 'percent':r'[%％]', 'colon':r'[:：]', 'dash_space':r' [-–—] ',
 'letters_lower_upper':r'\b[A-Z][a-z]+\b', 'capital_runs':r'\b[A-Z]{2,}\b', 'paren':r'[()\[\]{}（）【】]', 
 'wide_stop':r'[。？！]', 'script_switch':r'[\u0400-\u06ff][a-zA-Z]|[a-zA-Z][\u0400-\u06ff]'}
PAT={k:re.compile(v) for k,v in PATS.items()}
SENT=re.compile(r'[^.!?。！？؟\n]+')
BREAK=re.compile(r'[.,!?;:，。；：！？؟،؛]')
END='.?!。！？؟'

def ent(counts):
    n=sum(counts) or 1
    return math.log(n)-sum(v*math.log(v) for v in counts if v>0)/n

def measures(x):
    x=sorted(x) or [0]
    n=len(x);a=sum(x)/n
    std=math.sqrt(max(0.,sum(v*v for v in x)/n-a*a))
    return (a,std,std/(a+1),x[0],x[n//2],x[int(.9*n)],x[-1],sum(v<=3 for v in x)/n)

def style(s,keys=False):
    x={}
    n=max(1,len(s))
    for k,r in PAT.items():x[k]=len(r.findall(s))/n
    for pair in ['()','[]','（）','“”','«»','【】']:
        x['unclosed_'+pair]=abs(s.count(pair[0])-s.count(pair[1]))/n
    def add(name,v):
        for j,h in enumerate(v):x[name+'_'+str(j)]=h
    for name,b in [('head',s[:180]),('tail',s[-180:])]:
        t=b[0] if name=='head' else b[-1]
        size=max(len(b),1)
        add(name,[t in END,t in ':：',t in ')*】）]”»',t.isalpha(),t.isdigit(),t.isupper(),t.islower(),t in '*#-',
                  b.count(' ')/size,len(BREAK.findall(b))/size,len(set(b))/size,sum(c.isdigit() for c in b)/size,
                  sum(c.isupper() for c in b)/size,len(re.findall(r'\W',b))/size])
    stops=[i for i,c in enumerate(s) if c in END]
    add('endpoints',[len(stops)/n,(stops[0] if stops else n)/n,(n-stops[-1] if stops else n)/n])
    cnt=collections.Counter(s)
    cat=collections.Counter()
    for c,v in cnt.items():cat[U.category(c)]+=v
    for c in 'Lu Ll Lo Lm Nd No Mn Mc Cc Cf Pc Pd Pe Pi Pf Po Sm Sc Sk So'.split():x['cat_'+c]=cat[c]/n
    x['entropy_char']=ent(cnt.values());x['entropy_cat']=ent(cat.values())
    x['nfkc_changed']=int(U.normalize('NFKC',s)!=s)
    raw=s.encode()
    x['compress']=len(zlib.compress(raw,1))/max(1,len(raw))
    sent=[v.strip() for v in SENT.findall(s) if v.strip()]
    add('sentence',measures([len(v) for v in sent]))
    add('clauses',measures([len(v) for v in BREAK.split(s)]))
    add('sent_words',measures([len(v.split()) for v in sent]))
    add('sent_cap',[sum(v[0].isupper() for v in sent)/max(len(sent),1),len(set(v[:5].casefold() for v in sent))/max(1,len(sent))])
    ts=TOK.findall(s.casefold())
    counts=collections.Counter(ts)
    l=max(1,len(ts))
    add('type',[l/n,len(counts)/l,sum(v==1 for v in counts.values())/l,ent(counts.values()),max(counts.values(),default=0)/l])
    add('words',measures([len(t) for t in ts]))
    for k in [2,3,5]:
        spans=collections.Counter(zip(*(ts[j:] for j in range(k))))
        add('span'+str(k),[len(spans)/l,max(spans.values(),default=0)/l,sum(v>1 for v in spans.values())/l])
    chunks=[s[i:i+160] for i in range(0,n,160) if len(s[i:i+160])>=90] or [s]
    for k,vals in [('marks',[len(BREAK.findall(c)) for c in chunks]),('spaces',[c.count(' ') for c in chunks]),
                   ('digits',[sum(q.isdigit() for q in c) for c in chunks]),('unique',[len(set(c)) for c in chunks])]:
        add('block_'+k,measures(vals))
    if keys:return list(x)
    return list(x.values())

def report(X,keys,path):
    with open(path,'w',encoding='utf-8-sig',newline='') as f:
        w=csv.writer(f);w.writerow(['feature','label','n','nonzero','nonzero_share','mean','sd','median','p95'])
        for i,k in enumerate(keys):
            for j in range(3):
                x=X[j::3,i].astype(float)
                w.writerow([k,j,len(x),np.count_nonzero(x),np.mean(x!=0),x.mean(),x.std(),*np.quantile(x,[.5,.95])])
