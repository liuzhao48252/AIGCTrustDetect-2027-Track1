import collections,re
def features(s):
    c=collections.Counter(s)
    n=max(len(s),1)
    a=[len(s),len(c),len(c)/n,sum(i*i for i in c.values())/n**2]+[c[k]/n for k in ' .,:;!?-—“”’"\n()[]#*/，。！？：、；']
    for p in [r'\S+',r'[^.!?。！？\n]+',r'[^\n]+',r'\w+',r'\d+',r'[A-Z]+',r'[^\w\s]+',r'[\u4e00-\u9fff]+']:
        w=re.findall(p,s)
        l=list(map(len,w)) or [0]
        a.extend([len(w)/n,len(set(w))/max(len(w),1),sum(l)/len(l),max(l),sum(i*i for i in l)/len(l)])
    for k in [2,4,8]:
        z=collections.Counter(s[i:i+k] for i in range(n-k+1))
        a.extend([len(z)/n,max(z.values(),default=0)/n])
    return a
