from cal5 import *
ENCODERS=['miniM','miniH','miniN','miniF','xEdit','xPlain','xSpan','xPeak','xTok']

def indicators(w1,w2):
    # w1/w2 = fraction of distinct tokens/bigrams not represented in that fit's training set.
    strict=(w1>.35)&(w2>.70)
    return {'off':np.zeros_like(w1),'strict':strict.astype(float),
            'wide':(strict|((w1>.16)&(w2>.77))).astype(float),
            'broad':((w1>.13)&(w2>.68)).astype(float),
            'soft':np.clip((w1-.14)/.22,0,1)*np.clip((w2-.62)/.16,0,1)}

def addgate(p,r,o,mode):
    a=indicators(*o.T)[mode][:,None]
    return (1.-a)*p+a*r

def backup(conf):
    names=[n for n in conf['names'] if n in ENCODERS]
    return spec(names,bias=0.) if names else None

def heads(sc,idx,mask,conf):
    b=backup(conf)
    return {'main':getbase(sc,idx,mask,conf),'aux':getbase(sc,idx,mask,b) if b else None}

def probabilities(sc,o,conf,h,mode):
    p=apply(sc,conf,h['main'])
    if not h['aux'] or not mode or mode=='off':return p
    return addgate(p,apply(sc,backup(conf),h['aux']),o,mode)
