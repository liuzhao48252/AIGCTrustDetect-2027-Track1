from subwords5 import *
os.environ['CUBLAS_WORKSPACE_CONFIG']=':4096:8'
import math,random
import torch
from torch import nn
from torch.nn import functional as F
from transformers import XLMRobertaConfig,XLMRobertaModel
from safetensors.torch import load_file
from scipy.special import softmax
DEVICE='cuda' if torch.cuda.is_available() else 'cpu'
torch.set_num_threads(2)
torch.set_num_interop_threads(1)
torch.use_deterministic_algorithms(True)
torch.backends.cudnn.benchmark=False
torch.backends.cudnn.deterministic=True
if DEVICE=='cuda':torch.cuda.set_per_process_memory_fraction(.78)
AMP=DEVICE=='cuda' and torch.cuda.is_bf16_supported()
SEED=790123
FROZEN=7

class Local(nn.Module):
    def __init__(self):
        super().__init__()
        cfg=XLMRobertaConfig.from_json_file('weights/xlmr/config.json')
        cfg._attn_implementation='sdpa'
        self.body=XLMRobertaModel(cfg,add_pooling_layer=False)
        path=Path('weights/xlmr/model.safetensors')
        assert sha(path)=='6fd4797bc397c3b8b55d6bb5740366b57e6a3ce91c04c77f22aafc0c128e6feb'
        sd=load_file(str(path))
        self.body.load_state_dict({k[8:]:v for k,v in sd.items() if k.startswith('roberta.') and not k.startswith('roberta.pooler.')},strict=True)
        del sd
        self.body.embeddings.requires_grad_(False)
        for layer in self.body.encoder.layer[:FROZEN]:layer.requires_grad_(False)
        if AMP:
            self.body.embeddings.to(dtype=torch.bfloat16)
            for layer in self.body.encoder.layer[:FROZEN]:layer.to(dtype=torch.bfloat16)
        self.norm=nn.LayerNorm(768)
        self.head=nn.Sequential(nn.Dropout(.15),nn.Linear(1536,256),nn.GELU(),nn.Dropout(.12),nn.Linear(256,3))
        self.token=nn.Sequential(nn.Dropout(.12),nn.Linear(768,96),nn.GELU(),nn.Linear(96,4))
    def forward(self,x):
        valid=x.ne(1)
        y=self.body(input_ids=x,attention_mask=valid).last_hidden_state
        h=self.norm(y.float())
        m=x.gt(2).unsqueeze(-1)
        avg=(h*m).sum(1)/m.sum(1).clamp_min(1)
        return self.head(torch.cat([h[:,0],avg],1)),self.token(h)

def amp():return torch.autocast(device_type='cuda',dtype=torch.bfloat16,enabled=AMP)

def train(x,targets,name,seed=SEED,epochs=3,gb=12):
    assert len(x)%3==0 and x.shape==targets.shape
    random.seed(seed);torch.manual_seed(seed);rng=np.random.default_rng(seed)
    model=Local().to(DEVICE)
    n=len(x)//3
    x=torch.as_tensor(np.ascontiguousarray(x),device=DEVICE,dtype=torch.long)
    target=torch.as_tensor(targets,device=DEVICE,dtype=torch.long)
    groups=[dict(params=[p for p in model.body.parameters() if p.requires_grad],lr=3.e-5),
            dict(params=[p for mn,p in model.named_parameters() if not mn.startswith('body.')],lr=4.e-4)]
    opt=torch.optim.AdamW(groups,weight_decay=.02,eps=1e-7,foreach=False)
    steps=math.ceil(n/gb)*epochs;warm=max(2,int(steps*.1))
    lr=torch.optim.lr_scheduler.LambdaLR(opt,lambda j:min((j+1)/warm,.10+.9*(1+math.cos(math.pi*max(0,j-warm)/max(1,steps-warm)))/2))
    y=torch.arange(3,device=DEVICE).repeat(gb)
    modes=rng.integers(0,3,n)
    mix={'xPlain':0.,'xEdit':.38}[name]
    weights=torch.tensor([.55,1.7,1.7,.55],device=DEVICE)
    for ep in range(epochs):
        model.train();model.body.embeddings.eval()
        for layer in model.body.encoder.layer[:FROZEN]:layer.eval()
        order=rng.permutation(n);ids=torch.as_tensor(expand(order),device=DEVICE)
        views=torch.as_tensor(np.repeat((modes[order]+ep)%3,3),device=DEVICE)
        running=torch.zeros(2,device=DEVICE);tic=time.time()
        for j in range(0,len(ids),3*gb):
            sample=ids[j:j+3*gb];win=views[j:j+3*gb]
            opt.zero_grad(set_to_none=True)
            with amp():p,t=model(x[sample,win])
            p=p.float()
            ce=F.cross_entropy(p,y[:len(p)])
            z=(p[:,2]-p[:,0]).reshape(-1,3)
            rank=F.softplus(.3+z[:,0]-z[:,2]).mean()
            token_loss=F.cross_entropy(t.float().reshape(-1,4),target[sample,win].reshape(-1),weight=weights,ignore_index=PAD)
            loss=ce+.14*rank+mix*token_loss
            loss.backward();torch.nn.utils.clip_grad_norm_(model.parameters(),1.)
            opt.step();lr.step();running+=torch.stack([ce.detach(),token_loss.detach()])*len(p)
            if j in (0,3*gb*40) and ep==0:
                log('step',j//(3*gb)+1,'sec',round(time.time()-tic,2),'ce',float(ce.detach()),'peak_MB',round(torch.cuda.max_memory_allocated()/1e6) if DEVICE=='cuda' else 0)
        tr=(running/len(x)).tolist();assert all(map(math.isfinite,tr))
        log(name,'epoch',ep+1,'seconds',round(time.time()-tic,2),'train_loss',np.round(tr,5))
    return model.eval()

@torch.inference_mode()
def inference(model,inp,name='xEdit',check=True):
    model.eval();m=len(inp)
    x=torch.as_tensor(np.ascontiguousarray(inp).reshape(-1,inp.shape[-1]),device=DEVICE,dtype=torch.long)
    out=[]
    for a in x.split(48):
        with amp():out.append(model(a)[0].float().cpu().numpy())
    z=np.concatenate(out).reshape(m,3,3).astype('d')
    if check:
        with amp():u=model(x[:1])[0].float().cpu().numpy()[0]
        mx=np.max(np.abs(u-z[0,0]));log('single/batch max logit error',mx)
        assert mx<.14
    return {name+'H':softmax(z[:,0],axis=1),name:softmax(z.mean(1),axis=1)}
