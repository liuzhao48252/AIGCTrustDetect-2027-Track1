from token5 import *
os.environ['CUBLAS_WORKSPACE_CONFIG']=':4096:8'
import math,random
import torch
from torch import nn
from torch.nn import functional as F
from transformers import BertConfig,BertModel
from scipy.special import softmax
DEVICE='cuda' if torch.cuda.is_available() else 'cpu'
torch.set_num_threads(2)
torch.set_num_interop_threads(1)
PILOT_ONLY=False
torch.use_deterministic_algorithms(True,warn_only=PILOT_ONLY)
torch.backends.cudnn.benchmark=False
torch.backends.cudnn.deterministic=True
if DEVICE=='cuda':
    torch.cuda.set_per_process_memory_fraction(.62)
AMP=DEVICE=='cuda' and torch.cuda.is_bf16_supported()
SEED=71929

class Detector(nn.Module):
    def __init__(self):
        super().__init__()
        cfg=BertConfig.from_json_file('weights/mini/config.json')
        cfg._attn_implementation='sdpa' if PILOT_ONLY else 'eager'
        self.body=BertModel(cfg,add_pooling_layer=False)
        path=Path('weights/mini/pytorch_model.bin')
        assert sha(path)=='cce170910f4d4f3b45be025508f51ef1ad6a1de69f2d46dce7e4603ad31aaaeb'
        sd=torch.load(path,map_location='cpu',weights_only=True)
        self.body.load_state_dict({k:v for k,v in sd.items() if not k.startswith('pooler.')},strict=True)
        del sd
        self.body.embeddings.requires_grad_(False)
        for layer in self.body.encoder.layer[:4]:layer.requires_grad_(False)
        self.head=nn.Sequential(nn.LayerNorm(768),nn.Dropout(.16),nn.Linear(768,192),nn.GELU(),nn.Dropout(.12),nn.Linear(192,3))
    def forward(self,x):
        valid=x.ne(1);m=valid.unsqueeze(-1)
        h=self.body(input_ids=x,attention_mask=valid).last_hidden_state
        rep=torch.cat([h[:,0],(h*m).sum(1)/m.sum(1).clamp_min(1)],1)
        return self.head(rep)

def amp():return torch.autocast(device_type='cuda',dtype=torch.bfloat16,enabled=AMP)

def train(x,seed=SEED,epochs=3,group_batch=12):
    assert len(x)%3==0
    random.seed(seed);torch.manual_seed(seed);rng=np.random.default_rng(seed)
    model=Detector().to(DEVICE)
    n=len(x)//3
    x=torch.as_tensor(np.ascontiguousarray(x),device=DEVICE,dtype=torch.long)
    groups=[dict(params=[p for p in model.body.parameters() if p.requires_grad],lr=6.e-5),dict(params=model.head.parameters(),lr=6.e-4)]
    opt=torch.optim.AdamW(groups,weight_decay=.02,eps=1e-7,foreach=False)
    steps=math.ceil(n/group_batch)*epochs;warm=max(2,int(steps*.1))
    lr=torch.optim.lr_scheduler.LambdaLR(opt,lambda j:min((j+1)/warm,.10+.9*(1+math.cos(math.pi*max(0,j-warm)/max(1,steps-warm)))/2))
    y=torch.arange(3,device=DEVICE).repeat(group_batch)
    modes=rng.integers(0,3,n)
    for ep in range(epochs):
        model.train();model.body.embeddings.eval()
        for layer in model.body.encoder.layer[:4]:layer.eval()
        order=rng.permutation(n);ids=torch.as_tensor(expand(order),device=DEVICE)
        windows=torch.as_tensor(np.repeat((modes[order]+ep)%3,3),device=DEVICE)
        running=torch.zeros((),device=DEVICE);tic=time.time()
        for j in range(0,len(ids),3*group_batch):
            item=ids[j:j+3*group_batch];win=windows[j:j+3*group_batch]
            opt.zero_grad(set_to_none=True)
            with amp():p=model(x[item,win])
            p=p.float()
            ce=F.cross_entropy(p,y[:len(p)])
            # Ordering is a training-only matched-pair supervision term, never an inference rule.
            z=(p[:,2]-p[:,0]).reshape(-1,3)
            rank=F.softplus(.3+z[:,0]-z[:,2]).mean()
            loss=ce+.14*rank
            loss.backward();torch.nn.utils.clip_grad_norm_(model.parameters(),1.)
            opt.step();lr.step();running+=ce.detach()*len(item)
            if j in [0,3*group_batch*40] and ep==0:
                log('progress',j//(3*group_batch)+1,'sec',round(time.time()-tic,2),'ce',float(ce.detach()),'gpu_peak_MB',round(torch.cuda.max_memory_allocated()/1e6) if DEVICE=='cuda' else 0)
        trloss=float(running/len(x));assert math.isfinite(trloss)
        log('mini epoch',ep+1,'seconds',round(time.time()-tic,2),'train_loss',round(trloss,5))
    return model.eval()

@torch.inference_mode()
def inference(model,inp,check=True):
    model.eval();m=len(inp)
    x=torch.as_tensor(np.ascontiguousarray(inp).reshape(-1,inp.shape[-1]),device=DEVICE,dtype=torch.long)
    # Each sequence attends only to its own tokens. Windows are combined within the same document.
    out=[]
    for a in x.split(48):
        with amp():out.append(model(a).float().cpu().numpy())
    z=np.concatenate(out).reshape(m,3,3).astype('d')
    if check:
        with amp():u=model(x[:1]).float().cpu().numpy()[0]
        assert np.max(np.abs(u-z[0,0]))<.10
    return {'miniH':softmax(z[:,0],axis=1),'miniM':softmax(z.mean(1),axis=1)}
