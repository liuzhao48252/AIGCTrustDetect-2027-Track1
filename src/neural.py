from data import *
os.environ['CUBLAS_WORKSPACE_CONFIG']=':4096:8'
from models import assemble
import argparse,random,torch
from torch import nn
from torch.nn import functional as F
from sklearn.preprocessing import StandardScaler
from scipy.special import softmax
GPU=torch.cuda.is_available()
DEVICE='cuda' if GPU else 'cpu'
torch.set_num_threads(2)
torch.set_num_interop_threads(1)
torch.use_deterministic_algorithms(True)
torch.backends.cudnn.benchmark=False
torch.backends.cudnn.deterministic=True
torch.backends.cuda.matmul.allow_tf32=False
torch.backends.cudnn.allow_tf32=False
if GPU:torch.cuda.set_per_process_memory_fraction(.50,0)

class Detector(nn.Module):
    def __init__(self,n,series):
        super().__init__()
        self.series=series
        self.tab=nn.Sequential(nn.Dropout(.12),nn.Linear(n,256,bias=False),nn.BatchNorm1d(256),nn.SiLU(),
            nn.Dropout(.38),nn.Linear(256,128,bias=False),nn.BatchNorm1d(128),nn.SiLU())
        if series:
            self.cnn=nn.Sequential(nn.Conv1d(90,96,1,bias=False),nn.BatchNorm1d(96),nn.SiLU(),
                nn.Conv1d(96,80,3,padding=1,bias=False),nn.BatchNorm1d(80),nn.SiLU(),nn.Dropout1d(.15),
                nn.Conv1d(80,64,3,padding=1,bias=False),nn.BatchNorm1d(64),nn.SiLU())
            self.fuse=nn.Sequential(nn.BatchNorm1d(256),nn.Dropout(.20),nn.Linear(256,112,bias=False),nn.BatchNorm1d(112),nn.SiLU())
        self.head=nn.Sequential(nn.Dropout(.27),nn.Linear(240 if series else 128,80,bias=False),nn.BatchNorm1d(80),nn.SiLU(),nn.Dropout(.2),nn.Linear(80,3))
    def forward(self,x,b):
        feat=self.tab(x)
        if self.series:
            v=self.cnn(b)
            y=torch.cat([v.mean(-1),v.max(-1).values,v[:,:,:6].mean(-1),v[:,:,-6:].mean(-1)],dim=1)
            feat=torch.cat([feat,self.fuse(y)],dim=1)
        return self.head(feat)

def edit_features(d):
    a=np.load(d/'edit.npy',mmap_mode='r')
    summary=[]
    for i in range(0,len(a),512):
        u=a[i:i+512].astype('f')
        summary.append(np.column_stack([u.mean(1),u.std(1),u.min(1),u.max(1),u[:,:6].mean(1),u[:,-6:].mean(1)]))
    return np.vstack(summary)

NNSET={'editB':(5939,True,.20)}
