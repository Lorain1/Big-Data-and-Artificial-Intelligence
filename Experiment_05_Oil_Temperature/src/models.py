from common import *
import torch
from torch import nn

class OilGRU(nn.Module):
    """顺序处理168条计划，后96个隐藏状态逐时输出；不输入任何油温标签。"""
    def __init__(self, hidden_size=32,head_size=16):
        super().__init__()
        self.gru=nn.GRU(8,hidden_size,batch_first=True)
        self.head=nn.Sequential(nn.Linear(hidden_size,head_size),nn.SiLU(),nn.Linear(head_size,1))
        self.direct=nn.Linear(8,1)

    def forward(self,x):
        h,_=self.gru(x)
        return (self.head(h[:,72:])+self.direct(x[:,72:])).squeeze(-1)

def torch_setup():
    seed_all();torch.manual_seed(SEED)
    torch.set_num_threads(read('configs/experiment.json')['threads'])
    if torch.cuda.is_available():torch.cuda.manual_seed_all(SEED)
    torch.use_deterministic_algorithms(True)
    torch.backends.cudnn.benchmark=False
    return torch.device('cuda' if torch.cuda.is_available() else 'cpu')

def fit_scaler(x,y):
    a=sequence_features(x)
    return {'x_mean':a.mean(axis=(0,1),dtype=np.float64).astype(np.float32),
            'x_std':np.maximum(a.std(axis=(0,1),dtype=np.float64),1e-6).astype(np.float32),
            'y_mean':np.float32(y.mean(dtype=np.float64)),
            'y_std':np.float32(max(y.std(dtype=np.float64),1e-6))}

def transform(x,s):
    return ((sequence_features(x)-s['x_mean'])/s['x_std']).astype(np.float32)

def gru_predict(model,x,s,device,batch_size=128):
    model.eval();out=[]
    with torch.inference_mode():
        for k in range(0,len(x),batch_size):
            a=torch.from_numpy(transform(x[k:k+batch_size],s)).to(device)
            out.append(model(a).cpu().numpy()*s['y_std']+s['y_mean'])
    return np.concatenate(out)
