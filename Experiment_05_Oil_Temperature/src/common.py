"""共享数据路径、因果时序特征和评价函数。路径均相对于项目根目录。"""
from pathlib import Path
import os
import sys

ROOT = Path(__file__).resolve().parents[1]
for folder in ['results','figures','models','.cache']:
    (ROOT / folder).mkdir(parents=True,exist_ok=True)
if (ROOT / '.deps').exists():
    sys.path.insert(0, str(ROOT / '.deps'))
os.environ.setdefault('MPLCONFIGDIR', str(ROOT / '.cache' / 'matplotlib'))
os.environ.setdefault('OMP_NUM_THREADS', '4')
os.environ.setdefault('MKL_NUM_THREADS', '4')
import json
import random
import hashlib
import numpy as np

DATA = ROOT / '学生包'
SEED = 42

def dump(path, obj):
    path = ROOT / path
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj, ensure_ascii=False, indent=2, allow_nan=False), encoding='utf-8')

def read(path):
    return json.loads((ROOT / path).read_text(encoding='utf-8'))

def seed_all():
    random.seed(SEED)
    np.random.seed(SEED)

def sha(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as f:
        for block in iter(lambda: f.read(1024 * 1024), b''):
            h.update(block)
    return h.hexdigest()

def state_sequence(x):
    """每个样本独立延续模式；年龄仅表示自观测开始以来的持续步数。"""
    n, t, _ = x.shape
    state = np.empty((n, t), np.float32)
    age = np.zeros((n, t), np.float32)
    state[:, 0] = x[:, 0, 4]
    for k in range(1, t):
        cmd = x[:, k, 4]
        state[:, k] = np.where(cmd != 0, cmd, state[:, k-1])
        age[:, k] = np.where(state[:, k] != state[:, k-1], 0, age[:, k-1] + 1)
    return state, age

def sequence_features(x):
    mode, age = state_sequence(x)
    return np.concatenate([x, mode[..., None], np.log1p(age)[..., None]], axis=2).astype(np.float32)

def tree_features(x):
    """先按样本计算，再展开96小时；所有统计量只沿同一样本的时间轴计算。"""
    n = len(x)
    state, age = state_sequence(x)
    cont = x[:, :, [0, 1, 2, 3, 5]]
    parts, names = [], []
    def add(a, labels):
        if a.ndim == 2:
            a = a[..., None]
        parts.append(a[:, 72:].astype(np.float32))
        names.extend(labels)
    add(x, ['v1','v2','v3','v4','v5_command','v6'])
    add(state, ['mode'])
    add(age, ['observed_mode_age'])
    add(np.broadcast_to(np.arange(168, dtype=np.float32), (n,168)), ['step_offset'])
    for lag in [1, 6]:
        shifted = np.concatenate([np.repeat(cont[:, :1], lag, axis=1), cont[:, :-lag]], axis=1)
        add(shifted, [f'lag{lag}_v{i}' for i in [1,2,3,4,6]])
    cs = np.concatenate([np.zeros((n,1,5), np.float64), np.cumsum(cont, axis=1, dtype=np.float64)], axis=1)
    for w in [6,24,72]:
        end = np.arange(1,169)
        start = np.maximum(0,end-w)
        avg = (cs[:,end]-cs[:,start]) / (end-start)[None,:,None]
        add(avg, [f'mean{w}_v{i}' for i in [1,2,3,4,6]])
    for tau in [12,48]:
        a = np.float32(1-np.exp(-1/tau))
        smooth = np.empty_like(cont)
        smooth[:,0] = cont[:,0]
        for t in range(1,168):
            smooth[:,t] = (1-a)*smooth[:,t-1]+a*cont[:,t]
        add(smooth, [f'ewm{tau}_v{i}' for i in [1,2,3,4,6]])
    for pos, label in [(0,'initial_mode'),(71,'mode_at_now')]:
        add(np.broadcast_to(state[:,pos:pos+1], (n,168)), [label])
    add(x[:,:,0]*x[:,:,1], ['load_cooling'])
    add(x[:,:,0]*state, ['load_mode'])
    add(x[:,:,0]**2, ['load_squared'])
    features = np.concatenate(parts, axis=2)
    return features.reshape(n*96,-1), names

def metrics(y, p):
    err = np.asarray(p, np.float64)-np.asarray(y, np.float64)
    out = {'mae':float(np.abs(err).mean()), 'rmse':float(np.sqrt((err**2).mean()))}
    for lo in [0,24,48,72]:
        out[f'mae_{lo+1}_{lo+24}'] = float(np.abs(err[:,lo:lo+24]).mean())
    return out

def load_split():
    z = np.load(ROOT / 'results/split_indices.npz')
    return {k:z[k] for k in z.files}
