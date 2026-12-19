"""文件合法性、固定划分和仅训练子集的探索分析。"""
from common import *
import platform
import importlib.metadata
import psutil
from sklearn.model_selection import GroupShuffleSplit
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

def main():
    seed_all()
    x = np.load(DATA/'train_x.npy', allow_pickle=False)
    y = np.load(DATA/'train_y.npy', allow_pickle=False)
    test = np.load(DATA/'test_x.npy', mmap_mode='r', allow_pickle=False)
    assert x.shape == (13673,168,6) and y.shape == (13673,96)
    assert test.shape == (3389,168,6)
    files = {}
    for name,a in [('train_x.npy',x),('train_y.npy',y),('test_x.npy',test)]:
        assert np.isfinite(a).all(), f'Nonfinite: {name}'
        files[name] = {'shape':list(a.shape),'dtype':str(a.dtype),'all_finite':True,'sha256':sha(DATA/name)}
    assert np.isin(x[:,:,4],[-1,0,1]).all() and np.isin(x[:,0,4],[-1,1]).all()
    # 测试集只检查逐元素合法性，不计算分布、相似度或训练-测试去重。
    assert np.isin(test[:,:,4],[-1,0,1]).all() and np.isin(test[:,0,4],[-1,1]).all()
    del test
    hashes = [hashlib.sha256(a.tobytes()).hexdigest() for a in x]
    rounded = [hashlib.sha256(np.round(a,3).tobytes()).hexdigest() for a in x]
    _, groups = np.unique(rounded,return_inverse=True)
    gss = GroupShuffleSplit(n_splits=1, test_size=.2, random_state=SEED)
    tr, rem = next(gss.split(x, groups=groups))
    va0, te0 = next(GroupShuffleSplit(n_splits=1,test_size=.5,random_state=SEED).split(rem,groups=groups[rem]))
    va, te = rem[va0], rem[te0]
    np.savez(ROOT/'results/split_indices.npz',train=tr,validation=va,holdout=te)
    for a,b in [(tr,va),(tr,te),(va,te)]:
        assert not (set(groups[a]) & set(groups[b]))
    mode, age = state_sequence(x[tr])
    xt, yt = x[tr],y[tr]
    desc = {}
    for k in range(6):
        v = xt[:,:,k].reshape(-1)
        desc[f'v{k+1}'] = dict(zip(['min','q01','median','q99','max'], map(float,np.quantile(v,[0,.01,.5,.99,1]))))
    desc['target'] = dict(zip(['min','q01','median','q99','max'],map(float,np.quantile(yt,[0,.01,.5,.99,1]))))
    audit = {'files':files,'exact_duplicate_excess':len(x)-len(set(hashes)),
             'rounded_3dp_duplicate_excess':len(x)-len(set(rounded)),
             'split':{k:len(v) for k,v in [('train',tr),('validation',va),('holdout',te)]},
             'split_method':'GroupShuffleSplit with full-input hashes rounded to 3 decimals; seed=42; no target used',
             'training_only_statistics':desc,
             'training_mode':{'initial_positive_fraction':float((mode[:,0]>0).mean()),
                              'mean_actual_switches':float((mode[:,1:]!=mode[:,:-1]).sum(axis=1).mean()),
                              'mean_nonzero_later_commands':float((xt[:,1:,4]!=0).sum(axis=1).mean())},
             'limitations':['3-decimal full-sequence fingerprints do not establish absence of all possible common-source dependence.',
                            'Outlying finite values retained; no arbitrary clipping or sample removal.',
                            'README says experiment four; PPT and comprehensive report identify this assignment as chapter five.']}
    dump('results/data_audit.json',audit)
    versions = {n:importlib.metadata.version(n) for n in ['numpy','pandas','scipy','scikit-learn','matplotlib','lightgbm','torch','psutil','pillow']}
    env = {'python':sys.version,'executable':sys.executable,'platform':platform.platform(),'processor':platform.processor(),
           'logical_cpu_count':os.cpu_count(),'ram_gib':psutil.virtual_memory().total/2**30,'versions':versions,'seed':SEED}
    try:
        import winreg
        with winreg.OpenKey(winreg.HKEY_LOCAL_MACHINE,r'HARDWARE\DESCRIPTION\System\CentralProcessor\0') as key:
            env['processor']=winreg.QueryValueEx(key,'ProcessorNameString')[0].strip()
    except (ImportError,OSError):
        pass
    import torch
    env.update(torch_cuda_available=torch.cuda.is_available(),torch_cuda_version=torch.version.cuda,
               device=torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'CPU')
    dump('results/environment.json',env)
    pd.DataFrame(desc).T.to_csv(ROOT/'results/training_distributions.csv',encoding='utf-8',index_label='variable')
    plt.rcParams.update({'font.size':10,'figure.dpi':130})
    fig, axs = plt.subplots(2,3,figsize=(11,6))
    for k,ax in enumerate(axs.flat):
        ax.hist(xt[:,:,k].reshape(-1)[::16],bins=50,color='#3678a8'); ax.set_title(f'v{k+1} (training subset)')
    fig.tight_layout(); fig.savefig(ROOT/'figures/01_input_distributions.png'); plt.close(fig)
    fig,axs=plt.subplots(1,2,figsize=(11,3.8))
    axs[0].hist(yt.reshape(-1)[::8],bins=60,color='#3678a8'); axs[0].set(xlabel='Oil temperature (original scale)',ylabel='Count')
    q=np.quantile(yt,[.1,.5,.9],axis=0); h=np.arange(1,97)
    axs[1].fill_between(h,q[0],q[2],alpha=.2);axs[1].plot(h,q[1]);axs[1].set(xlabel='Forecast hour',ylabel='Target median and 10-90% range')
    fig.tight_layout();fig.savefig(ROOT/'figures/02_target_profile.png');plt.close(fig)
    selected=np.sort(tr)[:3]
    fig,axs=plt.subplots(3,2,figsize=(11,8))
    for row,i in enumerate(selected):
        st,_=state_sequence(x[i:i+1]); ax=axs[row,0]
        for k in [0,1,3]:ax.plot(np.arange(-71,97),x[i,:,k],label=f'v{k+1}',alpha=.65)
        ax.plot(np.arange(-71,97),st[0],label='mode',color='black');ax.axvline(0,color='gray',ls='--');ax.legend(ncol=4,fontsize=8);ax.set_title(f'Train sample {i}: effective plans')
        axs[row,1].plot(h,y[i]);axs[row,1].set_title('Future oil temperature');axs[row,1].set_xlabel('Forecast hour')
    fig.tight_layout();fig.savefig(ROOT/'figures/03_training_examples.png');plt.close(fig)
    # 功能检查：模式延续与时间对齐，以及特征不依赖批次中的其他样本。
    toy=np.zeros((1,168,6),np.float32);toy[0,0,4]=1;toy[0,10,4]=-1
    st,ag=state_sequence(toy);assert (st[0,:10]==1).all() and (st[0,10:]==-1).all() and ag[0,10]==0
    f,names=tree_features(x[tr[:2]])
    alone,_=tree_features(x[tr[:1]])
    assert np.array_equal(f[:96],alone)
    assert np.array_equal(f[:96,:6],x[tr[0],72:])
    suffix=x[tr[:1]].copy();suffix[:,100:,:]=0
    fs,_=tree_features(suffix);assert np.array_equal(alone[:28],fs[:28])
    dump('results/functional_checks.json',{'mode_forward_fill':True,'target_row_alignment':True,'batch_independent_features':True,'prefix_causal_features':True,'feature_count':len(names)})
    print(json.dumps(audit,ensure_ascii=False,indent=2),flush=True)

if __name__=='__main__':main()
