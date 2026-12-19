"""只访问训练/验证目标。模型选择冻结后，finalize.py才读取内部测试目标。"""
from common import *
import time
import gc
import pandas as pd
import lightgbm as lgb
from models import *

def main():
    cfg=read('configs/experiment.json');seed_all()
    x=np.load(DATA/'train_x.npy'); y=np.load(DATA/'train_y.npy',mmap_mode='r')
    sp=load_split();tr,va=sp['train'],sp['validation'];records=[]
    t=time.perf_counter(); f,names=tree_features(x[tr]);fv,_=tree_features(x[va])
    feature_seconds=time.perf_counter()-t
    params=dict(cfg['tree']);pat=params.pop('early_stopping_rounds')
    model=lgb.LGBMRegressor(**params,random_state=SEED,n_jobs=cfg['threads'],verbosity=-1,deterministic=True,force_col_wise=True)
    history={};t=time.perf_counter()
    model.fit(f,y[tr].reshape(-1),eval_set=[(fv,y[va].reshape(-1))],eval_metric='l1',
              callbacks=[lgb.early_stopping(pat,verbose=False),lgb.record_evaluation(history),lgb.log_evaluation(50)])
    seconds=time.perf_counter()-t;t=time.perf_counter();p=model.predict(fv).reshape(len(va),96)
    infer=time.perf_counter()-t
    # Windows下底层C文件接口可能不支持中文路径，用Python读写模型文本。
    (ROOT/'models/V1_lightgbm.txt').write_text(model.booster_.model_to_string(),encoding='utf-8')
    np.save(ROOT/'results/V1_validation_predictions.npy',p)
    pd.DataFrame({'feature':names,'gain':model.booster_.feature_importance(importance_type='gain')}).sort_values('gain',ascending=False).to_csv(ROOT/'results/V1_feature_importance.csv',index=False)
    r={'version':'V1','model':'LightGBM','best_iteration':model.best_iteration_,'training_seconds':seconds,'feature_seconds':feature_seconds,'validation_inference_seconds':infer,'feature_count':len(names),**metrics(y[va],p)}
    records.append(r);dump('results/model_comparison.json',records);dump('results/V1_history.json',history)
    print('V1',r,flush=True);del f,fv,model,p;gc.collect()
    device=torch_setup();gcfg=cfg['gru'];s=fit_scaler(x[tr],y[tr]);np.savez(ROOT/'models/V2_scaler.npz',**s)
    tx=torch.from_numpy(transform(x[tr],s));ty=torch.from_numpy(((y[tr]-s['y_mean'])/s['y_std']).copy())
    gen=torch.Generator().manual_seed(SEED)
    loader=torch.utils.data.DataLoader(torch.utils.data.TensorDataset(tx,ty),batch_size=gcfg['batch_size'],shuffle=True,generator=gen,num_workers=0)
    net=OilGRU(gcfg['hidden_size'],gcfg['head_size']).to(device)
    opt=torch.optim.AdamW(net.parameters(),lr=gcfg['learning_rate'],weight_decay=gcfg['weight_decay'])
    lossfn=torch.nn.L1Loss();best=float('inf');best_epoch=0;hist=[];t=time.perf_counter()
    stop='max_epochs'
    for epoch in range(1,gcfg['max_epochs']+1):
        net.train();total=0.;count=0;et=time.perf_counter()
        for bx,by in loader:
            bx,by=bx.to(device),by.to(device);opt.zero_grad(set_to_none=True)
            loss=lossfn(net(bx),by);loss.backward();torch.nn.utils.clip_grad_norm_(net.parameters(),1.)
            opt.step();total+=float(loss.detach().cpu())*len(bx);count+=len(bx)
        p=gru_predict(net,x[va],s,device);vm=metrics(y[va],p)['mae']
        hist.append({'epoch':epoch,'train_mae':total/count*float(s['y_std']),'validation_mae':vm,'seconds':time.perf_counter()-et})
        if vm<best-1e-5:
            best=vm;best_epoch=epoch;torch.save(net.state_dict(),ROOT/'models/V2_gru.pt')
        pd.DataFrame(hist).to_csv(ROOT/'results/V2_training_history.csv',index=False)
        print(f'V2 epoch={epoch} train_MAE={hist[-1]["train_mae"]:.5f} val_MAE={vm:.5f} seconds={hist[-1]["seconds"]:.1f}',flush=True)
        if epoch-best_epoch>=gcfg['patience']:stop='early_stopping';break
        if time.perf_counter()-t>=gcfg['time_budget_seconds']:stop='time_budget';break
    seconds=time.perf_counter()-t
    net.load_state_dict(torch.load(ROOT/'models/V2_gru.pt',map_location=device,weights_only=True))
    t=time.perf_counter();p=gru_predict(net,x[va],s,device);infer=time.perf_counter()-t
    np.save(ROOT/'results/V2_validation_predictions.npy',p)
    r={'version':'V2','model':'GRU','best_epoch':best_epoch,'epochs_run':epoch,'stop_reason':stop,'training_seconds':seconds,'validation_inference_seconds':infer,'device':str(device),**metrics(y[va],p)}
    records.append(r);dump('results/model_comparison.json',records)
    pd.DataFrame(records).to_csv(ROOT/'results/model_comparison.csv',index=False)
    tree,gru=records
    chosen='V1' if tree['mae']<=gru['mae']*1.01 else 'V2'
    dump('results/selection.json',{'selected':chosen,'rule':cfg['selection'],'validation_only':True,'frozen_before_holdout':True,'V3':'Not run: two formal model versions complete; no additional optimization authorized by a clear diagnostic necessity.'})
    print('SELECTION',chosen,records,flush=True)

if __name__=='__main__':main()
