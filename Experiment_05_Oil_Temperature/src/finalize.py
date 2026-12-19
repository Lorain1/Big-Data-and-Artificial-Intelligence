"""冻结选择、一次内部测试评估、全量重训，以及正式预测。"""
from common import *
import time
import gc
import pandas as pd
from predict import load_predictor,generate

def main():
    cfg=read('configs/experiment.json');sel=read('results/selection.json');chosen=sel['selected']
    records=read('results/model_comparison.json');record=next(r for r in records if r['version']==chosen)
    x=np.load(DATA/'train_x.npy');y=np.load(DATA/'train_y.npy',mmap_mode='r');sp=load_split()
    # 冻结选择文件的指纹，明确内部测试不能反向参与模型选择。
    selection_hash=sha(ROOT/'results/selection.json')
    if not (ROOT/'results/holdout_metrics.json').exists():
        te=sp['holdout'];t=time.perf_counter()
        if chosen=='V1':
            import lightgbm as lgb
            model=lgb.Booster(model_str=(ROOT/'models/V1_lightgbm.txt').read_text(encoding='utf-8'))
            f,_=tree_features(x[te]);p=model.predict(f,num_threads=cfg['threads']).reshape(-1,96)
            del f,model
        else:
            from models import torch_setup,OilGRU,gru_predict,torch
            device=torch_setup();c=cfg['gru'];model=OilGRU(c['hidden_size'],c['head_size']).to(device)
            model.load_state_dict(torch.load(ROOT/'models/V2_gru.pt',map_location=device,weights_only=True))
            z=np.load(ROOT/'models/V2_scaler.npz');s={k:z[k] for k in z.files}
            p=gru_predict(model,x[te],s,device);del model
        inference=time.perf_counter()-t
        np.save(ROOT/'results/holdout_predictions.npy',p)
        dump('results/holdout_metrics.json',{'model':chosen,'sample_count':len(te),'selection_sha256':selection_hash,
              'evaluation_stage':'pre_refit_model_only','inference_including_features_seconds':inference,**metrics(y[te],p)})
        print('HOLDOUT',read('results/holdout_metrics.json'),flush=True)
        del p;gc.collect()
    else:
        assert read('results/holdout_metrics.json')['selection_sha256']==selection_hash
    seed_all();t=time.perf_counter()
    if chosen=='V1':
        import lightgbm as lgb
        params=dict(cfg['tree']);params.pop('early_stopping_rounds');params['n_estimators']=record['best_iteration']
        f,names=tree_features(x)
        model=lgb.LGBMRegressor(**params,random_state=SEED,n_jobs=cfg['threads'],verbosity=-1,deterministic=True,force_col_wise=True)
        model.fit(f,np.asarray(y).reshape(-1))
        (ROOT/'models/final_lightgbm.txt').write_text(model.booster_.model_to_string(),encoding='utf-8')
        meta={'selected':chosen,'training_samples':len(x),'fixed_iterations':record['best_iteration'],'feature_names':names,
              'target_scaling':'none','refit_training_seconds_including_features':time.perf_counter()-t}
        del f,model;gc.collect()
    else:
        from models import torch_setup,OilGRU,fit_scaler,transform,torch
        device=torch_setup();c=cfg['gru'];s=fit_scaler(x,np.asarray(y));np.savez(ROOT/'models/final_scaler.npz',**s)
        tx=torch.from_numpy(transform(x,s));ty=torch.from_numpy(((np.asarray(y)-s['y_mean'])/s['y_std']).copy())
        loader=torch.utils.data.DataLoader(torch.utils.data.TensorDataset(tx,ty),batch_size=c['batch_size'],shuffle=True,
                                         generator=torch.Generator().manual_seed(SEED),num_workers=0)
        model=OilGRU(c['hidden_size'],c['head_size']).to(device)
        opt=torch.optim.AdamW(model.parameters(),lr=c['learning_rate'],weight_decay=c['weight_decay']);hist=[]
        for epoch in range(1,record['best_epoch']+1):
            model.train();total=0;count=0;et=time.perf_counter()
            for bx,by in loader:
                bx,by=bx.to(device),by.to(device);opt.zero_grad(set_to_none=True)
                loss=torch.nn.functional.l1_loss(model(bx),by);loss.backward();torch.nn.utils.clip_grad_norm_(model.parameters(),1.);opt.step()
                total+=float(loss.detach().cpu())*len(bx);count+=len(bx)
            hist.append({'epoch':epoch,'train_mae':total/count*float(s['y_std']),'seconds':time.perf_counter()-et})
            print(f'FINAL GRU epoch={epoch}/{record["best_epoch"]} MAE={hist[-1]["train_mae"]:.5f}',flush=True)
        torch.save(model.state_dict(),ROOT/'models/final_gru.pt')
        pd.DataFrame(hist).to_csv(ROOT/'results/final_training_history.csv',index=False)
        meta={'selected':chosen,'training_samples':len(x),'fixed_epochs':record['best_epoch'],'target_scaling':'train-fitted scalar mean/std; inverted at inference',
              'refit_training_seconds_including_features':time.perf_counter()-t}
        del tx,ty,model,loader;gc.collect()
    meta.update(selection_sha256=selection_hash,hidden_test_score=None,seed=SEED,
                evaluation_note='Internal holdout score belongs to pre-refit model, not this all-data refit model.')
    dump('models/final_metadata.json',meta)
    # 验证最终保存的推理器与批次顺序无关；使用有标签数据输入，不分析测试分布。
    predictor=load_predictor();probe=x[sp['validation'][:3]]
    a=predictor(probe);b=np.concatenate([predictor(probe[i:i+1]) for i in range(3)])
    c=predictor(probe[::-1].copy())[::-1]
    np.testing.assert_allclose(a,b,atol=2e-5,rtol=1e-6);np.testing.assert_allclose(a,c,atol=2e-5,rtol=1e-6)
    checks=read('results/functional_checks.json');checks.update(final_predictor_batch_independent=True,final_predictor_order_independent=True)
    dump('results/functional_checks.json',checks)
    t=time.perf_counter();checks=generate(ROOT/'submission.csv');seconds=time.perf_counter()-t
    checks['full_submission_inference_and_write_seconds']=seconds
    dump('results/submission_checks.json',checks)
    print('SUBMISSION',checks,flush=True)

if __name__=='__main__':main()
