"""Stage 3 fixed boosting screening on Stage 2 frozen folds. No test prediction.
Run bundled Python: python -X utf8 03_model_screening.py
Libraries isolated in .stage3_deps. Completed jobs are checkpointed and reusable.
"""
from pathlib import Path
import sys
ROOT=Path(__file__).resolve().parent
sys.path.insert(0,str(ROOT/'.stage3_deps'))
import argparse, hashlib, importlib.util, json, time, traceback
import numpy as np
import pandas as pd

MODELS={'CatBoost':['F0','F1','F2','F3','F4','F5'],'LightGBM':['F1','F3','F4','F5'],'XGBoost':['F1','F3','F5']}
TARGETS=['target_output','target_duration']
MONTHS=['2024-08','2024-09','2024-10']
THREADS=4

def log(x): print(x,flush=True)
def sha(p): return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def save(df,path): df.to_csv(path,index=False,encoding='utf-8-sig'); return df

def load_stage2(root):
    spec=importlib.util.spec_from_file_location('stage2',root/'02_feature_validation.py')
    mod=importlib.util.module_from_spec(spec); spec.loader.exec_module(mod); return mod


def feature_sets(groups):
    compact=[]
    for i in range(1,17):
        c=f'process_f{i:02d}'; compact.append(c+'_latest')
        for h in [6,24,72]:
            compact.extend(f'{c}_{h}h_{s}' for s in ['mean','std','min','max','median','last_minus_first','slope_per_hour'])
    compact += ['minutes_since_latest_process','latest_process_zero_count','latest_sync_zero_state','past_24h_sync_zero_hours','past_72h_sync_zero_hours','hours_since_last_sync_zero']
    assert len(compact)==358 and len(set(compact))==358 and set(compact)<=set(groups['PROCESS'])
    b,h,p,e=[groups[g] for g in ['BASE','HISTORY','PROCESS','EVENT']]
    return {'F0':b,'F1':b+h,'F2':b+p,'F3':b+h+p,'F4':b+h+p+e,'F5':b+h+compact},compact


def prepare(xtrain,xvalid,columns):
    """Constant selection and category vocabulary read training data only."""
    tr=xtrain[columns].copy(); va=xvalid[columns].copy()
    dropped=[c for c in columns if tr[c].nunique(dropna=True)<=1]
    tr=tr.drop(columns=dropped); va=va.drop(columns=dropped)
    vocab={}
    if 'line_id' in tr:
        vocab={v:i for i,v in enumerate(sorted(tr.line_id.dropna().unique()))}
        tr['line_id']=tr.line_id.map(vocab).fillna(-1)
        va['line_id']=va.line_id.map(vocab).fillna(-1)
    tr=tr.astype(np.float32); va=va.astype(np.float32)
    assert not np.isinf(tr.to_numpy()).any() and not np.isinf(va.to_numpy()).any()
    return tr,va,dropped,vocab


def fit_model(kind,x,y,v,yv):
    if kind=='CatBoost':
        from catboost import CatBoostRegressor
        params=dict(loss_function='MAE',eval_metric='MAE',iterations=3000,learning_rate=.03,depth=6,l2_leaf_reg=5,random_seed=42,od_type='Iter',od_wait=150,verbose=False,thread_count=THREADS,allow_writing_files=False)
        m=CatBoostRegressor(**params); m.fit(x,y,eval_set=(v,yv),use_best_model=True)
        best=m.get_best_iteration()+1; pred=m.predict(v); pt=m.predict(x)
        imp=m.get_feature_importance(); imptype='PredictionValuesChange'
    elif kind=='LightGBM':
        import lightgbm as lgb
        params=dict(objective='regression_l1',metric='l1',n_estimators=3000,learning_rate=.03,num_leaves=31,min_child_samples=30,subsample=.9,subsample_freq=1,colsample_bytree=.7,reg_lambda=1.,random_state=42,n_jobs=THREADS,verbosity=-1,deterministic=True,force_col_wise=True)
        m=lgb.LGBMRegressor(**params)
        m.fit(x,y,eval_set=[(v,yv)],eval_metric='l1',callbacks=[lgb.early_stopping(150,verbose=False)])
        best=m.best_iteration_; pred=m.predict(v,num_iteration=best); pt=m.predict(x,num_iteration=best)
        imp=m.booster_.feature_importance(importance_type='gain',iteration=best); imptype='gain'
    else:
        from xgboost import XGBRegressor
        params=dict(objective='reg:absoluteerror',eval_metric='mae',n_estimators=3000,learning_rate=.03,max_depth=6,min_child_weight=10,subsample=.9,colsample_bytree=.7,reg_lambda=5.,reg_alpha=.1,tree_method='hist',random_state=42,n_jobs=THREADS,early_stopping_rounds=150)
        m=XGBRegressor(**params); m.fit(x,y,eval_set=[(v,yv)],verbose=False)
        best=m.best_iteration+1; pred=m.predict(v,iteration_range=(0,best)); pt=m.predict(x,iteration_range=(0,best))
        # Slice away trees after early-stopping optimum for consistent attribution.
        gain=m.get_booster()[:best].get_score(importance_type='total_gain')
        imp=np.array([gain.get(c,0.) for c in x.columns]); imptype='total_gain'
    return pred,pt,int(best),np.asarray(imp,float),params,imptype


def main(root):
    started=time.monotonic(); out=root/'stage3_tables'; out.mkdir(exist_ok=True)
    cache=root/'stage3_checkpoints'; cache.mkdir(exist_ok=True)
    s2=load_stage2(root)
    groups=json.loads((root/'stage2_tables/feature_sets.json').read_text(encoding='utf8'))['groups']
    sets,compact=feature_sets(groups)
    (out/'feature_sets.json').write_text(json.dumps(dict(sets=sets,PROCESS_COMPACT=compact),indent=2),encoding='utf8')
    source_manifest=json.loads((root/'stage2_tables/run_manifest.json').read_text(encoding='utf8'))['source_sha256']
    assert all(sha(root/n)==v for n,v in source_manifest.items()),'Raw data changed'
    full=pd.read_csv(root/'features_train.csv.gz',index_col='row_index')
    samples=pd.read_csv(root/'samples_train.csv',parse_dates=['reference_time'])
    history=pd.read_csv(root/'history.csv',parse_dates=['reference_time','end_time'])
    process=pd.read_csv(root/'process_hourly.csv',parse_dates=['timestamp'])
    events=pd.read_csv(root/'event_records.csv',parse_dates=['event_time'])
    folds=[s2.build_frozen_validation_fold(samples,history,m) for m in MONTHS]
    assert full.index.tolist()==samples.index.tolist()
    assert full.columns.tolist()==[c for cols in groups.values() for c in cols]
    log('Re-running Stage 2 time leakage tests before ANY model fit...')
    tests,_=s2.run_time_tests(samples,process,events,history,full,groups,folds)
    savedvals={}; prepared={}; drop_records=[]
    try:
        for fold in folds:
            month=fold['month']; val=fold['validation']; fit=fold['train']
            xval=pd.read_csv(root/'stage2_features'/f'frozen_validation_{month}.csv.gz',index_col='row_index')
            assert xval.index.tolist()==val.index.tolist()
            regenerated=s2.build_history_features(val[s2.KEYS],fold['pool'])
            assert set(regenerated.columns)==set(groups['HISTORY'])
            regenerated=regenerated[groups['HISTORY']]
            pd.testing.assert_frame_equal(xval[groups['HISTORY']],regenerated,check_names=False,check_dtype=False,atol=1e-8,rtol=1e-8)
            pd.testing.assert_frame_equal(xval.drop(columns=groups['HISTORY']),full.loc[val.index].drop(columns=groups['HISTORY']),check_names=False,check_dtype=False,atol=1e-8,rtol=1e-8)
            savedvals[month]=xval
            for fs,cols in sets.items():
                x,v,dropped,vocab=prepare(full.loc[fit.index],xval,cols)
                # Mutating validation values must not change selected columns/vocabulary.
                changed=xval.copy(); changed['year']=9999; changed['line_id']='UNSEEN'
                x2,_,drop2,vocab2=prepare(full.loc[fit.index],changed,cols)
                pd.testing.assert_frame_equal(x,x2); assert dropped==drop2 and vocab==vocab2
                prepared[month,fs]=(x,v)
                for c in dropped: drop_records.append(dict(month=month,feature_set=fs,feature=c,reason='training_nonmissing_unique<=1'))
        tests=pd.concat([tests,pd.DataFrame([dict(test='TEST 10 saved frozen matrices match regenerated sources',status='PASS',detail='3 folds, complete history block and all nonhistory values verified'),dict(test='TEST 11 train-only constant selection and category vocabulary',status='PASS',detail='validation mutation does not affect training preprocessing')])],ignore_index=True)
    except Exception as exc:
        tests=pd.concat([tests,pd.DataFrame([dict(test='Stage 3 artifact/preprocessing checks',status='FAIL',detail=repr(exc))])],ignore_index=True)
    save(tests,out/'leakage_tests.csv')
    if not tests.status.eq('PASS').all():
        (root/'stage3_report.md').write_text('# LEAKAGE TEST FAIL: STOP\n\n'+s2.md(tests),encoding='utf8')
        raise AssertionError('Leakage tests FAILED; no model experiments permitted')
    log(f'Leakage tests {len(tests)}/{len(tests)} PASS. PROCESS_COMPACT={len(compact)}; F5={len(sets["F5"])}.')
    save(pd.DataFrame(drop_records),out/'constant_columns_removed.csv')
    versions={}; available={}; failures=[]
    for kind,module in [('CatBoost','catboost'),('LightGBM','lightgbm'),('XGBoost','xgboost')]:
        try:
            lib=__import__(module); versions[kind]=lib.__version__; available[kind]=True
        except Exception as exc:
            available[kind]=False; failures.append(dict(model=kind,error=repr(exc))); log(f'{kind} unavailable: {exc}')
    log('Installed versions: '+str(versions))
    # Fingerprint prevents mixing results across changed data/feature implementations.
    artifact_paths=[root/'02_feature_validation.py',root/'features_train.csv.gz',*[root/'stage2_features'/f'frozen_validation_{m}.csv.gz' for m in MONTHS]]
    artifact_hashes={str(p.relative_to(root)):sha(p) for p in artifact_paths}
    signature=hashlib.sha256(json.dumps(dict(artifacts=artifact_hashes,sets=sets,versions=versions,seed=42,rounds=3000,early_stopping=150,configuration_version=1),sort_keys=True).encode()).hexdigest()
    manifest=dict(versions=versions,source_sha256=source_manifest,artifact_sha256=artifact_hashes,signature=signature,seed=42,threads=THREADS,PROCESS_COMPACT=len(compact),early_stopping_rounds=150,selection='pooled OOF then mean then October then population std; no Sequential',validation_used_for_early_stopping=True)
    (out/'run_manifest.json').write_text(json.dumps(manifest,indent=2),encoding='utf8')
    records=[]; longpred=[]; imps=[]; job=0; total=sum(len(v) for k,v in MODELS.items() if available[k])*6
    for kind,features in MODELS.items():
        if not available[kind]: continue
        for fs in features:
            for fold in folds:
                month=fold['month']; fit=fold['train']; val=fold['validation']; x,v=prepared[month,fs]
                for target in TARGETS:
                    job+=1; stem=f'{kind}_{fs}_{month}_{target}'; jp=cache/(stem+'.json'); pp=cache/(stem+'_pred.csv'); ip=cache/(stem+'_importance.csv')
                    if jp.exists() and pp.exists() and ip.exists() and json.loads(jp.read_text())['signature']==signature:
                        record=json.loads(jp.read_text()); pred=pd.read_csv(pp); imp=pd.read_csv(ip); log(f'[{job}/{total}] resume {stem}: WMAPE={record["wmape"]:.5f}')
                    else:
                        log(f'[{job}/{total}] FIT {stem}, rows={len(x)}, features={x.shape[1]}')
                        tic=time.monotonic()
                        try:
                            pv,pt,best,importance,params,itype=fit_model(kind,x,fit[target],v,val[target])
                        except Exception as exc:
                            failures.append(dict(model=kind,feature_set=fs,month=month,target=target,error=repr(exc)))
                            save(pd.DataFrame(failures),out/'experiment_failures.csv'); raise
                        runtime=time.monotonic()-tic
                        mae=float(np.mean(np.abs(pv-val[target].to_numpy()))); trainmae=float(np.mean(np.abs(pt-fit[target].to_numpy())))
                        record=dict(signature=signature,model=kind,feature_set=fs,month=month,target=target,wmape=s2.wmape(val[target],pv),MAE=mae,training_MAE=trainmae,train_validation_gap=mae-trainmae,best_iteration=best,train_rows=len(x),validation_rows=len(v),n_features=x.shape[1],runtime_seconds=runtime,objective=params.get('loss_function',params.get('objective')),params=params)
                        pred=pd.DataFrame(dict(sample_id=val.sample_id.to_numpy(),month=month,model=kind,feature_set=fs,target=target,y_true=val[target].to_numpy(),prediction=pv))
                        weight=importance/importance.sum()*100 if importance.sum()>0 else importance
                        imp=pd.DataFrame(dict(model=kind,feature_set=fs,month=month,target=target,feature=x.columns,importance=importance,normalized_importance=weight,importance_type=itype))
                        save(pred,pp); save(imp,ip); jp.write_text(json.dumps(record,indent=2),encoding='utf8')
                        log(f'[{job}/{total}] DONE {stem}: WMAPE={record["wmape"]:.5f}, best trees={best}, seconds={runtime:.1f}')
                    records.append(record); longpred.append(pred); imps.append(imp)
                    save(pd.DataFrame([{k:v for k,v in r.items() if k not in ['params','signature']} for r in records]),out/'model_feature_screening.csv')
    save(pd.DataFrame(failures,columns=['model','feature_set','month','target','error']),out/'experiment_failures.csv')
    if not records: raise RuntimeError('No model libraries available')
    assert all(sha(root/n)==v for n,v in source_manifest.items())
    # Complete ablations only for the most stable model family, fixed parameters.
    rr=pd.DataFrame(records)
    common=rr[rr.feature_set.isin(['F1','F3','F5'])].pivot(index=['model','feature_set','month'],columns='target',values='wmape').reset_index()
    common['score']=np.maximum(0,100*(1-.5*common.target_output-.5*common.target_duration))
    stab=common.groupby(['model','feature_set']).score.std(ddof=0).groupby('model').mean()
    stable=stab.sort_values().index[0]
    missing=[f for f in ['F0','F1','F2','F3','F4','F5'] if f not in MODELS[stable]]
    if missing:
        MODELS[stable].extend(missing)
        log(f'Most stable family on common F1/F3/F5 is {stable}; completing fixed ablations {missing}. Existing jobs will be resumed.')
        return main(root)
    summarize(root,out,s2,samples,rr,pd.concat(longpred,ignore_index=True),pd.concat(imps,ignore_index=True),sets,tests,versions,time.monotonic()-started)


def summarize(root,out,s2,samples,records,pred,imps,sets,tests,versions,elapsed):
    # Retain baseline predictions and independently recompute pooled OOF metrics.
    b=pd.read_csv(root/'stage2_tables/frozen_baseline_validation_predictions.csv')
    b=b[b.method.isin(['B0_global_median','B2_all_last100'])].merge(samples[['sample_id',*TARGETS]],on='sample_id',validate='many_to_one')
    bl=[]
    for target,pc in zip(TARGETS,['pred_output','pred_duration']):
        bl.append(pd.DataFrame(dict(sample_id=b.sample_id,month=b.month,model='Baseline',feature_set=b.method,target=target,y_true=b[target],prediction=b[pc])))
    allpred=pd.concat([pred,*bl],ignore_index=True)
    targets=[]; joint=[]; foldmetrics=[]; oof=[]
    for (model,fs),g in allpred.groupby(['model','feature_set']):
        wide=g.pivot(index=['sample_id','month'],columns='target',values=['y_true','prediction'])
        wide.columns=['y_output' if a=='y_true' and t=='target_output' else 'y_duration' if a=='y_true' else 'pred_output' if t=='target_output' else 'pred_duration' for a,t in wide.columns]
        wide=wide.reset_index(); wide['model']=model; wide['feature_set']=fs
        assert len(wide)==934 and not wide[['y_output','y_duration','pred_output','pred_duration']].isna().any().any()
        assert set(wide.month)==set(MONTHS)
        oof.append(wide)
        pooled={}; month_score={}
        for target,truth,pcol in [('target_output','y_output','pred_output'),('target_duration','y_duration','pred_duration')]:
            monthw={m:s2.wmape(w[truth],w[pcol]) for m,w in wide.groupby('month')}
            pooled[target]=s2.wmape(wide[truth],wide[pcol])
            targets.append(dict(model=model,feature_set=fs,target=target,Aug_WMAPE=monthw[MONTHS[0]],Sep_WMAPE=monthw[MONTHS[1]],Oct_WMAPE=monthw[MONTHS[2]],Mean_WMAPE=np.mean(list(monthw.values())),Std_WMAPE=np.std(list(monthw.values()),ddof=0),Pooled_OOF_WMAPE=pooled[target]))
        for month,w in wide.groupby('month'):
            wo=s2.wmape(w.y_output,w.pred_output); wd=s2.wmape(w.y_duration,w.pred_duration)
            sc=s2.competition_score(w.y_output,w.pred_output,w.y_duration,w.pred_duration); month_score[month]=sc
            foldmetrics.append(dict(model=model,feature_set=fs,month=month,WMAPE_output=wo,WMAPE_duration=wd,Score=sc,validation_rows=len(w)))
        joint.append(dict(model=model,feature_set=fs,Aug_Score=month_score[MONTHS[0]],Sep_Score=month_score[MONTHS[1]],Oct_Score=month_score[MONTHS[2]],Mean_Score=np.mean(list(month_score.values())),Std_Score=np.std(list(month_score.values()),ddof=0),Pooled_OOF_Score=s2.competition_score(wide.y_output,wide.pred_output,wide.y_duration,wide.pred_duration),Pooled_output_WMAPE=pooled['target_output'],Pooled_duration_WMAPE=pooled['target_duration']))
    joint=pd.DataFrame(joint).sort_values(['Pooled_OOF_Score','Mean_Score','Oct_Score','Std_Score'],ascending=[False,False,False,True]).reset_index(drop=True)
    targets=pd.DataFrame(targets).sort_values(['target','Pooled_OOF_WMAPE','Mean_WMAPE','Oct_WMAPE','Std_WMAPE']).reset_index(drop=True)
    save(targets,out/'target_model_ranking.csv'); foldscores=save(pd.DataFrame(foldmetrics),out/'fold_joint_scores.csv')
    best=joint[joint.model.ne('Baseline')].iloc[0]
    win={t:targets[(targets.target==t)&targets.model.ne('Baseline')].iloc[0] for t in TARGETS}
    safe={t:targets[(targets.target==t)&targets.model.ne('Baseline')&targets.feature_set.ne('F4')].iloc[0] for t in TARGETS}
    oo=pd.concat(oof,ignore_index=True)
    def combined(winners,label):
        chosen=[]
        for t,col in [('target_output','pred_output'),('target_duration','pred_duration')]:
            w=winners[t]; q=oo[(oo.model==w.model)&(oo.feature_set==w.feature_set)].sort_values('sample_id')
            chosen.append(q)
        assert chosen[0].sample_id.tolist()==chosen[1].sample_id.tolist()
        c=chosen[0].copy(); c['pred_duration']=chosen[1].pred_duration.to_numpy(); c['model']=label; c['feature_set']='separate_targets'
        d={m:s2.competition_score(v.y_output,v.pred_output,v.y_duration,v.pred_duration) for m,v in c.groupby('month')}
        row=dict(model=label,feature_set='separate_targets',Aug_Score=d[MONTHS[0]],Sep_Score=d[MONTHS[1]],Oct_Score=d[MONTHS[2]],Mean_Score=np.mean(list(d.values())),Std_Score=np.std(list(d.values()),ddof=0),Pooled_OOF_Score=s2.competition_score(c.y_output,c.pred_output,c.y_duration,c.pred_duration),Pooled_output_WMAPE=s2.wmape(c.y_output,c.pred_output),Pooled_duration_WMAPE=s2.wmape(c.y_duration,c.pred_duration))
        return c,row
    combo,cr=combined(win,'BEST_SEPARATE_TARGET_COMBINATION'); safecombo,scr=combined(safe,'BEST_SEPARATE_NO_EVENT')
    save(pd.concat([joint,pd.DataFrame([cr,scr])],ignore_index=True),out/'joint_scores.csv')
    save(pd.concat([oo,combo,safecombo],ignore_index=True),root/'stage3_oof_predictions.csv')
    def delta(model,a,b):
        old=joint[(joint.model==model)&(joint.feature_set==a)].iloc[0]; new=joint[(joint.model==model)&(joint.feature_set==b)].iloc[0]
        r=dict(model=model,from_set=a,to_set=b)
        for c in ['Aug_Score','Sep_Score','Oct_Score','Mean_Score','Std_Score','Pooled_OOF_Score','Pooled_output_WMAPE','Pooled_duration_WMAPE']: r['delta_'+c]=new[c]-old[c]
        return r
    event=[]; process=[]
    for model in MODELS:
        present=set(joint.loc[joint.model.eq(model),'feature_set'])
        if {'F3','F4'}<=present:
            r=delta(model,'F3','F4'); ds=[r['delta_'+m+'_Score'] for m in ['Aug','Sep','Oct']]
            # Stable requires majority improvement and no materially negative fold.
            r['verdict']='Stable positive' if sum(v>0 for v in ds)>=2 and min(ds)>=-0.05 and r['delta_Pooled_OOF_Score']>0 else 'Unstable' if max(ds)>0 and min(ds)<0 else 'No useful gain'
            event.append(r)
        if {'F3','F5'}<=present:
            r=delta(model,'F5','F3'); r['interpretation']='positive score delta=Full better; positive std delta=Full less stable'; process.append(r)
    event=save(pd.DataFrame(event),out/'event_ablation.csv'); proc=save(pd.DataFrame(process),out/'process_full_vs_compact.csv')
    # Choose most stable family on common core F1/F3/F5, not incomplete feature coverage.
    stability=joint[joint.model.ne('Baseline')&joint.feature_set.isin(['F1','F3','F5'])].groupby('model').agg(mean_fold_population_std=('Std_Score','mean'),mean_pooled_score=('Pooled_OOF_Score','mean')).reset_index().sort_values(['mean_fold_population_std','mean_pooled_score'],ascending=[True,False])
    save(stability,out/'model_stability.csv'); stable=stability.iloc[0].model
    ab=[]
    for model in dict.fromkeys([stable,'CatBoost']):
        for a,b in [('F0','F1'),('F0','F2'),('F1','F3'),('F3','F4'),('F1','F5')]:
            if {a,b}<=set(joint.loc[joint.model.eq(model),'feature_set']): ab.append(delta(model,a,b))
    ab=save(pd.DataFrame(ab),out/'feature_ablation.csv')
    # Aggregate importance only for selected leading target models; average normalized folds.
    groupmap={c:g for g,cols in json.loads((root/'stage2_tables/feature_sets.json').read_text())['groups'].items() for c in cols}
    group_imp=[]; importance_tables={}
    for target,short in [('target_output','output'),('target_duration','duration')]:
        w=win[target]; q=imps[(imps.target==target)&(imps.model==w.model)&(imps.feature_set==w.feature_set)]
        piv=q.pivot(index='feature',columns='month',values='normalized_importance').reindex(columns=MONTHS).fillna(0)
        fi=pd.DataFrame(dict(feature=piv.index,importance_mean=piv.mean(axis=1),importance_std=piv.std(axis=1,ddof=0))).reset_index(drop=True)
        fi['group']=fi.feature.map(groupmap); fi['model']=w.model; fi['feature_set']=w.feature_set; fi['importance_type']=q.importance_type.iloc[0]
        fi=fi.sort_values('importance_mean',ascending=False).reset_index(drop=True); fi['rank']=np.arange(1,len(fi)+1)
        save(fi,out/f'feature_importance_{short}.csv'); importance_tables[short]=fi.head(30)
        sums=fi.groupby('group').importance_mean.sum()
        for group in ['BASE','HISTORY','PROCESS','EVENT']: group_imp.append(dict(target=target,model=w.model,feature_set=w.feature_set,group=group,importance_pct=float(sums.get(group,0))))
    group_imp=save(pd.DataFrame(group_imp),out/'feature_group_importance.csv')
    warnings=[]
    for model in MODELS:
        for smaller,larger in [('F3','F4'),('F5','F3')]:
            for target in TARGETS:
                a=records[(records.model==model)&(records.feature_set==smaller)&(records.target==target)]
                b=records[(records.model==model)&(records.feature_set==larger)&(records.target==target)]
                if len(a)!=3 or len(b)!=3: continue
                trgain=1-b.training_MAE.mean()/a.training_MAE.mean()
                ta=targets[(targets.model==model)&(targets.feature_set==smaller)&(targets.target==target)].iloc[0]
                tb=targets[(targets.model==model)&(targets.feature_set==larger)&(targets.target==target)].iloc[0]
                dw=tb.Pooled_OOF_WMAPE-ta.Pooled_OOF_WMAPE
                warnings.append(dict(model=model,target=target,from_set=smaller,to_set=larger,training_MAE_relative_reduction=trgain,pooled_WMAPE_change=dw,overfitting_warning=bool(trgain>=.05 and dw>=0)))
    warnings=save(pd.DataFrame(warnings),out/'overfitting_warnings.csv')
    report(root,out,s2,joint,best,win,safe,cr,scr,targets,foldscores,event,proc,ab,stable,stability,importance_tables,group_imp,warnings,tests,sets,versions,elapsed,records)


def report(root,out,s2,joint,best,win,safe,cr,scr,targets,foldscores,event,proc,ab,stable,stability,importance_tables,group_imp,warnings,tests,sets,versions,elapsed,records):
    base=joint[(joint.model=='Baseline')&(joint.feature_set=='B2_all_last100')].iloc[0]
    assert abs(base.Mean_Score-82.8029)<.0001
    improvement=best.Mean_Score-base.Mean_Score
    o,d=win['target_output'],win['target_duration']
    summary=['==============================\nSTAGE 3 SUMMARY\n==============================',
        f'1. Baseline B2_all_last100: Mean={base.Mean_Score:.4f}, Pooled={base.Pooled_OOF_Score:.4f}.',
        f'2. Best same-model: {best.model}/{best.feature_set}; Aug={best.Aug_Score:.4f}, Sep={best.Sep_Score:.4f}, Oct={best.Oct_Score:.4f}, Mean={best.Mean_Score:.4f}, Std={best.Std_Score:.4f}, Pooled={best.Pooled_OOF_Score:.4f}.',
        f'3. Best output: {o.model}/{o.feature_set}; Aug WMAPE={o.Aug_WMAPE:.6f}, Sep={o.Sep_WMAPE:.6f}, Oct={o.Oct_WMAPE:.6f}, Pooled={o.Pooled_OOF_WMAPE:.6f}.',
        f'4. Best duration: {d.model}/{d.feature_set}; Aug WMAPE={d.Aug_WMAPE:.6f}, Sep={d.Sep_WMAPE:.6f}, Oct={d.Oct_WMAPE:.6f}, Pooled={d.Pooled_OOF_WMAPE:.6f}.',
        f'5. Best separate targets: Aug={cr["Aug_Score"]:.4f}, Sep={cr["Sep_Score"]:.4f}, Oct={cr["Oct_Score"]:.4f}, Mean={cr["Mean_Score"]:.4f}, Pooled={cr["Pooled_OOF_Score"]:.4f}.',
        f'6. Feature ablation uses most stable family on common F1/F3/F5: {stable}.\n'+ab[ab.model.eq(stable)][['from_set','to_set','delta_Pooled_OOF_Score','delta_Mean_Score']].to_string(index=False),
        '7. EVENT verdict:\n'+event[['model','verdict','delta_Pooled_OOF_Score']].to_string(index=False)+'\nAll EVENT results remain candidates until publication timing is confirmed.',
        '8. Overfitting warning: '+('YES' if warnings.overfitting_warning.any() else 'NO under declared paired-rule')+f'; flagged comparisons={int(warnings.overfitting_warning.sum())}. Training/validation MAE and gaps saved.',
        f'9. Leakage tests: {len(tests)}/{len(tests)} PASS before training.',
        f'10. Stage 4 no-EVENT candidates: Output={safe["target_output"].model}/{safe["target_output"].feature_set}; Duration={safe["target_duration"].model}/{safe["target_duration"].feature_set}.',
        f'11. Boosting beats baseline: '+('YES' if improvement>1 and best.Pooled_OOF_Score>base.Pooled_OOF_Score else 'NOT CLEARLY')+f'; mean gain={improvement:+.4f}, pooled gain={best.Pooled_OOF_Score-base.Pooled_OOF_Score:+.4f} points.']
    over=records.groupby(['model','feature_set','target']).agg(training_MAE=('training_MAE','mean'),validation_MAE=('MAE','mean'),gap=('train_validation_gap','mean'),min_best_trees=('best_iteration','min'),max_best_trees=('best_iteration','max'),runtime_seconds=('runtime_seconds','sum')).reset_index()
    save(over,out/'overfitting_summary.csv')
    parts=['# Stage 3：Boosting 模型筛选与特征组消融','\n\n'.join(summary),
        '## 实验范围与可用性边界',
        '全部正式成绩来自2024年8/9/10月Frozen验证，共934个OOF样本。没有读取Sequential分数参与选择，也没有11月测试预测或submission。复用02_feature_validation.py的特征逻辑、成熟标签Fold、评分函数及测试。未将两个真实目标互相作为输入。',
        '训练标签需在月初成熟，训练行history按自身reference_time过滤；验证history整月固定。过程/事件只截至每个验证样本自己的reference_time。EVENT发布时间仍未经证实，F4仅作候选消融。未知发布延迟无法通过文件中的事件时间完全验证。',
        '## 训练前发现并修复的问题',
        '首轮Stage3校验实际阻断训练：Stage2保存冻结矩阵时，pandas多列赋值按位置对应，而生成历史块的列顺序与训练特征清单不同，导致部分std/min/max/median列错位。修复为按同一字段清单显式排序后赋值，重建Stage2矩阵并增加逐值断言。特征定义和原始数据未变，Stage2 Baseline直接使用正确的生成块，重跑分数不变。修复前失败记录保存在preflight_failure_before_repair.csv；本次所有模型均在修复后的11项检查通过之后拟合。',
        '## 特征设计与预处理',
        s2.md(pd.DataFrame([dict(feature_set=k,raw_columns=len(v)) for k,v in sets.items()])),
        'PROCESS_COMPACT=358：16个变量各保留latest，6/24/72h的mean/std/min/max/median及last-minus-first、slope，共352列，再加6个最新/归零/新鲜度状态列。规则在看验证成绩前固定，不依据target相关性筛变量。F5=594列。',
        '每Fold只按训练非缺失唯一值<=1删除常数/全空列，near-constant保留；删除清单在constant_columns_removed.csv。line_id按训练类别字典编码0/1，未知类别-1；其余原生NaN，不拟合全数据填充或缩放。行号、sample_id、batch_id不进入输入。',
        '## 固定模型配置',f'版本：{versions}。模型库与依赖仅安装于项目.stage3_deps，未修改捆绑环境；精确版本另存requirements_stage3.txt。',
        'CatBoost：MAE，3000上限，lr=.03，depth=6，l2_leaf_reg=5，seed=42，Iter early stopping=150，use_best_model=True。LightGBM：regression_l1/l1，3000上限，lr=.03，leaves=31，min_child_samples=30，subsample=.9，subsample_freq=1（使抽样生效），colsample=.7，lambda=1，seed=42，early stopping=150，确定性列式构建。XGBoost：reg:absoluteerror/mae，3000上限，lr=.03，depth=6，min_child_weight=10，subsample=.9，colsample=.7，lambda=5，alpha=.1，hist，seed=42，early stopping=150。每个目标独立拟合，CPU线程数4。',
        '没有参数搜索或根据10月单折调参。best_iteration统一报告为实际使用树数（从1计数）。验证月标签仅用于监督评价与用户要求的early stopping，不进入特征或预处理；因为同一验证集决定最佳树数、且筛选多个配置，这些OOF成绩是开发验证成绩，仍可能有模型选择乐观性，不能视为独立最终测试成绩。',
        '先完整运行指定13个模型/特征组合。为满足“最稳定模型的完整组增量”要求，用共同F1/F3/F5配置的平均Fold总体标准差识别最稳定模型；如该模型缺F0/F2/F4，仅补跑缺失固定配置，不调参。',
        '官方参数/API参考：[CatBoost](https://catboost.ai/docs/en/references/training-parameters/)、[LightGBM](https://github.com/lightgbm-org/LightGBM/blob/main/docs/Parameters.rst)、[XGBoost](https://xgboost.readthedocs.io/en/release_3.0.0/python/python_api.html)。实际参数逐训练任务保存于stage3_checkpoints/*.json。',
        '## Baseline与同模型配置排名',
        'Score严格复用官方函数，下限0。每折先算双目标WMAPE及Score；Mean是三月等权，Std是population ddof=0。Pooled将934个样本拼接后重新按真实值总和计算，绝不简单平均月度WMAPE。排序依次为pooled、mean、October、较低波动，均保存供综合判断。',s2.md(joint),
        '各实验逐月双目标WMAPE/Score见fold_joint_scores.csv；每个回归器的MAE、best_iteration、行列数、耗时和train-validation gap见model_feature_screening.csv。',
        '## 分目标排名与组合',s2.md(targets),
        '目标各自按pooled WMAPE优先，均值、10月、标准差作后续比较。不是每Fold重新选模型，也不是针对10月选模型。组合仅将固定选择的output与duration放在一起计算官方Score，不做权重优化或融合训练。',s2.md(pd.DataFrame([cr,scr])),
        f'不含EVENT的Stage4候选：output {safe["target_output"].model}/{safe["target_output"].feature_set}，duration {safe["target_duration"].model}/{safe["target_duration"].feature_set}。若全体最优涉及F4，须先确认EVENT发布时间，不自动批准最终使用。',
        '## EVENT消融：F4减F3',s2.md(event),
        'Score差为正是提升，WMAPE差为负是改善。为避免把方向相反误称稳定：多数折提升、pooled提升且无超过0.05分的负折标Stable positive；存在正负方向标Unstable；其余无有效增益标No useful gain。分类是描述性规则，不是统计显著性检验。即使Stable positive，仍只候选。',
        '## Full vs Compact：F3减F5',s2.md(proc),
        'pooled/mean/Oct Score差为正表示Full更好，Std差为正表示Full波动更大；两目标WMAPE差分别指出哪一目标更受益。只有一个October Fold，不能证明“10月稳定性”；这里只比较10月成绩和跨月波动。若Full增益很小且Std增大，则优先保留Compact作为更简洁候选。',
        '## 特征组增量与模型稳定性',s2.md(stability),f'主分析模型为 {stable}，稳定性定义为共同F1/F3/F5的三折population std均值最低。',s2.md(ab),
        '增量为固定模型配置下的组消融效果，无法解释为独立因果贡献，组间存在冗余与交互。HISTORY在冻结验证中不会获得当月新标签，因此训练期看似强的逐样本历史关系可能无法延续到月后半段。',
        '## 特征重要性',
        '仅输出两个目标各自排名领先配置的解释。每Fold内置重要性归一化为100，再对三Fold等权平均；训练删除列缺失时按0。CatBoost为PredictionValuesChange，LightGBM为gain，XGBoost为最佳树段total_gain。不同算法重要性量纲不同，不跨模型比较。重要性只反映模型使用情况，不是因果关系。',
        '### Output top 30',s2.md(importance_tables['output']),'### Duration top 30',s2.md(importance_tables['duration']),'### 按组汇总',s2.md(group_imp),
        '## 过拟合诊断',s2.md(over),s2.md(warnings),
        '配对预警规则预先明确：较复杂组相对训练MAE至少降低5%，但pooled验证WMAPE不改善，则标OVERFITTING WARNING。F3→F4和F5→F3分别检查。训练/验证分布也不同，gap不能全归因于过拟合；未命中规则也不证明无过拟合。不会增加树深度追分。',
        '## 时间泄漏测试',s2.md(tests),
        '9项Stage2测试全部重跑，另核验完整冻结矩阵与原生成函数一致、所有非history列一致，以及验证数据篡改不影响训练列删除/编码。任一FAIL即在模型拟合之前终止。',
        '## 复现与产物',
        '运行 `python -X utf8 03_model_screening.py`，可加 `--data-dir`。每完成一个回归器即保存检查点，签名覆盖输入特征、Stage2源码、配置版本及库版本；重跑先重新过泄漏测试再复用完成任务。原始输入未修改。',
        'stage3_oof_predictions.csv 使用长表：model、feature_set、sample_id、month、y_output、y_duration、pred_output、pred_duration；保留全部完成配置、两种Baseline与固定分目标组合，便于下一阶段合法融合。只含8/9/10月，不含11月。',
        f'回归器任务数 {len(records)}，累计拟合时间 {records.runtime_seconds.sum():.1f} 秒，本次进程耗时 {elapsed:.1f} 秒。具体表、重要性、来源签名、测试和排除常数列均在stage3_tables。',
        '**Stage 3完成后停止，等待审核。未预测11月，未生成submission，未开展大规模调参或神经网络训练。**']
    (root/'stage3_report.md').write_text('\n\n'.join(parts)+'\n',encoding='utf8')
    (out/'stage3_summary.txt').write_text('\n\n'.join(summary)+'\n',encoding='utf8')
    log('\n\n'.join(summary))


def duration_main(root,dry_run=False):
    out=root/"duration_experiment_tables";out.mkdir(exist_ok=True)
    s2=load_stage2(root)
    groups=json.loads((root/"stage2_tables/feature_sets.json").read_text(encoding="utf8"))["groups"]
    sets,_=feature_sets(groups);f1=sets["F1"]
    full=pd.read_csv(root/"features_train.csv.gz",index_col="row_index")
    samples=pd.read_csv(root/"samples_train.csv",parse_dates=["reference_time"])
    history=pd.read_csv(root/"history.csv",parse_dates=["reference_time","end_time"])
    process=pd.read_csv(root/"process_hourly.csv",parse_dates=["timestamp"])
    events=pd.read_csv(root/"event_records.csv",parse_dates=["event_time"])
    folds=[s2.build_frozen_validation_fold(samples,history,m) for m in MONTHS]
    tests,_=s2.run_time_tests(samples,process,events,history,full,groups,folds)
    assert tests.status.eq("PASS").all();test_ewm_direction()
    extra=duration_recent_features(samples,history)
    d1=[c for c in extra if c.startswith("d1_")];d2=[c for c in extra if c.startswith("d2_")]
    candidates={"D1":d1,"D2":d2,"D3":d1+d2}
    if dry_run:
        for fold in folds:
            probe=fold["validation"].sample(3,random_state=42)
            z=duration_recent_features(probe,fold["pool"])
            assert set(d1+d2)<=set(z) and not np.isinf(z.to_numpy()).any()
        log("DRY RUN PASS");return
    records=[];predictions=[]
    for fold in folds:
        month=fold["month"];fit=fold["train"];val=fold["validation"]
        frozen=pd.read_csv(root/"stage2_features"/f"frozen_validation_{month}.csv.gz",index_col="row_index")
        vex=duration_recent_features(val,fold["pool"])
        for name,newcols in candidates.items():
            cols=f1+newcols
            train_matrix=pd.concat([full.loc[fit.index,f1],extra.loc[fit.index,newcols]],axis=1)
            valid_matrix=pd.concat([frozen[f1],vex[newcols]],axis=1)
            x,v,dropped,vocab=prepare(train_matrix,valid_matrix,cols)
            log(f"FIT {name} {month}: rows={len(x)}, features={x.shape[1]}")
            pv,pt,best,importance,params,itype=fit_model("CatBoost",x,fit.target_duration,v,val.target_duration)
            wm=s2.wmape(val.target_duration,pv)
            records.append(dict(candidate=name,month=month,wmape=wm,best_iteration=best,n_features=x.shape[1]))
            predictions.append(pd.DataFrame(dict(sample_id=val.sample_id,month=month,candidate=name,y_duration=val.target_duration,pred_duration=pv)))
            log(f"DONE {name} {month}: WMAPE={wm:.6f}, trees={best}")
    rec=pd.DataFrame(records);oof=pd.concat(predictions,ignore_index=True)
    save(rec,out/"fold_results.csv");save(oof,out/"oof_predictions.csv")
    old=pd.read_csv(root/"stage3_interim_oof_predictions.csv")
    old_f1=old[(old.model=="CatBoost")&(old.feature_set=="F1")][["sample_id","month","pred_duration"]].rename(columns={"pred_duration":"pred_duration_f1"})
    output=old[(old.model=="CatBoost")&(old.feature_set=="F2")][["sample_id","month","y_output","pred_output"]]
    rows=[]
    for name,g in oof.groupby("candidate"):
        pooled=s2.wmape(g.y_duration,g.pred_duration);month=g.groupby("month").apply(lambda z:s2.wmape(z.y_duration,z.pred_duration),include_groups=False)
        joined=g.merge(output,on=["sample_id","month"],validate="one_to_one")
        scores=joined.groupby("month").apply(lambda z:s2.competition_score(z.y_output,z.pred_output,z.y_duration,z.pred_duration),include_groups=False)
        pooled_score=s2.competition_score(joined.y_output,joined.pred_output,joined.y_duration,joined.pred_duration)
        rows.append(dict(candidate=name,Aug=month["2024-08"],Sep=month["2024-09"],Oct=month["2024-10"],Mean=month.mean(),Std=month.std(ddof=0),Pooled=pooled,Aug_Score=scores["2024-08"],Sep_Score=scores["2024-09"],Oct_Score=scores["2024-10"],Mean_Score=scores.mean(),Pooled_Score=pooled_score))
    summary=pd.DataFrame(rows).sort_values("Pooled");save(summary,out/"duration_summary.csv")
    base_month={"2024-08":.165771,"2024-09":.148925,"2024-10":.162933};base_pooled=.159539;base_score=83.3088
    best=summary.iloc[0];improvement=base_pooled-best.Pooled
    nonworse=sum(best[k]<=base_month[m]+1e-12 for k,m in [("Aug","2024-08"),("Sep","2024-09"),("Oct","2024-10")])
    accepted=best.Pooled<base_pooled and nonworse>=2 and best.Oct<=base_month["2024-10"]+.0005 and best.Pooled_Score>base_score
    verdict="CLEAR IMPROVEMENT" if accepted and improvement>=.0005 else ("MARGINAL GAIN" if accepted else "NO IMPROVEMENT")
    blends=[]
    if verdict=="CLEAR IMPROVEMENT":
        bg=oof[oof.candidate.eq(best.candidate)].merge(old_f1,on=["sample_id","month"],validate="one_to_one").merge(output,on=["sample_id","month"],validate="one_to_one")
        for w in [.25,.50,.75,1.]:
            bg["blend"]=w*bg.pred_duration+(1-w)*bg.pred_duration_f1
            pooled=s2.wmape(bg.y_duration,bg.blend);score=s2.competition_score(bg.y_output,bg.pred_output,bg.y_duration,bg.blend)
            blends.append(dict(new_weight=w,duration_pooled=pooled,pooled_score=score))
    save(pd.DataFrame(blends,columns=["new_weight","duration_pooled","pooled_score"]),out/"limited_blend_diagnostic.csv")
    report="FINAL DURATION EXPERIMENT\n\n"+summary.to_string(index=False)+f"\n\nBest candidate = {best.candidate}\nDuration pooled improvement = {improvement:.6f}\nVerdict = {verdict}\n"
    (root/"duration_experiment_report.md").write_text(report,encoding="utf8")
    log(report)


def duration_recent_features(samples,history_pool):
    cols=["sample_id","line_id","end_time","target_duration"]
    pool=history_pool[cols].sort_values(["end_time","sample_id"],kind="stable")
    scopes={"all":pool}
    scopes.update({str(k):g for k,g in pool.groupby("line_id")})
    rows=[]
    for sample in samples.itertuples(index=False):
        row={}
        for scope,key in [("all","all"),("same_line",str(sample.line_id))]:
            base=scopes.get(key,pool.iloc[:0])
            legal=base.loc[base.end_time.le(sample.reference_time)]
            assert sample.sample_id not in set(legal.sample_id)
            values=legal.target_duration.to_numpy(float)
            means={}
            for n in [3,5,10,20,50,100]:
                z=values[-n:]
                means[n]=z.mean() if len(z) else np.nan
                if n!=100:
                    row[f"d1_{scope}_last{n}_mean"]=means[n]
                    row[f"d1_{scope}_last{n}_median"]=np.median(z) if len(z) else np.nan
            for small,large in [(3,20),(5,20),(10,50),(20,100)]:
                row[f"d1_{scope}_last{small}_minus_last{large}"]=means[small]-means[large]
            for days in [1,3,7,14,30]:
                start=sample.reference_time-pd.Timedelta(days=days)
                z=legal.loc[legal.end_time.gt(start),"target_duration"].to_numpy(float)
                row[f"d1_{scope}_{days}d_mean"]=z.mean() if len(z) else np.nan
                row[f"d1_{scope}_{days}d_median"]=np.median(z) if len(z) else np.nan
            for small,large in [(1,7),(3,14),(7,30)]:
                row[f"d1_{scope}_{small}d_minus_{large}d"]=row[f"d1_{scope}_{small}d_mean"]-row[f"d1_{scope}_{large}d_mean"]
            for alpha in [.10,.20,.30]:
                weights=(1-alpha)**np.arange(len(values)-1,-1,-1)
                value=np.dot(values,weights)/weights.sum() if len(values) else np.nan
                row[f"d2_{scope}_ewm_a{int(alpha*100):02d}"]=value
        rows.append(row)
    return pd.DataFrame(rows,index=samples.index)


def test_ewm_direction():
    values=np.array([100.,110.,200.])
    for alpha in [.10,.20,.30]:
        weights=(1-alpha)**np.arange(2,-1,-1)
        assert weights[2]>weights[1]>weights[0]
        assert np.dot(values,weights)/weights.sum()>values.mean()


if __name__=="__main__":
    if hasattr(sys.stdout,"reconfigure"): sys.stdout.reconfigure(encoding="utf8")
    parser=argparse.ArgumentParser();parser.add_argument("--data-dir",type=Path,default=ROOT);parser.add_argument("--dry-run",action="store_true")
    args=parser.parse_args();duration_main(args.data_dir.resolve(),args.dry_run)
