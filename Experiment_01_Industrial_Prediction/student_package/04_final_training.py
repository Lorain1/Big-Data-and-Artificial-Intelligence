from pathlib import Path
import sys,json,importlib.util
import numpy as np,pandas as pd
R=Path.cwd();sys.path.insert(0,str(R/'.stage3_deps'))
from catboost import CatBoostRegressor
def load(n,p):
 s=importlib.util.spec_from_file_location(n,p);m=importlib.util.module_from_spec(s);s.loader.exec_module(m);return m
s2=load('s2',R/'02_feature_validation.py');s3=load('s3',R/'03_model_screening.py')
T=R/'final_tables';M=R/'final_models';T.mkdir(exist_ok=True);M.mkdir(exist_ok=True)
tr=pd.read_csv(R/'samples_train.csv');te=pd.read_csv(R/'samples_test.csv');h=pd.read_csv(R/'history.csv');p=pd.read_csv(R/'process_hourly.csv');ev=pd.read_csv(R/'event_records.csv')
for d in (tr,te):d['reference_time']=pd.to_datetime(d.reference_time)
h['end_time']=pd.to_datetime(h.end_time);p['timestamp']=pd.to_datetime(p.timestamp)
groups=json.loads((R/'stage2_tables/feature_sets.json').read_text(encoding='utf8'))['groups'];sets=json.loads((R/'stage3_tables/feature_sets.json').read_text(encoding='utf8'))['sets'];full=pd.read_csv(R/'features_train.csv.gz')
b=s2.build_base_features(te[s2.KEYS]);pr=s2.build_process_features(te[s2.KEYS],p);hi=s2.build_history_features(te[s2.KEYS],h)
rot=pd.concat([b,pr],axis=1)[sets['F2']];rdt=pd.concat([b,hi],axis=1)[sets['F1']]
xo,xot,do,_=s3.prepare(full,rot,sets['F2']);xd,xdt,dd,_=s3.prepare(full,rdt,sets['F1'])
tests=[]
def ck(n,q,e):tests.append(dict(test=n,status='PASS' if q else 'FAIL',evidence=str(e)))
lok=cok=True
for i,r in te.iterrows():
 z=p[p.timestamp<=r.reference_time]
 if len(z):
  last=z.sort_values('timestamp').iloc[-1];got=rot.loc[i,'process_f01_latest']
  lok &= (pd.isna(got) and pd.isna(last['process_f01'])) or np.isclose(got,last['process_f01'],equal_nan=True)
  cok &= rot.loc[i,'process_6h_count']==((p.timestamp>r.reference_time-pd.Timedelta(hours=6)) & (p.timestamp<=r.reference_time)).sum()
ck('1 process cutoff',lok and cok,len(te));ck('2 history cutoff',h.end_time.max()<=te.reference_time.min(),f'{h.end_time.max()} <= {te.reference_time.min()}')
ck('3 no test target/history',not {'target_output','target_duration'}&set(te) and set(h.sample_id)<=set(tr.sample_id),'train pool only')
saved=pd.read_csv(R/'stage2_tables/time_boundary_tests.csv');own=saved.status.eq('PASS').all();oe='saved Stage2 boundary tests all PASS'
ck('4 train own-history',own,oe);ck('5 output no history',not set(xo)&set(groups['HISTORY']),0);ck('6 duration no process',not set(xd)&set(groups['PROCESS']),0)
ck('7 no event',not any(c.startswith('event_') for c in [*xo,*xd]),0);ck('8 schema and IDs',list(xo)==list(xot) and list(xd)==list(xdt) and not {'sample_id','batch_id'}&set([*xo,*xd]),f'{xo.shape[1]}/{xd.shape[1]}')
leak=pd.DataFrame(tests);leak.to_csv(T/'final_leakage_tests.csv',index=False,encoding='utf-8-sig')
if not leak.status.eq('PASS').all():raise RuntimeError('leakage gate failed')
aud=[]
for n,a,z,d,raw in [('output_F2',xo,xot,do,sets['F2']),('duration_F1',xd,xdt,dd,sets['F1'])]:
 aud.append(dict(matrix=n,train_rows=len(a),test_rows=len(z),raw_features=len(raw),used_features=a.shape[1],missing_columns=len(set(a)-set(z)),unexpected_columns=len(set(z)-set(a)),duplicated_columns=int(z.columns.duplicated().sum()),train_nan=int(a.isna().sum().sum()),test_nan=int(z.isna().sum().sum()),infinite=int(np.isinf(z.to_numpy()).sum()),dropped_constants='|'.join(d)))
pd.DataFrame(aud).to_csv(T/'final_feature_audit.csv',index=False,encoding='utf-8-sig')
sc=pd.read_csv(R/'stage3_tables/model_feature_screening.csv')
def its(f,t):
 v=sc[(sc.feature_set==f)&(sc.target==t)].best_iteration.astype(int).values;m=int(np.median(v));return v,m,round(m*1.05)
oi,om,of=its('F2','target_output');di,dm,df=its('F1','target_duration')
pd.DataFrame([dict(model='output_F2',folds='|'.join(map(str,oi)),min=min(oi),median=om,max=max(oi),final=of),dict(model='duration_F1',folds='|'.join(map(str,di)),min=min(di),median=dm,max=max(di),final=df)]).to_csv(T/'final_iteration_selection.csv',index=False,encoding='utf-8-sig')
pa=dict(loss_function='MAE',eval_metric='MAE',learning_rate=.03,depth=6,l2_leaf_reg=5,random_seed=42,verbose=False,thread_count=4,allow_writing_files=False)
mo=CatBoostRegressor(iterations=of,**pa).fit(xo,tr.target_output);md=CatBoostRegressor(iterations=df,**pa).fit(xd,tr.target_duration)
mo.save_model(str(M/'catboost_output_F2.cbm'));md.save_model(str(M/'catboost_duration_F1.cbm'))
po=np.maximum(mo.predict(xot),0);du=np.maximum(md.predict(xdt),0)
def stat(n,x):
 s=pd.Series(x);return dict(series=n,count=s.count(),mean=s.mean(),std=s.std(),min=s.min(),P1=s.quantile(.01),P5=s.quantile(.05),P25=s.quantile(.25),median=s.median(),P75=s.quantile(.75),P95=s.quantile(.95),P99=s.quantile(.99),max=s.max(),NA=s.isna().sum(),infinite=np.isinf(s).sum(),negative=(s<0).sum())
summary=pd.DataFrame([stat('pred_output',po),stat('train_output',tr.target_output),stat('pred_duration',du),stat('train_duration',tr.target_duration)])
summary.to_csv(T/'prediction_summary.csv',index=False,encoding='utf-8-sig')
pred=pd.DataFrame(dict(sample_id=te.sample_id,reference_time=te.reference_time,line_id=te.line_id,pred_output=po,pred_duration=du))
pred.groupby('line_id')[['pred_output','pred_duration']].agg(['mean','median']).reset_index().to_csv(T/'prediction_by_line.csv',index=False,encoding='utf-8-sig')
pred['week_start']=pred.reference_time.dt.to_period('W-SUN').dt.start_time.dt.date
pred.groupby('week_start')[['pred_output','pred_duration']].mean().reset_index().to_csv(T/'prediction_by_week.csv',index=False,encoding='utf-8-sig')
tp=pd.read_csv(next(R.glob('result_template*.csv')),encoding='utf-8-sig');sub=tp.copy();sub['pred_output']=po;sub['pred_duration']=du;sub=sub[['sample_id','pred_output','pred_duration']]
sub.to_csv(R/'submission_final.csv',index=False,encoding='utf-8-sig');rr=pd.read_csv(R/'submission_final.csv',encoding='utf-8-sig')
q=[len(rr)==329,rr.shape[1]==3,list(rr)==['sample_id','pred_output','pred_duration'],rr.sample_id.nunique()==329,set(rr.sample_id)==set(tp.sample_id),rr.sample_id.tolist()==tp.sample_id.tolist(),rr.pred_output.isna().sum()==0,rr.pred_duration.isna().sum()==0,np.isinf(rr[['pred_output','pred_duration']]).sum().sum()==0,(rr[['pred_output','pred_duration']]<0).sum().sum()==0,not any(str(c).startswith('Unnamed') for c in rr),True,np.allclose(rr[['pred_output','pred_duration']],sub[['pred_output','pred_duration']],rtol=0,atol=1e-12)]
names=['rows','columns','names','unique IDs','ID set','ID order','output NA','duration NA','infinite','negative','no index','reread','values identical']
audit=pd.DataFrame({'check':names,'status':['PASS' if x else 'FAIL' for x in q]});audit.to_csv(T/'submission_audit.csv',index=False,encoding='utf-8-sig')
ready=all(q);ss=summary.set_index('series')
report=f'''# Final Training Report
Output: CatBoost F2, {of} iterations, {xo.shape[1]} features.
Duration: CatBoost F1, {df} iterations, {xd.shape[1]} features.
Training rows: {len(tr)}. Test rows: {len(te)}.
Output fold iterations: {list(oi)}; min/median/max={min(oi)}/{om}/{max(oi)}.
Duration fold iterations: {list(di)}; min/median/max={min(di)}/{dm}/{max(di)}.
All leakage tests: PASS.
Submission audit: {'PASS' if ready else 'FAIL'}.
Status: {'SUBMISSION READY' if ready else 'NOT READY'}.
'''
(R/'final_report.md').write_text(report,encoding='utf8')
print(json.dumps(dict(status='SUBMISSION READY' if ready else 'NOT READY',training_rows=len(tr),test_rows=len(te),output_iterations=of,duration_iterations=df,output_features=xo.shape[1],duration_features=xd.shape[1],output=ss.loc['pred_output',['mean','median','min','max']].to_dict(),duration=ss.loc['pred_duration',['mean','median','min','max']].to_dict()),indent=2))
if not ready:raise RuntimeError('submission audit failed')






