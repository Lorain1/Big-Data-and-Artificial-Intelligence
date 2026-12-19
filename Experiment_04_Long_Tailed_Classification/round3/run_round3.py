import json, hashlib, shutil, warnings, sys, platform
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import Normalizer, StandardScaler
from sklearn.svm import LinearSVC
from sklearn.metrics import f1_score, confusion_matrix
from threadpoolctl import threadpool_limits
R=Path(__file__).resolve().parent; OLD=R.parent/'round2'; B=R.parent/'baseline_round1'
def dump(n,o): (R/n).write_text(json.dumps(o,ensure_ascii=False,indent=2),encoding='utf-8')
def f1(y,p): return float(f1_score(y,p,labels=range(10),average='macro',zero_division=0))
def main():
 df=pd.read_csv(R.parent/'data/train.csv'); y=df.label.to_numpy(); cache=B/'squeezenet_features.npz'; z=np.load(cache); X=z['features']; assert X.shape==(378,512) and np.array_equal(z['image_id'],df.image_id) and np.isfinite(X).all()
 sha=hashlib.sha256(cache.read_bytes()).hexdigest(); assert sha==json.loads((OLD/'config.json').read_text('utf-8'))['cache_sha256']
 old=json.loads((OLD/'results.json').read_text('utf-8')); records=[]; sources=[]
 dump('config.json',{'C':[.0001,.0003,.001,.003],'class_weight':[None,'balanced'],'seeds':[20261117,20261118,20261119],'cv':'StratifiedKFold(5,shuffle=True)','pipeline':'Normalizer() -> fold-fitted StandardScaler() -> LinearSVC(dual=auto,max_iter=20000,random_state=seed)','std_ddof':0,'cache_sha256':sha,'python':sys.version,'platform':platform.platform(),'selection':'three-seed OOF mean, seed/fold variability, minority F1, generalization gap; retain old control unless evidence supports change'})
 for seed in [20261117,20261118,20261119]:
  splits=list(StratifiedKFold(5,shuffle=True,random_state=seed).split(X,y)); folds=np.empty(len(y),int)
  for k,(_,va) in enumerate(splits): folds[va]=k
  if seed==20261117: assert np.array_equal(folds,pd.read_csv(B/'folds.csv').fold)
  pd.DataFrame({'image_id':df.image_id,'label':y,'fold':folds}).to_csv(R/f'folds_{seed}.csv',index=False)
  for c in [.0001,.0003,.001,.003]:
   for weight in [None,'balanced']:
    name=f'svm_C{c}_{weight}'; key=f'{seed}_{name}'; prior=next((a for a in old if a['model']=='svm' and a['seed']==seed and a['C']==c and a['weight']==weight),None)
    if prior:
     rec=prior.copy(); rec['source']='reused_round2'
     for suffix in ['oof.csv','scores.npz']: shutil.copyfile(OLD/f'{key}_{suffix}',R/f'{key}_{suffix}')
     assert np.array_equal(pd.read_csv(R/f'{key}_oof.csv').fold,folds)
    else:
     pred=np.empty(len(y),int); scores=np.empty((len(y),10)); train=[]; val=[]; warns=[]
     for tr,va in splits:
      clf=make_pipeline(Normalizer(),StandardScaler(),LinearSVC(C=c,class_weight=weight,dual='auto',max_iter=20000,random_state=seed))
      with warnings.catch_warnings(record=True) as ws:
       warnings.simplefilter('always'); clf.fit(X[tr],y[tr]); warns.extend(str(w.message) for w in ws)
      pred[va]=clf.predict(X[va]); scores[va]=clf.decision_function(X[va]); train.append(f1(y[tr],clf.predict(X[tr]))); val.append(f1(y[va],pred[va]))
     per=f1_score(y,pred,labels=range(10),average=None,zero_division=0)
     rec={'model':'svm','C':c,'weight':weight,'name':name,'seed':seed,'oof':f1(y,pred),'fold_scores':val,'fold_mean':float(np.mean(val)),'fold_std':float(np.std(val)),'train_scores':train,'train_mean':float(np.mean(train)),'gap':float(np.mean(train)-np.mean(val)),'class_f1':per.tolist(),'minority_f1':float(per[[3,5,6,7]].mean()),'confusion':confusion_matrix(y,pred,labels=range(10)).tolist(),'warnings':warns,'source':'new_round3'}
     pd.DataFrame({'image_id':df.image_id,'label':y,'fold':folds,'prediction':pred}).to_csv(R/f'{key}_oof.csv',index=False)
     np.savez_compressed(R/f'{key}_scores.npz',image_id=z['image_id'],classes=np.arange(10),scores=scores,score_type='decision_function')
    records.append(rec); print(seed,name,rec['oof'],rec['source'],flush=True)
    pd.DataFrame({'label':range(10),'f1':rec['class_f1']}).to_csv(R/f'{key}_class_f1.csv',index=False)
    pd.DataFrame(rec['confusion'],index=range(10),columns=range(10)).to_csv(R/f'{key}_confusion.csv')
 dump('results.json',records)
 pd.DataFrame([{k:v for k,v in a.items() if k not in ['class_f1','confusion','warnings','train_scores','fold_scores']}|{f'fold{i+1}':v for i,v in enumerate(a['fold_scores'])} for a in records]).to_csv(R/'summary.csv',index=False)
 aggregate=[]
 for name in dict.fromkeys(a['name'] for a in records):
  rr=[a for a in records if a['name']==name]; vals=np.array([a['oof'] for a in rr]); aggregate.append({'name':name,'C':rr[0]['C'],'weight':rr[0]['weight'],'oof_mean':float(vals.mean()),'oof_std':float(vals.std()),'oof_min':float(vals.min()),'mean_fold_std':float(np.mean([a['fold_std'] for a in rr])),'minority_mean':float(np.mean([a['minority_f1'] for a in rr])),'train_mean':float(np.mean([a['train_mean'] for a in rr])),'gap_mean':float(np.mean([a['gap'] for a in rr]))})
 dump('aggregate.json',aggregate); pd.DataFrame(aggregate).to_csv(R/'aggregate.csv',index=False)
 # Verify every saved artifact independently against recorded results.
 for a in records:
  key=f"{a['seed']}_{a['name']}"; d=pd.read_csv(R/f'{key}_oof.csv'); s=np.load(R/f'{key}_scores.npz')
  assert np.array_equal(d.image_id,z['image_id']) and np.array_equal(s['image_id'],d.image_id) and np.array_equal(s['scores'].argmax(1),d.prediction)
  assert abs(f1(y,d.prediction)-a['oof'])<1e-12
  assert np.array_equal(confusion_matrix(y,d.prediction,labels=range(10)),a['confusion'])
  assert np.allclose([f1(y[d.fold==k],d.prediction[d.fold==k]) for k in range(5)],a['fold_scores'])
 dump('checks.json',{'cache_unchanged':hashlib.sha256(cache.read_bytes()).hexdigest()==sha,'reused_cv':sum(a['source']=='reused_round2' for a in records),'new_cv':sum(a['source']=='new_round3' for a in records),'all_24_oof_scores_folds_confusions_verified':True,'fit_warnings':[w for a in records for w in a['warnings']]})
if __name__=='__main__':
 with threadpool_limits(limits=2): main()
