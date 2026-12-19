import json, hashlib, sys, warnings
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.optimize import linear_sum_assignment
from sklearn.model_selection import StratifiedKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import Normalizer, StandardScaler
from sklearn.svm import LinearSVC
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import f1_score, confusion_matrix
from threadpoolctl import threadpool_limits
R=Path(__file__).resolve().parent; B=R.parent/'baseline_round1'
def dump(n,v): (R/n).write_text(json.dumps(v,ensure_ascii=False,indent=2),encoding='utf-8')
def metric(y,p): return float(f1_score(y,p,labels=range(10),average='macro',zero_division=0))
def assign(prob,quota):
    # Given true totals n_c and fixed prediction totals q_c, E[F1_macro]
    # = mean_c 2 sum_i p_ic z_ic / (n_c+q_c). Here n_c=q_c.
    slots=np.repeat(np.arange(10),quota)
    weights=prob/(10*np.asarray(quota)[None,:])
    rows,cols=linear_sum_assignment(-weights[:,slots]); pred=np.empty(len(prob),int); pred[rows]=slots[cols]
    assert np.array_equal(np.bincount(pred,minlength=10),quota)
    return pred

def main():
    df=pd.read_csv(R.parent/'data/train.csv'); y=df.label.to_numpy(); z=np.load(B/'squeezenet_features.npz'); X=z['features']; assert np.array_equal(z['image_id'],df.image_id) and X.shape==(378,512) and np.isfinite(X).all()
    original=pd.read_csv(B/'folds.csv'); assert np.array_equal(original.image_id,df.image_id)
    quota=np.array([56,100,42,10,24,13,18,8,75,32])
    configs=[{'model':m,'C':c,'weight':w} for m,cs in [('svm',[.001,.01,.03,.1]),('lr',[.01,.1,1.])] for c in cs for w in [None,'balanced']]
    dump('config.json',{'seeds':[20261117,20261118,20261119],'configs':configs,'preprocessing':'Normalizer L2 -> fold-fitted StandardScaler','lr':'lbfgs multinomial default L2 via l1_ratio=0, max_iter=5000','selection':'highest original-seed OOF per family; ties lower fold_std; compare minority F1 and stability before confirming','quota':quota.tolist(),'quota_objective':'sum p_ic/(10*n_c), n_c=q_c','quota_scope':'pooled OOF; exploratory transductive diagnostic, not independent holdout','cache_sha256':hashlib.sha256((B/'squeezenet_features.npz').read_bytes()).hexdigest()})
    records=[]; quotas=[]
    def run(cfg,seed):
        name=f"{cfg['model']}_C{cfg['C']}_{cfg['weight']}"; key=f'{seed}_{name}'
        splits=list(StratifiedKFold(5,shuffle=True,random_state=seed).split(X,y)); folds=np.empty(len(y),int); pred=np.empty(len(y),int); scores=np.empty((len(y),10)); train=[]; val=[]; warn=[]
        for fold,(tr,va) in enumerate(splits):
            folds[va]=fold
            est=LinearSVC(C=cfg['C'],class_weight=cfg['weight'],dual='auto',max_iter=20000,random_state=seed) if cfg['model']=='svm' else LogisticRegression(C=cfg['C'],class_weight=cfg['weight'],solver='lbfgs',max_iter=5000,l1_ratio=0,random_state=seed)
            clf=make_pipeline(Normalizer(),StandardScaler(),est)
            with warnings.catch_warnings(record=True) as ws:
                warnings.simplefilter('always'); clf.fit(X[tr],y[tr]); warn.extend(str(w.message) for w in ws)
            assert np.array_equal(est.classes_,np.arange(10))
            pred[va]=clf.predict(X[va]); scores[va]=clf.predict_proba(X[va]) if cfg['model']=='lr' else clf.decision_function(X[va]); train.append(metric(y[tr],clf.predict(X[tr]))); val.append(metric(y[va],pred[va]))
        if seed==20261117: assert np.array_equal(folds,original.fold)
        pd.DataFrame({'image_id':df.image_id,'label':y,'fold':folds,'prediction':pred}).to_csv(R/f'{key}_oof.csv',index=False)
        np.savez_compressed(R/f'{key}_scores.npz',image_id=z['image_id'],classes=np.arange(10),scores=scores,score_type='probability' if cfg['model']=='lr' else 'decision_function')
        f1=f1_score(y,pred,labels=range(10),average=None,zero_division=0)
        rec=dict(cfg,name=name,seed=seed,oof=metric(y,pred),fold_scores=val,fold_mean=float(np.mean(val)),fold_std=float(np.std(val)),train_scores=train,train_mean=float(np.mean(train)),gap=float(np.mean(train)-np.mean(val)),class_f1=f1.tolist(),minority_f1=float(f1[[3,5,6,7]].mean()),confusion=confusion_matrix(y,pred,labels=range(10)).tolist(),warnings=warn)
        records.append(rec); print(key,rec['oof'],rec['fold_std'],rec['minority_f1'],flush=True)
        if cfg['model']=='lr':
            constrained=assign(scores,quota)
            pd.DataFrame({'image_id':df.image_id,'argmax':pred,'quota_prediction':constrained}).to_csv(R/f'{key}_quota.csv',index=False)
            quotas.append({'name':name,'seed':seed,'argmax_oof':rec['oof'],'quota_oof':metric(y,constrained),'delta':metric(y,constrained)-rec['oof'],'class_f1':f1_score(y,constrained,labels=range(10),average=None,zero_division=0).tolist(),'confusion':confusion_matrix(y,constrained,labels=range(10)).tolist(),'counts':np.bincount(constrained,minlength=10).tolist()})
        return rec
    for cfg in configs: run(cfg,20261117)
    selected=[max([r for r in records if r['model']==m],key=lambda r:(r['oof'],-r['fold_std'])) for m in ['svm','lr']]
    dump('selection.json',selected)
    for seed in [20261118,20261119]:
        for s in selected: run({k:s[k] for k in ['model','C','weight']},seed)
    # Confirm round-one controls reproduce identically on their original split.
    old=json.loads((B/'results.json').read_text('utf-8'))
    for w in [None,'balanced']:
        a=next(r for r in records if r['seed']==20261117 and r['model']=='svm' and r['C']==.1 and r['weight']==w)
        b=next(r for r in old if r['name']==f'squeezenet_C0.1_{w}')
        assert abs(a['oof']-b['oof_macro_f1'])<1e-12
    dump('results.json',records); dump('quota_results.json',quotas)
    pd.DataFrame([{k:v for k,v in r.items() if k not in ['warnings','confusion','class_f1','train_scores','fold_scores']}|{f'fold{i+1}':v for i,v in enumerate(r['fold_scores'])} for r in records]).to_csv(R/'summary.csv',index=False)
    for r in records:
        key=f"{r['seed']}_{r['name']}"
        pd.DataFrame({'label':range(10),'f1':r['class_f1']}).to_csv(R/f'{key}_class_f1.csv',index=False)
        pd.DataFrame(r['confusion'],index=range(10),columns=range(10)).to_csv(R/f'{key}_confusion.csv')
    dump('checks.json',{'original_folds_match':True,'round1_controls_match':True,'cache_alignment':True,'no_feature_extraction':True,'quota_counts_verified':True})
if __name__=='__main__':
    with threadpool_limits(limits=2): main()
