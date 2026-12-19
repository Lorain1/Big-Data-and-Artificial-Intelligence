import sys,json,hashlib,warnings,shutil
from pathlib import Path
import numpy as np
import pandas as pd
from PIL import Image
import onnxruntime as ort
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import Normalizer,StandardScaler
from sklearn.svm import LinearSVC
from sklearn.metrics import f1_score,confusion_matrix
from sklearn.model_selection import StratifiedKFold
from threadpoolctl import threadpool_limits
R=Path(__file__).resolve().parent; OLD=R.parent/'round4'
def sha(p): return hashlib.sha256(p.read_bytes()).hexdigest()
def dump(n,v): (R/n).write_text(json.dumps(v,ensure_ascii=False,indent=2),encoding='utf-8')
def f1(y,p): return float(f1_score(y,p,labels=range(10),average='macro',zero_division=0))
def main():
 df=pd.read_csv(R.parent/'data/train.csv'); y=df.label.to_numpy(); meta=json.loads((OLD/'model_source.json').read_text('utf-8')); model=OLD/'mobilenetv2-7.onnx'; extractor=OLD/'mobilenet_feature_extractor.onnx'
 assert sha(model)==meta['sha256']=='c1c513582d56afceff8516c73804e484c81c6a830712ab6d682253f4a3cd042f'
 hashes={str(p.relative_to(R.parent)):sha(p) for p in [model,extractor,OLD/'mobilenet_features.npz',OLD/'results.json']}
 cache=R/'mobilenet_direct224_features.npz'
 preprocess={'RGB':True,'resize':[224,224],'interpolation':'Pillow BILINEAR','crop':None,'dtype':'float32','scale':'/255','mean':[.485,.456,.406],'std':[.229,.224,.225]}
 dump('model_source.json',dict(meta,preprocessing=preprocess,extractor_sha256=sha(extractor),extractor_path=str(extractor),original_hashes=hashes))
 if not cache.exists():
  opts=ort.SessionOptions(); opts.intra_op_num_threads=4; opts.inter_op_num_threads=1
  sess=ort.InferenceSession(str(extractor),sess_options=opts,providers=['CPUExecutionProvider'])
  assert sess.get_outputs()[0].name==meta['feature_output']; assert sess.get_outputs()[0].shape==[1,1280,1,1]
  features=[]; mean=np.array(preprocess['mean']); std=np.array(preprocess['std'])
  for j,i in enumerate(df.image_id):
   with Image.open(R.parent/'data/train'/f'{i}.png') as im:
    assert im.size==(32,32); im=im.convert('RGB').resize((224,224),Image.Resampling.BILINEAR); a=np.asarray(im,dtype=np.float32).transpose(2,0,1); norm=np.empty_like(a)
    for c in range(3): norm[c]=(a[c]/255-mean[c])/std[c]
    v=sess.run(None,{'data':norm[None]})[0]; assert v.shape==(1,1280,1,1); features.append(v.reshape(1280))
   if j%75==0: print('features',j,flush=True)
  np.savez_compressed(cache,features=np.asarray(features),image_id=df.image_id.to_numpy(dtype=str),model_sha256=sha(model),extractor_sha256=sha(extractor),preprocess_json=json.dumps(preprocess,sort_keys=True))
 z=np.load(cache); X=z['features']; assert X.shape==(378,1280) and np.isfinite(X).all() and np.array_equal(z['image_id'],df.image_id)
 assert str(z['model_sha256'])==sha(model) and str(z['extractor_sha256'])==sha(extractor) and json.loads(str(z['preprocess_json']))==preprocess
 dump('config.json',{'seeds':[20261117,20261118,20261119],'cv':'StratifiedKFold(5,shuffle=True); assert equal round3/round4 saved folds','C':.001,'class_weight':'balanced','pipeline':'Normalizer L2 -> fold-fitted StandardScaler -> LinearSVC(dual=auto,max_iter=20000,random_state=seed)','std_ddof':0,'cache_sha256':sha(cache),'selection':{'mean_oof_delta_min':.005,'improved_seeds_min':2,'minority_no_obvious_deterioration':True},'python':sys.version})
 old=json.loads((OLD/'results.json').read_text('utf-8')); records=[]
 for seed in [20261117,20261118,20261119]:
  official=next(a for a in old if a['seed']==seed and a['C']==.001 and a['weight']=='balanced'); official=dict(official,preprocess='official_crop',source='reused_round4'); records.append(official)
  splits=list(StratifiedKFold(5,shuffle=True,random_state=seed).split(X,y)); folds=np.empty(len(y),int); pred=np.empty(len(y),int); scores=np.empty((len(y),10)); train=[]; val=[]; warns=[]
  for k,(tr,va) in enumerate(splits):
   folds[va]=k; clf=make_pipeline(Normalizer(),StandardScaler(),LinearSVC(C=.001,class_weight='balanced',dual='auto',max_iter=20000,random_state=seed))
   with warnings.catch_warnings(record=True) as ws:
    warnings.simplefilter('always'); clf.fit(X[tr],y[tr]); warns.extend(str(w.message) for w in ws)
   pred[va]=clf.predict(X[va]); scores[va]=clf.decision_function(X[va]); train.append(f1(y[tr],clf.predict(X[tr]))); val.append(f1(y[va],pred[va]))
  for prior in ['round3','round4']:
   d=pd.read_csv(R.parent/prior/f'folds_{seed}.csv'); assert np.array_equal(d.image_id,df.image_id) and np.array_equal(d.fold,folds)
  per=f1_score(y,pred,labels=range(10),average=None,zero_division=0)
  rec={'seed':seed,'preprocess':'direct224','C':.001,'weight':'balanced','oof':f1(y,pred),'fold_scores':val,'fold_mean':float(np.mean(val)),'fold_std':float(np.std(val)),'train_scores':train,'train_mean':float(np.mean(train)),'gap':float(np.mean(train)-np.mean(val)),'class_f1':per.tolist(),'minority_f1':float(per[[3,5,6,7]].mean()),'confusion':confusion_matrix(y,pred,labels=range(10)).tolist(),'warnings':warns,'source':'new_round5'}; records.append(rec)
  key=f'{seed}_direct224'; pd.DataFrame({'image_id':df.image_id,'label':y,'fold':folds,'prediction':pred}).to_csv(R/f'{key}_oof.csv',index=False)
  np.savez_compressed(R/f'{key}_scores.npz',image_id=z['image_id'],classes=np.arange(10),scores=scores)
  for suffix in ['oof.csv','scores.npz']: shutil.copyfile(OLD/f'{seed}_svm_C0.001_balanced_{suffix}',R/f'{seed}_official_crop_{suffix}')
  print(seed,rec['oof'],'delta',rec['oof']-official['oof'],flush=True)
 dump('results.json',records)
 for a in records:
  key=f"{a['seed']}_{a['preprocess']}"; d=pd.read_csv(R/f'{key}_oof.csv'); s=np.load(R/f'{key}_scores.npz')
  assert np.array_equal(d.image_id,z['image_id']) and np.array_equal(s['image_id'],d.image_id) and np.array_equal(s['scores'].argmax(1),d.prediction)
  assert abs(f1(y,d.prediction)-a['oof'])<1e-12 and np.array_equal(confusion_matrix(y,d.prediction,labels=range(10)),a['confusion'])
  assert np.allclose(f1_score(y,d.prediction,labels=range(10),average=None,zero_division=0),a['class_f1'])
  assert np.allclose([f1(y[d.fold==k],d.prediction[d.fold==k]) for k in range(5)],a['fold_scores'])
  pd.DataFrame({'label':range(10),'f1':a['class_f1']}).to_csv(R/f'{key}_class_f1.csv',index=False); pd.DataFrame(a['confusion'],index=range(10),columns=range(10)).to_csv(R/f'{key}_confusion.csv')
 pd.DataFrame([{k:v for k,v in a.items() if k not in ['name','model','confusion','class_f1','warnings','train_scores','fold_scores']}|{f'fold{i+1}':v for i,v in enumerate(a['fold_scores'])} for a in records]).to_csv(R/'summary.csv',index=False)
 assert all(sha(R.parent/p)==v for p,v in hashes.items())
 dump('checks.json',{'original_weights_extractor_cache_results_unchanged':True,'same_round3_round4_folds':True,'all_6_saved_oof_scores_metrics_verified':True,'official_cv_reused':3,'new_cv':3,'warnings':[w for a in records for w in a['warnings']]})
if __name__=='__main__':
 with threadpool_limits(limits=2): main()
