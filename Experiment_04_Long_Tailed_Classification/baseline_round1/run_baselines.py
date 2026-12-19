import sys, json, hashlib, platform, importlib.metadata as md, time
from pathlib import Path
from collections import Counter, defaultdict
import numpy as np
import pandas as pd
from PIL import Image
from skimage.feature import hog
from sklearn.model_selection import StratifiedKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler, Normalizer
from sklearn.svm import SVC, LinearSVC
from sklearn.metrics import f1_score, confusion_matrix
ROOT=Path(__file__).resolve().parent
sys.path.insert(0,str(ROOT/'vendor'))
DATA=ROOT.parent/'data'
SEED=20261117
np.random.seed(SEED)
def dump(name,obj): (ROOT/name).write_text(json.dumps(obj,ensure_ascii=False,indent=2),encoding='utf-8')
def main():
    df=pd.read_csv(DATA/'train.csv'); sub=pd.read_csv(DATA/'sample_submission.csv'); classes=pd.read_csv(DATA/'classes.csv')
    env={'python':sys.version,'platform':platform.platform(),'processor':platform.processor(),'packages':{m:md.version(m) for m in ['numpy','pandas','scikit-learn','scikit-image','pillow','onnxruntime']},'torch_installed':False,'GPU':'nvidia-smi unavailable; ONNX CPUExecutionProvider used'}
    dump('environment.json',env)
    hashes=defaultdict(list); dims=Counter(); modes=Counter(); bad=[]; constant=[]
    for split in ['train','test']:
        for p in sorted((DATA/split).glob('*.png')):
            try:
                with Image.open(p) as im:
                    im.load(); dims[str(im.size)]+=1; modes[im.mode]+=1
                    a=np.asarray(im); hashes[hashlib.sha256(a.tobytes()).hexdigest()].append(f'{split}/{p.stem}')
                    if a.std()==0: constant.append(str(p))
            except Exception as e: bad.append([str(p),str(e)])
    audit={'train_n':len(df),'test_n':len(sub),'counts':df.label.value_counts().sort_index().to_dict(),'classes':classes.to_dict('records'),'sizes':dict(dims),'modes':dict(modes),'duplicates':[v for v in hashes.values() if len(v)>1],'bad':bad,'constant':constant,'train_duplicate_ids':int(df.image_id.duplicated().sum()),'test_duplicate_ids':int(sub.image_id.duplicated().sum()),'id_overlap':sorted(set(df.image_id)&set(sub.image_id)),'submission_columns':sub.columns.tolist()}
    for split,tab in [('train',df),('test',sub)]:
        assert set(tab.image_id)=={p.stem for p in (DATA/split).glob('*.png')}
    assert df.label.between(0,9).all() and not bad
    dump('audit.json',audit); print('AUDIT',audit,flush=True)
    assert not audit['duplicates'], 'Duplicates require grouped validation before proceeding'
    imgs=[Image.open(DATA/'train'/f'{i}.png').convert('RGB') for i in df.image_id]
    y=df.label.to_numpy(); splits=list(StratifiedKFold(5,shuffle=True,random_state=SEED).split(np.zeros(len(y)),y))
    folds=np.zeros(len(y),dtype=int)
    for f,(_,va) in enumerate(splits): folds[va]=f
    pd.DataFrame({'image_id':df.image_id,'label':y,'fold':folds}).to_csv(ROOT/'folds.csv',index=False)
    hp=ROOT/'hog_features.npz'
    if hp.exists(): X=np.load(hp)['features']
    else:
        X=np.array([hog(np.asarray(im)/255.,orientations=9,pixels_per_cell=(4,4),cells_per_block=(2,2),block_norm='L2-Hys',channel_axis=-1) for im in imgs],dtype=np.float32)
        np.savez_compressed(hp,features=X,image_id=df.image_id.to_numpy(dtype=str))
    features={'hog':X}
    try:
        import onnx, onnxruntime as ort
        modelpath=ROOT/'squeezenet1.1-7.onnx'; m=onnx.load(str(modelpath))
        # Last concatenation is the final 512-channel fire block, before ImageNet classifier.
        node=[n for n in m.graph.node if n.op_type=='Concat'][-1]
        output=node.output[0]
        del m.graph.output[:]
        m.graph.output.append(onnx.helper.make_tensor_value_info(output,onnx.TensorProto.FLOAT,[1,512,13,13]))
        featpath=ROOT/'squeezenet_features.onnx'; onnx.save(m,str(featpath))
        fingerprint=hashlib.sha256(modelpath.read_bytes()).hexdigest()
        dump('pretrained.json',{'url':'https://media.githubusercontent.com/media/onnx/models/main/validated/vision/classification/squeezenet/model/squeezenet1.1-7.onnx','sha256':fingerprint,'feature_node':output,'preprocess':'RGB bilinear resize 224x224, /255, ImageNet mean/std; final fire concat global average pooling','weights_frozen':True})
        cache=ROOT/'squeezenet_features.npz'
        if cache.exists(): Z=np.load(cache)['features']
        else:
            opts=ort.SessionOptions(); opts.intra_op_num_threads=4; opts.inter_op_num_threads=1
            sess=ort.InferenceSession(str(featpath),sess_options=opts,providers=['CPUExecutionProvider'])
            mean=np.array([.485,.456,.406],dtype=np.float32)[None,:,None,None]; std=np.array([.229,.224,.225],dtype=np.float32)[None,:,None,None]
            zs=[]
            for i,im in enumerate(imgs):
                a=np.asarray(im.resize((224,224),Image.Resampling.BILINEAR),dtype=np.float32).transpose(2,0,1)[None]/255
                z=sess.run(None,{sess.get_inputs()[0].name:(a-mean)/std})[0].mean(axis=(2,3))[0]; zs.append(z)
                if i%75==0: print('features',i,flush=True)
            Z=np.array(zs); np.savez_compressed(cache,features=Z,image_id=df.image_id.to_numpy(dtype=str))
        features['squeezenet']=Z
    except Exception as e:
        dump('transfer_unavailable.json',{'error':repr(e)}); print('TRANSFER ERROR',repr(e),flush=True)
    results=[]; allpred=df.copy(); allpred['fold']=folds
    for feature,X in features.items():
        for c in ([.1,1] if feature=='hog' else [.1,1]):
            for weight in [None,'balanced']:
                name=f'{feature}_C{c}_{weight}'; oof=np.full(len(y),-1); scores=[]; train_scores=[]
                for tr,va in splits:
                    if feature=='hog': clf=make_pipeline(StandardScaler(),SVC(C=c,kernel='rbf',gamma='scale',class_weight=weight))
                    else: clf=make_pipeline(Normalizer(),StandardScaler(),LinearSVC(C=c,class_weight=weight,random_state=SEED,dual='auto',max_iter=20000))
                    clf.fit(X[tr],y[tr]); oof[va]=clf.predict(X[va]); scores.append(f1_score(y[va],oof[va],labels=range(10),average='macro',zero_division=0)); train_scores.append(f1_score(y[tr],clf.predict(X[tr]),labels=range(10),average='macro',zero_division=0))
                res={'name':name,'feature':feature,'C':c,'class_weight':weight,'folds':scores,'fold_mean':float(np.mean(scores)),'fold_std':float(np.std(scores)),'oof_macro_f1':float(f1_score(y,oof,average='macro')),'class_f1':f1_score(y,oof,labels=range(10),average=None,zero_division=0).tolist(),'train_macro_f1_mean':float(np.mean(train_scores)),'confusion_matrix':confusion_matrix(y,oof,labels=range(10)).tolist()}
                results.append(res); allpred[name]=oof; print(name,res['oof_macro_f1'],scores,flush=True)
    dump('results.json',results); allpred.to_csv(ROOT/'oof_predictions.csv',index=False)
    best=max(results,key=lambda r:r['oof_macro_f1']); dump('best.json',best)
    pd.DataFrame([{k:v for k,v in r.items() if k not in ['confusion_matrix','class_f1','folds']}|{f'fold{i+1}':v for i,v in enumerate(r['folds'])} for r in results]).to_csv(ROOT/'comparison.csv',index=False)
    pd.DataFrame({'label':range(10),'class':classes['class'],'support':np.bincount(y),'f1':best['class_f1']}).to_csv(ROOT/'best_class_f1.csv',index=False)
    pd.DataFrame(best['confusion_matrix'],index=classes['class'],columns=classes['class']).to_csv(ROOT/'best_confusion_matrix.csv')
    dump('config.json',{'seed':SEED,'cv':'StratifiedKFold(5,shuffle=True)','std_ddof':0,'hog':{'orientations':9,'pixels_per_cell':[4,4],'cells_per_block':[2,2],'channel_axis':-1,'block_norm':'L2-Hys'},'C':[.1,1],'weights':[None,'balanced'],'test_predictions':False})
if __name__=='__main__': main()
