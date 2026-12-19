"""Generate the fixed final prediction; no model selection or cross-validation."""
import hashlib, json, platform, sys, zipfile, warnings, importlib.metadata as md
from pathlib import Path
from io import BytesIO
import numpy as np
import pandas as pd
from PIL import Image
import onnxruntime as ort
import joblib
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import Normalizer, StandardScaler
from sklearn.svm import LinearSVC
from threadpoolctl import threadpool_limits
R=Path(__file__).resolve().parent; PROJECT=R.parent; DATA=PROJECT/'data'; PRE=PROJECT/'round4'; SEED=20261117

def sha(p): return hashlib.sha256(p.read_bytes()).hexdigest()
def dump(name,obj): (R/name).write_text(json.dumps(obj,ensure_ascii=False,indent=2),encoding='utf-8')
def main():
    train=pd.read_csv(DATA/'train.csv'); template=pd.read_csv(DATA/'sample_submission.csv',dtype={'image_id':str})
    assert len(train)==len(template)==378 and template.columns.tolist()==['image_id','label']
    assert not train.image_id.duplicated().any() and not template.image_id.duplicated().any()
    assert not template.image_id.isna().any() and train.label.between(0,9).all()
    testpaths={p.stem:p for p in (DATA/'test').glob('*.png')}; assert set(template.image_id)==set(testpaths) and len(testpaths)==378
    # Check the original package, not just extracted metadata.
    with zipfile.ZipFile(PROJECT/'student_package.zip') as archive:
        assert archive.testzip() is None
        assert archive.read('train.csv')==(DATA/'train.csv').read_bytes()
        assert archive.read('sample_submission.csv')==(DATA/'sample_submission.csv').read_bytes()
        for image_id in template.image_id:
            assert archive.read(f'test/{image_id}.png')==testpaths[image_id].read_bytes()
    source=json.loads((PRE/'model_source.json').read_text('utf-8')); weights=PRE/'mobilenetv2-7.onnx'; extractor=PRE/'mobilenet_feature_extractor.onnx'
    assert sha(weights)==source['sha256']=='c1c513582d56afceff8516c73804e484c81c6a830712ab6d682253f4a3cd042f'
    expected_extractor=json.loads((PROJECT/'round5/model_source.json').read_text('utf-8'))['extractor_sha256']; assert sha(extractor)==expected_extractor
    traincache=PRE/'mobilenet_features.npz'; trainsha=sha(traincache)
    assert trainsha==json.loads((PRE/'config.json').read_text('utf-8'))['cache_sha256']
    z=np.load(traincache); X=z['features']; assert X.shape==(378,1280) and np.array_equal(z['image_id'],train.image_id) and str(z['model_sha256'])==sha(weights) and np.isfinite(X).all()
    preprocess={'RGB':True,'resize_short_side':256,'interpolation':'Pillow BILINEAR','center_crop':[224,224],'mean':[.485,.456,.406],'std':[.229,.224,.225],'dtype':'float32','scale':'/255'}
    input_sha=hashlib.sha256(''.join(i+sha(testpaths[i]) for i in template.image_id).encode()).hexdigest()
    signature={'model_sha256':sha(weights),'extractor_sha256':sha(extractor),'test_input_sha256':input_sha,'preprocess':preprocess}
    cache=R/'test_mobilenet_features.npz'
    if cache.exists():
        t=np.load(cache); assert json.loads(str(t['signature']))==signature and np.array_equal(t['image_id'],template.image_id); T=t['features']; print('Reused test feature cache',flush=True)
    else:
        opts=ort.SessionOptions(); opts.intra_op_num_threads=4; opts.inter_op_num_threads=1
        session=ort.InferenceSession(str(extractor),sess_options=opts,providers=['CPUExecutionProvider'])
        assert session.get_outputs()[0].name==source['feature_output']
        features=[]; mean=np.array(preprocess['mean']); std=np.array(preprocess['std'])
        for j,i in enumerate(template.image_id):
            with Image.open(testpaths[i]) as im:
                assert im.size==(32,32) and im.mode=='RGB'
                im=im.convert('RGB'); w,h=im.size; ratio=256/min(w,h)
                im=im.resize((round(w*ratio),round(h*ratio)),Image.Resampling.BILINEAR); w,h=im.size
                im=im.crop((w//2-112,h//2-112,w//2+112,h//2+112)); a=np.asarray(im,dtype=np.float32).transpose(2,0,1); norm=np.empty_like(a)
                for c in range(3): norm[c]=(a[c]/255-mean[c])/std[c]
                output=session.run(None,{'data':norm[None]})[0]; assert output.shape==(1,1280,1,1); features.append(output.reshape(1280))
            if j%75==0: print('test features',j,flush=True)
        T=np.array(features); np.savez_compressed(cache,features=T,image_id=template.image_id.to_numpy(dtype=str),signature=json.dumps(signature,sort_keys=True))
    assert T.shape==(378,1280) and np.isfinite(T).all()
    model=make_pipeline(Normalizer(),StandardScaler(),LinearSVC(C=.001,class_weight='balanced',dual='auto',max_iter=20000,random_state=SEED))
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter('always'); model.fit(X,train.label.to_numpy())
    assert not caught, [str(w.message) for w in caught]
    assert model.named_steps['standardscaler'].n_samples_seen_==378
    pred=model.predict(T); assert np.issubdtype(pred.dtype,np.integer) and np.isin(pred,np.arange(10)).all()
    joblib.dump(model,R/'final_classifier.joblib')
    assert np.array_equal(joblib.load(R/'final_classifier.joblib').predict(T),pred)
    submission=template.copy(); submission['label']=pred.astype(np.int64)
    out=PROJECT/'submission.csv'; submission.to_csv(out,index=False,encoding='utf-8',lineterminator='\n')
    checked=pd.read_csv(out,dtype={'image_id':str})
    assert checked.columns.tolist()==['image_id','label'] and checked.shape==(378,2)
    assert checked.image_id.notna().all() and not checked.image_id.duplicated().any()
    assert np.array_equal(checked.image_id,template.image_id) and set(checked.image_id)==set(testpaths)
    assert pd.api.types.is_integer_dtype(checked.label.dtype) and checked.label.between(0,9).all() and np.array_equal(checked.label,pred)
    assert sha(traincache)==trainsha
    checks={'columns':checked.columns.tolist(),'rows':len(checked),'test_image_count':len(testpaths),'template_order_preserved':True,'all_test_ids_match':True,'duplicate_ids':0,'missing_ids':0,'extra_ids':0,'labels_integer_0_to_9':True,'no_index_or_extra_columns':True,'csv_readback_passed':True,'prediction_equals_LinearSVC_predict':True,'serialized_model_predictions_match':True,'scaler_fit_samples':378,'training_cache_unchanged':True,'package_integrity_passed':True,'test_images_match_original_zip':True,'submission_sha256':sha(out)}
    dump('submission_checks.json',checks)
    env={'python':sys.version,'platform':platform.platform(),'packages':{p:md.version(p) for p in ['numpy','pandas','pillow','scikit-learn','onnxruntime','joblib','threadpoolctl']},'provider':'CPUExecutionProvider','torch_used':False}
    dump('environment.json',env); dump('config.json',dict(signature,seed=SEED,C=.001,class_weight='balanced',dual='auto',max_iter=20000,train_cache_sha256=trainsha,train_csv_sha256=sha(DATA/'train.csv'),sample_submission_sha256=sha(DATA/'sample_submission.csv'),package_sha256=sha(PROJECT/'student_package.zip')))
    report='''# 最终预测与提交文件

最终文件：`submission.csv`（位于第四次作业目录）。已生成，尚未向课程系统上传。

## 固定模型与训练
ImageNet预训练MobileNetV2，冻结参数和BatchNorm统计；RGB图像短边双线性缩放256、中心裁剪224×224、/255与ImageNet均值/标准差归一化。提取分类头前GlobalAveragePool 1280维特征。

复用第四轮378张训练图片的特征缓存，仅新增378张测试图的同流程特征。使用全部378张训练数据拟合Normalizer(L2) → StandardScaler → LinearSVC(C=0.001,class_weight=balanced,dual=auto,max_iter=20000,random_state=20261117)。StandardScaler只拟合训练特征。直接采用LinearSVC.predict的类别，无配额约束、融合、调参或新交叉验证。

## 已有验证结果
官方预处理的历史三种子OOF Macro-F1：20261117=0.466626、20261118=0.450088、20261119=0.451182，均值0.455965、标准差0.007552（ddof=0）。这是先前交叉验证结果，不是测试成绩；测试标签不可用。本次未重新运行CV。

## 提交格式检查
- 恰好image_id、label两列，378行数据，无索引或多余列。
- image_id按sample_submission.csv原顺序保留，与378张测试图完全对应。
- 重复、缺失、额外ID均为0。
- label均为0–9整数；UTF-8 CSV已重新读取核验。
- 每个预测与最终LinearSVC.predict一致，模型序列化再加载后的预测也完全一致。
- 原始zip完整性检查通过，模板/训练标签CSV及测试图与原始zip一致。
- 模型权重、提取器及训练缓存哈希已核验。

## 环境与复现
'''+f"Python {platform.python_version()}，Windows，ONNX Runtime {ort.__version__} CPUExecutionProvider，scikit-learn {md.version('scikit-learn')}；无PyTorch训练，未安装新依赖。完整版本见final/environment.json。\n\n运行：`python \"第四次作业/final/generate_submission.py\"`。已有测试特征缓存时校验后直接复用。代码、配置、最终分类器final_classifier.joblib、测试特征缓存及格式检查JSON保存在final目录。\n\n原始模型SHA256：`{sha(weights)}`。\n\n提交文件SHA256：`{sha(out)}`。\n\n任务完成，不再开展模型优化。\n"
    (PROJECT/'FINAL_REPORT.md').write_text(report,encoding='utf-8')
    print(json.dumps(checks,ensure_ascii=False,indent=2),flush=True)
if __name__=='__main__':
    with threadpool_limits(limits=2): main()
