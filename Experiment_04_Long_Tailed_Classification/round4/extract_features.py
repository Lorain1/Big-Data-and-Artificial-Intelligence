from pathlib import Path
import sys,json,hashlib
import numpy as np
import pandas as pd
from PIL import Image
R=Path(__file__).resolve().parent
sys.path.insert(0,str(R.parent/'baseline_round1/vendor'))
import onnx,onnxruntime as ort
P=R/'mobilenetv2-7.onnx'; sha=hashlib.sha256(P.read_bytes()).hexdigest(); assert sha=='c1c513582d56afceff8516c73804e484c81c6a830712ab6d682253f4a3cd042f'
df=pd.read_csv(R.parent/'data/train.csv'); cache=R/'mobilenet_features.npz'
meta={'url':'https://media.githubusercontent.com/media/onnx/models/main/validated/vision/classification/mobilenet/model/mobilenetv2-7.onnx','documentation':'https://github.com/onnx/models/blob/main/validated/vision/classification/mobilenet/README.md','preprocessing_source':'https://github.com/onnx/models/blob/main/validated/vision/classification/imagenet_preprocess.py','sha256':sha,'official_lfs_sha256_verified':True,'bytes':P.stat().st_size,'preprocessing':'RGB, shorter side 256 bilinear, center crop 224, float32 /255, mean [0.485,0.456,0.406], std [0.229,0.224,0.225]','frozen':True,'feature_dim':1280,'runtime':ort.__version__,'provider':'CPUExecutionProvider'}
m=onnx.load(str(P)); onnx.checker.check_model(m)
node=[n for n in m.graph.node if n.op_type=='GlobalAveragePool'][-1]; output=node.output[0]; meta['feature_output']=output
# Keep only ancestors through GAP, excluding classifier and unused weights/inputs.
required={output}; keep=[]
for n in reversed(m.graph.node):
 if any(o in required for o in n.output): keep.append(n); required.update(n.input)
del m.graph.node[:]; m.graph.node.extend(reversed(keep))
weights=[i for i in m.graph.initializer if i.name in required]; del m.graph.initializer[:]; m.graph.initializer.extend(weights)
inputs=[i for i in m.graph.input if i.name in required]; del m.graph.input[:]; m.graph.input.extend(inputs)
del m.graph.output[:]; m.graph.output.append(onnx.helper.make_tensor_value_info(output,onnx.TensorProto.FLOAT,[1,1280,1,1])); onnx.checker.check_model(m)
onnx.save(m,str(R/'mobilenet_feature_extractor.onnx'))
(R/'model_source.json').write_text(json.dumps(meta,indent=2),encoding='utf-8')
if cache.exists():
 z=np.load(cache); assert np.array_equal(z['image_id'],df.image_id) and str(z['model_sha256'])==sha; print('cached'); sys.exit(0)
opts=ort.SessionOptions(); opts.intra_op_num_threads=4; opts.inter_op_num_threads=1
s=ort.InferenceSession(str(R/'mobilenet_feature_extractor.onnx'),sess_options=opts,providers=['CPUExecutionProvider'])
features=[]; mean=np.array([.485,.456,.406]); std=np.array([.229,.224,.225])
for j,i in enumerate(df.image_id):
 with Image.open(R.parent/'data/train'/f'{i}.png') as im:
  im=im.convert('RGB'); w,h=im.size; ratio=256/min(w,h); im=im.resize((round(w*ratio),round(h*ratio)),Image.Resampling.BILINEAR); w,h=im.size; im=im.crop((w//2-112,h//2-112,w//2+112,h//2+112)); a=np.asarray(im,dtype=np.float32).transpose(2,0,1)
  norm=np.empty_like(a)
  for c in range(3): norm[c]=(a[c]/255-mean[c])/std[c]
  v=s.run(None,{'data':norm[None]})[0]; assert v.shape==(1,1280,1,1); features.append(v.reshape(1280))
 if j%75==0: print('extracted',j,flush=True)
X=np.asarray(features); assert X.shape==(378,1280) and np.isfinite(X).all()
np.savez_compressed(cache,features=X,image_id=df.image_id.to_numpy(dtype=str),model_sha256=sha)
print('Saved',X.shape,flush=True)

