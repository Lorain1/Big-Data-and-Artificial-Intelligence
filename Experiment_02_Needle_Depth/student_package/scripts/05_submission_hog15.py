from pathlib import Path
import importlib.util, re
import numpy as np, pandas as pd, cv2
from PIL import Image
from scipy.stats import pearsonr
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import RidgeCV
ROOT=Path(__file__).resolve().parents[1]
def load(name,path):
 s=importlib.util.spec_from_file_location(name,path); m=importlib.util.module_from_spec(s); s.loader.exec_module(m); return m
m02=load('m02_hog15',ROOT/'scripts/02_models.py'); m03=load('m03_hog15',ROOT/'scripts/03_final_model.py')
OUT=ROOT/'outputs'/'hog15'; OUT.mkdir(parents=True,exist_ok=True)
def hog15(aligned):
 x1,y1,x2,y2=m02.ROI; out=[]
 for im in aligned:
  g=cv2.cvtColor(im[y1:y2,x1:x2],cv2.COLOR_RGB2GRAY); g=cv2.resize(g,(180,90),interpolation=cv2.INTER_AREA)
  out.append(m03.hog(g,orientations=9,pixels_per_cell=(15,15),cells_per_block=(2,2),block_norm='L2-Hys',feature_vector=True))
 return np.asarray(out,dtype=np.float32)
def main():
 tr=sorted((ROOT/'train/images').glob('*.jpg'),key=lambda p:int(p.stem)); te=sorted((ROOT/'test/images').glob('*.jpg'),key=lambda p:int(p.stem))
 assert len(tr)==57 and [p.name for p in te]==[f'{i}.jpg' for i in range(300,500)]
 labels={r.split()[0]:float(r.split()[1]) for r in (ROOT/'train/train.txt').read_text().splitlines()}
 rgb=[np.asarray(Image.open(p).convert('RGB')) for p in tr]; y=np.array([labels[p.name] for p in tr])
 aligned,_=m02.register_images(rgb); X=hog15(aligned)
 ref=aligned[0]; x1,y1,x2,y2=m02.REGION; patch=cv2.cvtColor(ref,cv2.COLOR_RGB2GRAY).astype(np.float32)[y1:y2,x1:x2]; win=cv2.createHanningWindow((patch.shape[1],patch.shape[0]),cv2.CV_32F)
 Xt=[]
 for p in te:
  im=np.asarray(Image.open(p).convert('RGB')); a,_=m03.align_one(im,patch,win); Xt.append(hog15([a])[0])
 Xt=np.asarray(Xt)
 est=Pipeline([('scale',StandardScaler()),('reg',RidgeCV(alphas=m02.RIDGE_ALPHAS))]); est.fit(X,y); alpha=float(est.named_steps['reg'].alpha_)
 raw=np.asarray(est.predict(Xt),float); assert np.isfinite(raw).all(); pred=np.clip(raw,0,37); names=[p.name for p in te]
 old=pd.read_csv(ROOT/'outputs/final/predictions_test.csv'); p12=old['final_prediction_mm'].to_numpy(float); d=np.abs(pred-p12)
 sub=ROOT/'submission_hog15.txt'; sub.write_text('\n'.join(f'{n} {v:.6f}' for n,v in zip(names,pred))+'\n')
 pd.DataFrame({'filename':names,'raw_prediction_mm':raw,'final_prediction_mm':pred}).to_csv(OUT/'predictions_test_hog15.csv',index=False,float_format='%.9f')
 lines=sub.read_text().splitlines(); rg=re.compile(r'^\d+\.jpg -?\d+\.\d{6}$'); vals=[float(x.split()[1]) for x in lines]
 checks={'line_count_200':len(lines)==200,'ordered_names':[x.split()[0] for x in lines]==names,'no_duplicates':len(set(x.split()[0] for x in lines))==200,'finite':bool(np.isfinite(vals).all()),'bounds':bool((np.array(vals)>=0).all() and (np.array(vals)<=37).all()),'six_decimals':all(rg.match(x) for x in lines),'readback_200':len(vals)==200}
 assert all(checks.values())
 stats={k:float(v) for k,v in zip(['min','max','mean','median','std'],[pred.min(),pred.max(),pred.mean(),np.median(pred),pred.std(ddof=1)])}
 corr=float(pearsonr(pred,p12).statistic); diff=float(d.mean()); mx=float(d.max()); counts={f'diff_gt_{t}mm':int((d>t).sum()) for t in (.25,.5,1.0)}
 report=['HOG15 SUBMISSION READY','', 'pixels_per_cell=(15,15); all other pipeline settings unchanged',f'RidgeCV_selected_alpha={alpha:.12g}','train_samples=57','test_samples=200','', 'prediction_statistics_mm:']+[f'{k}={v:.9f}' for k,v in stats.items()]+[f'raw_below_0={int((raw<0).sum())}',f'raw_above_37={int((raw>37).sum())}',f'physical_clip_changed={int((raw!=pred).sum())}','',f'pearson_pred15_pred12={corr:.9f}',f'mean_abs_difference_mm={diff:.9f}',f'max_abs_difference_mm={mx:.9f}']+[f'{k}={v}' for k,v in counts.items()]+['','checks:']+[f'{k}={str(v).upper()}' for k,v in checks.items()]+[f'submission_path={sub}',f'predictions_csv_path={OUT/"predictions_test_hog15.csv"}']
 (OUT/'SUBMISSION_CHECK_HOG15.txt').write_text('\n'.join(report)+'\n')
 print('HOG15 SUBMISSION READY'); print(sub); print('alpha',alpha,'stats',stats,'pearson',corr,'mae_diff',diff,'max_diff',mx,'counts',counts)
if __name__=='__main__': main()
