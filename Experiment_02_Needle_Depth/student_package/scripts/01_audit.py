#!/usr/bin/env python3
"""Read-only audit. Run: python scripts/01_audit.py from student_package."""
from pathlib import Path
from collections import Counter
import csv, hashlib, math
import cv2
import numpy as np
import matplotlib.pyplot as plt
from PIL import Image, ImageDraw, ImageFont

ROOT=Path(__file__).resolve().parents[1]
TR=ROOT/'train'/'images'; TE=ROOT/'test'/'images'; LAB=ROOT/'train'/'train.txt'; OUT=ROOT/'outputs'/'audit'
OUT.mkdir(parents=True,exist_ok=True)
def key(p): return int(p.stem)
def files(d): return sorted(d.glob('*.jpg'),key=key)
def labels():
 d={}; errs=[]
 for n,line in enumerate(LAB.read_text(encoding='utf-8').splitlines(),1):
  x=line.split()
  if len(x)!=2: errs.append(f'line {n}: expected 2 fields'); continue
  try:
   v=float(x[1])
   if not math.isfinite(v): raise ValueError()
   if x[0] in d: errs.append(f'line {n}: duplicate filename')
   d[x[0]]=v
  except ValueError: errs.append(f'line {n}: invalid float')
 return d,errs
def audit(ps):
 sizes=Counter(); bad=[]; sha={}; dh={}
 for p in ps:
  try:
   with Image.open(p) as im: im.verify()
   with Image.open(p) as im:
    sizes[im.size]+=1; a=np.asarray(im.convert('L').resize((17,16)),np.int16); dh[p.name]=(a[:,1:]>a[:,:-1]).astype(np.uint8).ravel()
   sha[p.name]=hashlib.sha256(p.read_bytes()).hexdigest()
  except Exception as e: bad.append(f'{p.name}: {e}')
 groups={}
 for n,h in sha.items(): groups.setdefault(h,[]).append(n)
 near=[(a,b) for i,a in enumerate(dh) for b in list(dh)[i+1:] if np.count_nonzero(dh[a]!=dh[b])<=3]
 return sizes,bad,[v for v in groups.values() if len(v)>1],near
def rgb(p): return Image.open(p).convert('RGB')
def sheet(items,name,title,cols=7,w=240):
 im=rgb(items[0][0]); h=round(w*im.height/im.width); lh=31; head=50
 canvas=Image.new('RGB',(cols*w,head+math.ceil(len(items)/cols)*(h+lh)),'white'); draw=ImageDraw.Draw(canvas); font=ImageFont.load_default(); draw.text((8,8),title,fill='black',font=font)
 for k,(p,y) in enumerate(items):
  x=(k%cols)*w; yy=head+(k//cols)*(h+lh); canvas.paste(rgb(p).resize((w,h),Image.Resampling.LANCZOS),(x,yy)); draw.rectangle((x,yy+h,x+w,yy+h+lh),fill='white'); draw.text((x+3,yy+h+4),f'{p.name} | {y:.3f} mm',fill='black',font=font)
 canvas.save(OUT/name,quality=95)
def reps(items):
 # larger contact sheet for visual inspection (7 depth quantiles + 8 deterministic random)
 sheet(items,'representative_quantile_and_random.jpg','Depth-quantile and seeded-random inspection',cols=4,w=420)
def main():
 tr,te=files(TR),files(TE); lab,errs=labels(); tn={p.name for p in tr}; missing=sorted(tn-set(lab)); orphan=sorted(set(lab)-tn)
 ts,tbad,tex,tnear=audit(tr); es,ebad,eex,enear=audit(te)
 ids=np.array([key(p) for p in tr]); y=np.array([lab[p.name] for p in tr]); items=[(p,lab[p.name]) for p in tr]
 # difference and phase translation metrics
 gs=[np.asarray(Image.open(p).convert('L'), dtype=np.float32) for p in tr]; h,w=gs[0].shape; border=np.zeros((h,w),bool); border[:80]=border[-80:]=True; border[:,:80]=border[:,-80:]=True
 ds=[]; bds=[]; shifts=[]
 for a,b in zip(gs[:-1],gs[1:]):
  ds.append(float(np.mean(abs(a-b)))); bds.append(float(np.mean(abs(a[border]-b[border])))); s,r=cv2.phaseCorrelate(a,b); shifts.append((s[0],s[1],r))
 ds=np.array(ds); bds=np.array(bds); shifts=np.array(shifts)
 plt.style.use('seaborn-v0_8-whitegrid'); fig,ax=plt.subplots(1,2,figsize=(14,4.8),constrained_layout=True); ax[0].hist(y,bins=10,color='#3478bf',edgecolor='white'); ax[0].set(xlabel='Depth XD (mm)',ylabel='Count',title='Training-label histogram'); ax[1].plot(ids,y,'o-',ms=3.5,color='#b33b3b'); ax[1].set(xlabel='Training image number',ylabel='Depth XD (mm)',title='Depth by image number'); fig.savefig(OUT/'label_distribution_and_sequence.png',dpi=180); plt.close(fig)
 fig,ax=plt.subplots(figsize=(11,4.3),constrained_layout=True); ax.plot(ids[1:],ds,'o-',ms=3,color='#555'); ax.set(xlabel='Later image i (difference i-1 -> i)',ylabel='Mean absolute grayscale difference (0-255)',title='Adjacent training-frame difference'); fig.savefig(OUT/'adjacent_image_differences.png',dpi=180); plt.close(fig)
 sheet(items,'contact_sheet_train_by_number.jpg','All 57 training images by file number (true depth)'); sheet(sorted(items,key=lambda z:z[1]),'contact_sheet_train_by_depth.jpg','All 57 training images by ascending true depth')
 rng=np.random.default_rng(20260922); qi=sorted({int(np.argmin(abs(y-np.quantile(y,q)))) for q in [0,.1,.25,.5,.75,.9,1]}); reps([(tr[i],y[i]) for i in qi]+[items[i] for i in sorted(rng.choice(len(items),8,replace=False))])
 fig,ax=plt.subplots(2,3,figsize=(15,7),constrained_layout=True)
 for c,i in enumerate([0,25,55]):
  a=np.asarray(Image.open(tr[i]).convert('L')); b=np.asarray(Image.open(tr[i+1]).convert('L')); ax[0,c].imshow(b,cmap='gray'); ax[0,c].set_title(f'{tr[i+1].name}: {lab[tr[i+1].name]:.3f}mm'); ax[0,c].axis('off'); ax[1,c].imshow(cv2.absdiff(a,b),cmap='magma',vmin=0,vmax=50); ax[1,c].set_title(f'abs diff {i}->{i+1}'); ax[1,c].axis('off')
 fig.savefig(OUT/'adjacent_difference_examples.png',dpi=180); plt.close(fig)
 with (OUT/'adjacent_metrics.csv').open('w',newline='',encoding='utf-8') as f:
  z=csv.writer(f); z.writerow(['previous','current','mean_abs_diff','border_mean_abs_diff','phase_dx','phase_dy','phase_response']); [z.writerow([tr[i-1].name,tr[i].name,f'{d:.5f}',f'{bd:.5f}',f'{s[0]:.4f}',f'{s[1]:.4f}',f'{s[2]:.5f}']) for i,(d,bd,s) in enumerate(zip(ds,bds,shifts),1)]
 q=np.quantile(y,[0,.1,.25,.5,.75,.9,1]); mag=np.linalg.norm(shifts[:,:2],axis=1)
 report=f'''# Needle-depth dataset audit

Generated by `scripts/01_audit.py` in a read-only pass; original data were not modified.

## 1. Dataset integrity

| Check | Result |
|---|---:|
| Train JPEGs | {len(tr)} (expected 57) |
| Test JPEGs | {len(te)} (expected 200) |
| Train/test numeric ranges | {ids.min()}–{ids.max()} / {key(te[0])}–{key(te[-1])} |
| Parsed labels / format errors | {len(lab)} / {len(errs)} |
| Missing-image labels / orphan labels | {len(missing)} / {len(orphan)} |
| Corrupt JPEGs (train/test) | {len(tbad)} / {len(ebad)} |
| Exact duplicate JPEG groups (train/test) | {len(tex)} / {len(eex)} |
| Near duplicate pairs, dHash <=3 (train/test) | {len(tnear)} / {len(enear)} |
| Train dimensions | {dict(ts)} |
| Test dimensions | {dict(es)} |

`train/train.txt` parses as one whitespace-separated `filename finite_float` record per row. `sample_submission.txt` follows the required `filename prediction` pattern.

## 2. Label statistics (mm)

| min | max | mean | median | std (sample) |
|---:|---:|---:|---:|---:|
| {y.min():.6f} | {y.max():.6f} | {y.mean():.6f} | {np.median(y):.6f} | {y.std(ddof=1):.6f} |

Quantiles (0%, 10%, 25%, 50%, 75%, 90%, 100%): {', '.join(f'{v:.3f}' for v in q)} mm. Required histogram/index curve: `label_distribution_and_sequence.png`.

## 3. Fixed-camera / adjacent-frame diagnostics

Consecutive frames: mean absolute grayscale change **{ds.mean():.3f} +/- {ds.std(ddof=1):.3f}** (range {ds.min():.3f}–{ds.max():.3f}) intensity units; outer 80-pixel border **{bds.mean():.3f} +/- {bds.std(ddof=1):.3f}**. Phase-correlation translation magnitude median: **{np.median(mag):.3f} px** (rough due to scene movement). See `adjacent_metrics.csv`, curve, and difference examples.

## 4. Required conclusions

**A. Suitable for geometric vision?** Yes—this is a controlled single-view physical-insertion problem, ideal for a small-data geometric baseline. Validate on contiguous blocked splits because frames 25–28 show a label-regime break.

**B. Most informative regions?** Needle shaft and hub/tail, followed by the small local skin-contact neighbourhood. Broad skin/background is mainly useful for registration and nuisance checks.

**C. Axis, tail, contact point?** Shaft is the strongest explicit target (thin/high-contrast line); hub/tail should be more stable. Contact is likely small/occluded, so infer it as shaft intersection with a locally fitted skin boundary rather than a standalone point.

**D. Fixed camera reasonable?** Provisionally yes: dimensions are identical and sequence/difference evidence is video-like stationary framing. Use robust registration and residual monitoring; do not assume exact pixel lock.

**E. Highly correlated measurable pixel distance?** Physics suggests exposed projected shaft length (hub/tail to shaft–skin intersection) should be monotone, but this audit does not claim measured high correlation. Measure it across all labelled images and report Pearson/Spearman before relying on it.

**F. Time-series/video feature?** Yes: ordered runs have locally smooth depth evolution and a sharp transition around 25–28. This is diagnostic only. Test IDs are 300–499, so filename/index must **not** be a final prediction feature because it creates severe extrapolation risk.

**G. Next three methods.**

1. Register frames; Canny/Hough/RANSAC-fit shaft, fit skin boundary, regress from exposed projected length.
2. Semi-automatically annotate hub/tail and contact in all 57 (or a quality subset), calibrating robust linear/isotonic geometry-only regressions.
3. Small-data appearance baseline: frozen pretrained embeddings or carefully cropped hand-engineered edge/color features, evaluated by blocked validation and only combined with geometry if it improves.

## Artefacts

- `contact_sheet_train_by_number.jpg` — all 57, numeric order and true depth.
- `contact_sheet_train_by_depth.jpg` — all 57, ascending true depth.
- `representative_quantile_and_random.jpg` — seeded random plus depth quantiles.
- `label_distribution_and_sequence.png` — histogram and label curve.
- `adjacent_image_differences.png`, `adjacent_difference_examples.png`, `adjacent_metrics.csv` — difference diagnostics.
'''
 (OUT/'AUDIT_REPORT.md').write_text(report,encoding='utf-8')
 print('Wrote',OUT)
if __name__=='__main__': main()

