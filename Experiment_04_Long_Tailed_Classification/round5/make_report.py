from pathlib import Path
import json,numpy as np,pandas as pd
R=Path(__file__).resolve().parent
rs=json.loads((R/'results.json').read_text('utf-8')); source=json.loads((R/'model_source.json').read_text('utf-8'))
A=[a for a in rs if a['preprocess']=='official_crop']; B=[a for a in rs if a['preprocess']=='direct224']
def avg(rows,key): return float(np.mean([a[key] for a in rows]))
agg=[]
for name,rows in [('official_crop',A),('direct224',B)]:
 vals=[a['oof'] for a in rows]; agg.append({'preprocess':name,'oof_mean':float(np.mean(vals)),'oof_std':float(np.std(vals)),'minority_mean':avg(rows,'minority_f1'),'train_mean':avg(rows,'train_mean'),'validation_fold_mean':avg(rows,'fold_mean'),'gap_mean':avg(rows,'gap'),'mean_fold_std':avg(rows,'fold_std')})
pd.DataFrame(agg).to_csv(R/'aggregate.csv',index=False)
delta=avg(B,'oof')-avg(A,'oof'); wins=sum(b['oof']>a['oof'] for a,b in zip(A,B))
L=['# 第五轮：MobileNetV2预处理消融','','## 结论与最终候选','保留第四轮官方预处理：RGB → 短边双线性缩放256 → 中心裁剪224×224 → ImageNet归一化 → MobileNetV2冻结1280维GAP特征 → L2 Normalizer → StandardScaler → LinearSVC(C=0.001,class_weight=balanced)。','直接缩放224在三个种子均下降，未达到平均提升≥0.005和至少两个种子提高的条件；少数类整体也恶化。不采用直接缩放，不扩展其他实验。','可以进入最终模型训练阶段：预处理、特征与分类器配置已固定，下一步可在全部378张训练样本上拟合最终Normalizer/StandardScaler/LinearSVC。最终训练中StandardScaler应仅拟合全部训练特征，不能在测试特征上拟合。尚未执行最终训练、测试预测或提交生成；需等待后续指令。','','## 控制变量与复现核验','A直接复用第四轮C=0.001 balanced的三个CV结果、OOF及决策分数，没有重新提取A特征或训练A分类器。B仅新增一次378张训练图片的特征提取及3次5折CV（15次拟合）。没有读取测试图片、测试标签、测试分布或外部标签。','两者使用同一个第四轮mobilenet_feature_extractor.onnx文件，分类头前GlobalAveragePool节点mobilenetv20_features_pool0_fwd，输出[1,1280,1,1]展平1280维；权重及BatchNorm统计固定。原始权重SHA256：','`'+source['sha256']+'`','裁剪后提取器SHA256：`'+source['extractor_sha256']+'`。原权重、提取器、第四轮缓存及结果运行前后SHA256不变，见checks.json和model_source.json。','A：短边双线性缩放256、中心裁剪224。B：直接双线性缩放224，无裁剪。两者其余转换代码一致：Pillow RGB，float32，/255，mean=[0.485,0.456,0.406]、std=[0.229,0.224,0.225]，每通道归一化后float32张量。B的实际缓存为378×1280，含ID、原模型/提取器哈希及预处理JSON，重新运行时会核对并复用缓存。','分类器完全固定：Normalizer() → 每折训练子集拟合StandardScaler() → LinearSVC(C=0.001,class_weight=balanced,dual=auto,max_iter=20000,random_state=seed)。种子20261117/18/19，StratifiedKFold(5,shuffle=True)与第三、四轮保存划分逐ID相同。CPU ONNX Runtime；依赖沿用第四轮，无下载或安装。','OOF为每种子378张合并预测的Macro-F1；所有标准差ddof=0。少数类=猫/狗/青蛙/马。训练指标是5折训练子集F1均值；gap=训练折均值−验证折均值。全部6组保存的OOF、分数argmax、各类F1、折F1和混淆矩阵核验通过，无拟合警告。','','## 三个种子OOF对比','|种子|A官方裁剪|B直接缩放|B−A|','|---|---:|---:|---:|']
for a,b in zip(A,B): L.append(f"|{a['seed']}|{a['oof']:.4f}|{b['oof']:.4f}|{b['oof']-a['oof']:+.4f}|")
L+=['','|方案|三种子OOF均值±标准差|少数类平均F1|训练均值|验证折均值|gap|','|---|---:|---:|---:|---:|---:|']
for a in agg: L.append(f"|{a['preprocess']}|{a['oof_mean']:.4f}±{a['oof_std']:.4f}|{a['minority_mean']:.4f}|{a['train_mean']:.4f}|{a['validation_fold_mean']:.4f}|{a['gap_mean']:.4f}|")
L+=['','## 各种子5折表现','|种子|方案|折1|折2|折3|折4|折5|折均值±标准差|训练均值|gap|','|---|---|---:|---:|---:|---:|---:|---:|---:|---:|']
for r in rs: L.append(f"|{r['seed']}|{r['preprocess']}|"+'|'.join(f'{v:.4f}' for v in r['fold_scores'])+f"|{r['fold_mean']:.4f}±{r['fold_std']:.4f}|{r['train_mean']:.4f}|{r['gap']:.4f}|")
L+=['','## 各类别F1：逐种子及均值','类别均值是三个种子F1的算术平均，不合并重复图片当独立样本。','|类别|A 17/18/19|B 17/18/19|A均值|B均值|差值|','|---|---|---|---:|---:|---:|']
classes=['airplane','automobile','bird','cat','deer','dog','frog','horse','ship','truck']; classrows=[]
for i,c in enumerate(classes):
 av=[a['class_f1'][i] for a in A]; bv=[b['class_f1'][i] for b in B]; d=float(np.mean(bv)-np.mean(av))
 L.append('|'+c+'|'+'/'.join(f'{v:.4f}' for v in av)+'|'+'/'.join(f'{v:.4f}' for v in bv)+f'|{np.mean(av):.4f}|{np.mean(bv):.4f}|{d:+.4f}|')
 classrows.append({'label':i,'class':c,**{f'A_{r["seed"]}':r['class_f1'][i] for r in A},**{f'B_{r["seed"]}':r['class_f1'][i] for r in B},'A_mean':np.mean(av),'B_mean':np.mean(bv),'delta':d})
pd.DataFrame(classrows).to_csv(R/'class_f1_comparison.csv',index=False)
L+=['','## 分析与选择门槛',f'B−A三种子OOF平均差为{delta:+.6f}，改善种子数{wins}/3，未达到≥0.005及≥2种子的门槛。','鸟F1均值0.4212→0.4247，仅+0.0035；马0→0.0606，改善仍很有限，不能弥补猫0.3105→0.2297、狗0.2257→0.1449、青蛙0.5460→0.3425的下降。直接缩放少数类平均F1从0.2706下降至约0.1944，不满足整体不明显恶化条件。',f"直接缩放的训练均值{avg(B,'train_mean'):.4f}与A的{avg(A,'train_mean'):.4f}接近，但OOF更低，gap从{avg(A,'gap'):.4f}增至{avg(B,'gap'):.4f}。种子间标准差也增大，未缓解过拟合或划分敏感性。保留完整图像信息不必然对预训练特征更有效；本实验不能进一步归因于目标大小、边缘信息或语义表征，未开展这些额外诊断。",'官方方案虽优于直接缩放，训练/验证差距仍大，不能据此保证测试成绩。三种子共用378张图片，只检验划分稳定性；历轮反复选型存在选择偏差，0.005为实用门槛，不是显著性标准。','','## 混淆矩阵','行=真实标签，列=预测标签，顺序0–9（与上表一致）。']
for r in rs: L+=['',f"### {r['seed']} / {r['preprocess']}",'```text']+[' '.join(f'{v:3}' for v in row) for row in r['confusion']]+['```']
L+=['','## 文件与运行','项目根目录运行 python "第四次作业/round5/run_round5.py"，再运行 python "第四次作业/round5/make_report.py"。模型/依赖均复用本地，特征有缓存则不重复前向传播。model_source.json记录哈希与预处理；config.json记录分类器、种子、筛选门槛和缓存哈希；mobilenet_direct224_features.npz为B特征缓存；results.json/summary.csv含6组完整结果，aggregate.csv与class_f1_comparison.csv为对照；每组*_oof.csv、*_scores.npz、*_class_f1.csv、*_confusion.csv均已保存；checks.json为核验结果。','本轮完成并停止。未自行开展最终训练或任何额外实验。']
(R/'ROUND5_REPORT.md').write_text('\n'.join(L),encoding='utf-8')
(R/'recommendation.json').write_text(json.dumps({'preprocessing':'official_resize256_center_crop224','C':.001,'class_weight':'balanced','direct_minus_official_oof':delta,'direct_improved_seeds':wins,'ready_for_final_training':True,'final_training_executed':False},indent=2),encoding='utf-8')
print(pd.DataFrame(agg).to_string(index=False))
