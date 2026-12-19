import json, hashlib, zipfile, xml.etree.ElementTree as ET
from pathlib import Path
r=Path(__file__).resolve().parent
results=json.loads((r/'results.json').read_text('utf-8')); best=max(results,key=lambda x:x['oof_macro_f1']); audit=json.loads((r/'audit.json').read_text('utf-8'))
lines=['# 第一轮基线实验（实际运行结果）','','## 数据与环境','训练/测试各378张，756张均为32×32 RGB；标签0–9。未发现解码失败、常量图、像素完全重复图片（包含跨集合）、重复ID或训练测试ID重叠。CSV与图片ID一一对应。按类别抽查每类前7张的联系图，未发现明显类别映射错位；未逐图人工复核全部标签，也未做近重复检测。','类别数量（0–9）：56、100、42、10、24、13、18、8、75、32。提交要求image_id,label两列；image_id不含扩展名。本轮没有测试预测或提交文件。','Python 3.14.6，Windows 11，NumPy 2.4.6，pandas 3.0.3，scikit-learn 1.9.0，scikit-image 0.26.0，Pillow 12.3.0，ONNX Runtime 1.32.0。未安装PyTorch/torchvision；nvidia-smi不可用，GPU硬件未能确认；实际全部使用CPU。项目vendor内补充onnx 1.23.2、ml_dtypes 0.7.0。','','## 方案与复现','随机种子20261117，StratifiedKFold(n_splits=5,shuffle=True)，所有方案共用folds.csv。OOF按378张合并计算；各折指标显式包括10类，标准差ddof=0。','A：RGB HOG，9方向，4×4像素cell，2×2 cell block，L2-Hys，1764维；每折StandardScaler→RBF SVC，gamma=scale，C∈{0.1,1}，class_weight∈{None,balanced}。','B：ImageNet预训练SqueezeNet1.1 ONNX（约4.96MB），冻结权重，RGB双线性缩放224×224，/255及ImageNet均值标准差归一化；取最后fire模块Concat，空间全局平均池化得到512维。每折L2 Normalizer→StandardScaler→LinearSVC，C∈{0.1,1}，class_weight∈{None,balanced}，max_iter=20000，dual=auto。','模型来源：https://github.com/onnx/models/blob/main/validated/vision/classification/squeezenet/model/squeezenet1.1-7.onnx 。权重SHA256及特征节点记录于pretrained.json。模型仅用作通用特征提取；没有使用外部CIFAR标签或匹配原始数据集。','冻结、逐图且无数据拟合的特征只提取一次；标准化和分类器仅在每折训练子集拟合。balanced权重由每折训练标签计算。未使用测试集拟合任何变换或选择参数。','','## 全部8组结果','|方案|OOF Macro-F1|折1|折2|折3|折4|折5|均值±标准差|','|---|---:|---:|---:|---:|---:|---:|---:|']
for a in results:
    lines.append('|'+a['name']+'|'+f"{a['oof_macro_f1']:.4f}|"+'|'.join(f'{v:.4f}' for v in a['folds'])+'|'+f"{a['fold_mean']:.4f} ± {a['fold_std']:.4f}|" )
lines+=['','## 最优方案各类F1','|标签|类别|数量|OOF F1|','|---|---|---:|---:|']
for i,(c,f) in enumerate(zip(audit['classes'],best['class_f1'])): lines.append(f"|{i}|{c['class']}|{audit['counts'][str(i)]}|{f:.4f}|")
lines+=['','混淆矩阵：行=真实标签、列=预测标签，顺序均为0–9。','```text','       '+' '.join(f'{i:3}' for i in range(10))]
for i,row in enumerate(best['confusion_matrix']): lines.append(f'{i:3}    '+' '.join(f'{v:3}' for v in row))
lines+=['```','','## 分析与下一轮建议','最优方案OOF 0.3844，折均值0.3795±0.0848；普通权重0.3812，balanced仅提高0.0032，且折标准差更大，不能据此断言类别平衡稳定有效。保留普通权重为对照，balanced作为本轮暂定最优。','汽车→卡车10张、卡车→汽车12张；飞机→船10张、船→飞机9张。猫、狗和马各只有1张OOF预测正确，少数类是主要短板。horse每折仅1–2张验证图，cat每折2张，少量样本变化即可显著改变Macro-F1。','迁移学习各配置训练折Macro-F1均为1.0000，而OOF约0.38，提示明显过拟合风险。HOG C=0.1则严重欠拟合。8组在同一5折上比较存在选择乐观偏差，本轮结果不是独立测试成绩；不应将0.0032的小差异解读为可靠提升。','下一轮优先：①复用512维缓存，比较更强正则的Linear SVM（如C=0.001/0.01）或L2 Logistic Regression，保持普通/balanced成对比较；②先固定候选，再用2–3个额外种子的分层5折评估稳定性。若后续仍受特征限制，再考虑一个更强的轻量ImageNet骨干，不优先微调CNN。','','## 文件与运行','在项目根目录运行：python "第四次作业/baseline_round1/run_baselines.py"。依赖和权重已保留，离线可复跑，缓存避免重复前向传播。run_baselines.py是主程序，config.json记录配置，folds.csv记录划分，results.json含每个方案的各类F1及混淆矩阵，oof_predictions.csv保留逐图OOF，comparison.csv为汇总。两个npz缓存按train.csv顺序存储并附image_id。若改动数据或预处理，应删除对应缓存后重跑。','首次安装依赖的命令：python -m pip install onnx==1.23.2 ml_dtypes==0.7.0 --target "第四次作业/baseline_round1/vendor" --no-deps 。基础环境版本见environment.json。']
(r/'REPORT.md').write_text('\n'.join(lines),encoding='utf-8')
p=r/'transfer_unavailable.json'
if p.exists(): p.unlink()
checks={p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in [r.parent/'student_package.zip',r.parent/'assignment_with_macro_f1.pptx',r.parent/'data/train.csv',r/'run_baselines.py']}
(r/'input_code_sha256.json').write_text(json.dumps(checks,indent=2),encoding='utf-8')
z=zipfile.ZipFile(r.parent/'assignment_with_macro_f1.pptx')
(r/'assignment_text.txt').write_text('\n'.join(' '.join(ET.fromstring(z.read(n)).itertext()) for n in z.namelist() if n.startswith('ppt/slides/slide') and n.endswith('.xml')),encoding='utf-8')
print('report saved')
