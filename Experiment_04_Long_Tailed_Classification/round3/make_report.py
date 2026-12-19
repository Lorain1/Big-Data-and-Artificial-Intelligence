import json, numpy as np, pandas as pd
from pathlib import Path
R=Path(__file__).resolve().parent
rs=json.loads((R/'results.json').read_text('utf-8')); ag=json.loads((R/'aggregate.json').read_text('utf-8')); best=max(ag,key=lambda a:a['oof_mean']); rr=[a for a in rs if a['name']==best['name']]
classes=['airplane','automobile','bird','cat','deer','dog','frog','horse','ship','truck']
L=['# 第三轮：Linear SVM正则化精细优化','','## 结论','保留第二轮候选：SqueezeNet1.1冻结512维特征 → L2 Normalizer → StandardScaler → LinearSVC(C=0.001,class_weight=balanced)。在指定8组参数中，它在三个种子的OOF均排名第一，三种子OOF均值0.4457、标准差0.0071。本轮更小C没有稳定提升，不继续扩展参数搜索。','','## 设置与计算复用','已阅读第二轮报告、summary.csv、代码及缓存。仅复用第一轮378×512特征，核对image_id逐行顺序及缓存SHA256与第二轮一致；没有加载骨干、重新提特征、开展LR或配额实验，没有读取测试图或标签，没有测试预测或提交文件。','C={0.0001,0.0003,0.001,0.003} × class_weight={None,balanced} × seeds={20261117,20261118,20261119}，每组5折StratifiedKFold(shuffle=True)。每折独立拟合StandardScaler与LinearSVC，参数沿用dual=auto、max_iter=20000、random_state=seed。CPU，threadpool_limits=2。基础环境沿用第一轮environment.json，Python 3.14.6、scikit-learn 1.9.0。','24组CV中复用第二轮4组：20261117 C=0.001普通/balanced及20261118/19 C=0.001 balanced；仅补跑其余20组（100次拟合）。原种子划分与第一轮精确一致。所有24组逐一复核ID、分数argmax、OOF F1、折F1及混淆矩阵，均通过；缓存SHA256未改变，无拟合警告。','指标：OOF为每个种子合并378张预测的Macro-F1；折标准差及种子标准差均ddof=0。少数类指标为猫、狗、青蛙、马四类OOF F1平均值。训练表现为各折训练子集Macro-F1均值；gap=训练折均值−验证折均值。三种子只检验划分敏感性，不能视为三个独立数据集。','','## 8组参数的三种子汇总','|方案|20261117 OOF|20261118 OOF|20261119 OOF|OOF均值±种子标准差|折标准差均值|少数类F1均值|训练均值|gap均值|','|---|---:|---:|---:|---:|---:|---:|---:|---:|']
for a in ag:
 row=[r for r in rs if r['name']==a['name']]
 L.append('|'+a['name']+'|'+'|'.join(f"{r['oof']:.4f}" for r in row)+'|'+f"{a['oof_mean']:.4f}±{a['oof_std']:.4f}|{a['mean_fold_std']:.4f}|{a['minority_mean']:.4f}|{a['train_mean']:.4f}|{a['gap_mean']:.4f}|")
L+=['','## 所有24组折指标','|种子|方案|来源|折1|折2|折3|折4|折5|折均值±标准差|训练均值|gap|','|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|']
for r in rs:
 L.append(f"|{r['seed']}|{r['name']}|{r['source']}|"+'|'.join(f'{v:.4f}' for v in r['fold_scores'])+'|'+f"{r['fold_mean']:.4f}±{r['fold_std']:.4f}|{r['train_mean']:.4f}|{r['gap']:.4f}|")
L+=['','## 推荐方案各类别OOF F1','每个种子的F1单独计算；下列均值是三个F1的算术平均，不是独立测试成绩，也不是把重复样本拼接后评分。','|标签|类别|20261117|20261118|20261119|均值±标准差|','|---|---|---:|---:|---:|---:|']
f=np.array([r['class_f1'] for r in rr])
for i,c in enumerate(classes): L.append(f'|{i}|{c}|'+'|'.join(f'{v:.4f}' for v in f[:,i])+f'|{f[:,i].mean():.4f}±{f[:,i].std():.4f}|')
pd.DataFrame({'label':range(10),'class':classes,**{str(r['seed']):r['class_f1'] for r in rr},'mean':f.mean(0),'std':f.std(0)}).to_csv(R/'recommended_class_f1.csv',index=False)
L+=['','## 稳定性、过拟合及第二轮对照','C=0.001 balanced在三个种子中都优于同种子C=0.0001/0.0003/0.003 balanced，且8组中三种子平均少数类F1最高（0.1817）。与第二轮完全相同，未发现值得替换的新方案。','更小C并非更好：balanced C=0.0001/0.0003的OOF均值为0.4104/0.4231，较对照分别下降0.0353/0.0226。虽然训练均值降至0.7332/0.8807，训练验证差距缩小，但泛化评分没有改善；表现符合正则过强导致拟合能力不足。C=0.003 balanced的OOF均值0.4346，训练均值0.9956，差距反而更大。','普通C=0.001的三种子OOF均值0.4266，种子标准差仅0.0003，比balanced稳定，但所有种子都落后，少数类均值也仅0.1372。balanced在全部4个C、全部3个种子的OOF均高于普通权重；针对本轮范围，整体提升具有划分一致性，但不代表每个少数类别都受益。','推荐方案种子间标准差0.0071较小，但各种子的折标准差分别0.1302/0.0436/0.0570，说明种子均值稳定不能掩盖单折波动。猫狗马等少数类样本少，1–2张预测变化就可能明显改变F1。训练均值约0.9700、验证折均值约0.4392，gap约0.5308，过拟合仍明显。','三个种子共用378张数据，且已经反复用于参数选择，因此不能据此声称统计显著性、独立测试收益或给出可信测试置信区间。本轮模型选择依据三种子总体和少数类表现，没有根据单折极值选择。','','## 推荐方案混淆矩阵','行=真实标签，列=预测标签，顺序均为0–9。']
for r in rr:
 L += ['',str(r['seed']),'```text']+[' '.join(f'{v:3}' for v in row) for row in r['confusion']]+['```']
L+=['','## 产物与复现','运行 python "第四次作业/round3/run_round3.py"，随后 python "第四次作业/round3/make_report.py"。前者重建20组缺失实验并复用第二轮4组；后者生成本报告。配置、缓存哈希和种子见config.json。results.json含24组完整折指标、训练指标、各类F1及混淆矩阵；summary.csv为逐次CV汇总；aggregate.csv为三种子聚合。每组*_oof.csv、*_scores.npz、*_class_f1.csv、*_confusion.csv均保存；folds_*.csv保留各种子划分，checks.json记录核验。第一轮特征缓存和第二轮结果均未修改。','本轮完成并停止，等待后续指令。']
(R/'ROUND3_REPORT.md').write_text('\n'.join(L),encoding='utf-8')
print('Report saved. Recommended:',best['name'])
