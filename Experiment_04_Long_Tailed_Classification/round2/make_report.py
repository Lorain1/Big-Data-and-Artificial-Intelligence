import json, numpy as np, pandas as pd
from pathlib import Path
R=Path(__file__).resolve().parent
rs=json.loads((R/'results.json').read_text('utf-8')); qs=json.loads((R/'quota_results.json').read_text('utf-8')); sel=json.loads((R/'selection.json').read_text('utf-8'))
L=['# 第二轮实验报告','','本轮仅复用第一轮378×512特征缓存。未读取测试图像、未提取特征、未下载权重、未生成测试预测或submission.csv。','','## 设置与核验','Python及基础依赖沿用第一轮environment.json；CPU，threadpool_limits=2。特征ID与train.csv逐行匹配，原种子折划分与第一轮folds.csv完全一致；C=0.1普通及balanced两个SVM对照得分与第一轮精确一致。所有模型无拟合警告。','预处理不变：L2 Normalizer → 每折训练数据拟合StandardScaler → 分类器。LinearSVC使用dual=auto、max_iter=20000；LR采用lbfgs的多分类softmax交叉熵，L2（scikit-learn 1.9以l1_ratio=0配置），max_iter=5000。class_weight由折内训练标签确定，无全局拟合变换。','主指标为合并OOF Macro-F1；折内指标也显式包含全部10类；所有标准差ddof=0。训练表现为5折训练子集Macro-F1均值，gap=训练均值−验证折均值。少数类指标定义为样本数<20的cat/dog/frog/horse四类F1均值。','','## 原种子20261117：完整比较','|方案|OOF|折1|折2|折3|折4|折5|折均值±标准差|训练均值|gap|少数类F1|','|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|']
for r in rs[:14]:
 L.append('|'+r['name']+'|'+f"{r['oof']:.4f}|"+'|'.join(f'{v:.4f}' for v in r['fold_scores'])+'|'+f"{r['fold_mean']:.4f}±{r['fold_std']:.4f}|{r['train_mean']:.4f}|{r['gap']:.4f}|{r['minority_f1']:.4f}|")
L+=['','## 两个候选与三种子稳定性','原种子各家族选OOF最高方案，结合少数类及折间稳定性检查：SVM C=0.001 balanced的OOF最高且其少数类F1为SVM组最高，但原种子折标准差0.1302较大，必须追加种子验证；LR C=0.01普通的OOF为LR组最高、训练验证差距较小，少数类F1为0.2051。LR C=1普通虽少数类更好且折标准差稍小，但训练F1=1、OOF没有优势，因此保留更强正则的LR作为家族对照。候选在新增种子运行前固定，不根据新增结果换候选。','|候选|种子|OOF|折均值±标准差|少数类F1|','|---|---:|---:|---:|---:|']
for s in sel:
 rr=[r for r in rs if r['name']==s['name']]
 for r in rr: L.append(f"|{r['name']}|{r['seed']}|{r['oof']:.4f}|{r['fold_mean']:.4f}±{r['fold_std']:.4f}|{r['minority_f1']:.4f}|")
 vals=[r['oof'] for r in rr]; L.append(f"|三种子OOF均值±标准差（{s['name']}）|—|{np.mean(vals):.4f}±{np.std(vals):.4f}|—|—|")
L+=['','## 配额实验（独立探索）','课件原文：“测试集公开378张图片，类别比例与训练集相同。”结合训练/测试数量相等，可使用固定配额[56,100,42,10,24,13,18,8,75,32]。不是从各验证折真实标签统计配额。','设真实总数n_c、固定预测数q_c，则Macro-F1=mean_c 2TP_c/(n_c+q_c)。在n_c=q_c的已知配额条件下，以概率替代正确指示，期望目标是sum_i,c p_ic*z_ic/(10*n_c)。将每类展开为n_c个槽位，使用scipy.optimize.linear_sum_assignment最小化负权重，得到精确配额解。分配函数只接收概率矩阵与固定常量配额，不接收真实标签；真实标签仅用于事后评分。该目标是概率代理，要求概率估计适当；没有额外校准或先验修正。balanced LR的概率还可能受加权训练先验影响。','这里是在合并378张OOF上做一次分配。虽然每个样本的概率来自未训练该样本的模型，但其他折模型训练中包含它的标签，分配又联合使用全部行，可能产生间接依赖；分层划分也使用标签。因此它不构成严格独立的联合验证集，不是对真实测试配额收益的无偏估计。没有使用标签选择分配权重或调节配额，也没有按验证折真实数量分配。','|LR方案|种子|普通argmax OOF|配额OOF|差值|','|---|---:|---:|---:|---:|']
for q in qs: L.append(f"|{q['name']}|{q['seed']}|{q['argmax_oof']:.4f}|{q['quota_oof']:.4f}|{q['delta']:+.4f}|")
L+=['','固定LR C=0.01普通三种子配额结果0.4405/0.4541/0.4326，对照0.4459/0.4144/0.4148；两次提高、一次降低。仅可认为值得独立验证，不足以主张稳定提升，也不应选择原种子配额最高的LR后声称收益。','','## 六个结论与推荐','1. 更强正则化有效：原划分SVM balanced从C=0.1的0.3844提高至C=0.001的0.4477（+0.0633）；普通权重也从0.3812提高至0.4262。SVM在所测范围最佳C=0.001，位于边界，不能宣称全局最优。LR原种子最佳C=0.01普通0.4459，但与C=1普通0.4457几乎相同。','2. 最终推荐SVM C=0.001 balanced：三种子OOF均高于LR C=0.01普通，新增种子也保持0.4362–0.4533。仅验证了两候选，不能证明它优于所有未追加验证的配置。','3. balanced不是通用收益：原种子SVM C=0.001少数类F1从0.1243提高到0.1843，OOF从0.4262提高到0.4477；但C=0.01少数类基本不变，C=0.1略降。LR C=0.01及C=1的balanced反而降低整体及少数类F1。没有为普通SVM追加种子，因此尚不能将balanced本身的提升称为跨种子已证实。','4. 推荐方案的跨种子绝对表现较稳定，但原种子折间波动仍大，训练均值约0.97、验证约0.44，明显过拟合仍在。三个种子使用相同378张，不能当成三个独立数据集；额外种子也非独立留出测试。第一轮对照只在原种子验证，本轮不声称已完成跨种子相对第一轮的配对显著性检验。','5. 配额有潜力但提升不一致，且存在合并OOF联合分配的间接依赖，不纳入主方案推荐。','6. 暂无必要立即更换骨干：仅正则化已带来明显收益，但猫狗马仍弱。下一轮优先①在固定特征上小范围验证更小SVM C（如0.0001/0.0003），普通与balanced成对比较并固定多种子；②若少数类仍停滞，才评估一个更强轻量ImageNet骨干（如MobileNetV2），沿用相同划分进行公平对比，不优先CNN微调。','','## 各方案各类F1与混淆矩阵','以下覆盖原种子全部14组及两候选的新增种子；类别顺序0飞机、1汽车、2鸟、3猫、4鹿、5狗、6青蛙、7马、8船、9卡车。混淆矩阵行=真实、列=预测。']
for r in rs:
 L+=['',f"### {r['seed']} / {r['name']}",'各类F1：'+', '.join(f'{i}:{f:.4f}' for i,f in enumerate(r['class_f1'])),'```text']
 L+=[' '.join(f'{v:3}' for v in row) for row in r['confusion']]; L+=['```']
L+=['','## 复现与产物','在项目根目录运行 python "第四次作业/round2/run_round2.py"；然后 python "第四次作业/round2/make_report.py"。不需要ONNX或PyTorch，也不重新计算特征。config.json含全部参数与缓存SHA256；summary.csv和results.json含18次CV完整结果；selection.json保留候选选取时结果；每次CV的*_oof.csv含ID、标签、折号及预测，*_scores.npz含ID、类别顺序及378×10概率或决策分数。各类F1、混淆矩阵另存CSV。配额预测另存*_quota.csv，quota_results.json含配额F1、混淆矩阵及配额核验。checks.json记录原划分及第一轮对照匹配。']
(R/'ROUND2_REPORT.md').write_text('\n'.join(L),encoding='utf-8')
pd.DataFrame([{k:v for k,v in q.items() if k not in ['class_f1','confusion','counts']} for q in qs]).to_csv(R/'quota_summary.csv',index=False)
for s in sel:
 a=[r['oof'] for r in rs if r['name']==s['name']]; print(s['name'],np.mean(a),np.std(a))
