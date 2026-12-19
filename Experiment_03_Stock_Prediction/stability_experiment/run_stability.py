"""Frozen repeated-CV stability check. No test reads or final predictions.

Run with the previous experiment dependencies: python run_stability.py
All 15 new outer folds are run twice; the second pass checks exact reproduction.
"""
from pathlib import Path
import sys
sys.dont_write_bytecode = True
import io
import json
import hashlib
import zipfile
import platform

import numpy as np
import pandas as pd
import sklearn
from sklearn.model_selection import KFold, train_test_split

HERE = Path(__file__).resolve().parent
PRIOR = HERE.parent/'targeted_experiment'
BASE = HERE.parent/'baseline_experiment'
sys.path.insert(0, str(PRIOR))
import run_targeted as frozen

SEEDS = (20261028, 20261029, 20261030)
REFERENCE_SEED = 20261027
MODELS = ('simple', 'atr8', 'nested_selected')
METRICS = ['MAE', 'MAPE', 'PICP', 'WSMAPE', 'Score']


def sha(data):
    return hashlib.sha256(data).hexdigest()


def prior_hashes():
    return {str(p.resolve()):sha(p.read_bytes()) for folder in [BASE,PRIOR]
            for p in sorted(folder.rglob('*')) if p.is_file()}


def load_data():
    with zipfile.ZipFile(HERE.parent/'student_release.zip') as z:
        raw=z.read('student_release/train.csv')
    expected=json.loads((BASE/'results/data_audit.json').read_text(encoding='utf-8'))['input_sha256']['train.csv']
    assert sha(raw)==expected
    d=pd.read_csv(io.BytesIO(raw))
    assert len(d)==442 and d.sample_id.is_unique
    return d,sha(raw)


def plan(original_hashes, train_hash):
    return dict(reference_seed=REFERENCE_SEED,new_seeds=list(SEEDS),outer_models=list(MODELS),
        inner_candidate_pool=frozen.NAMES,
        algorithm='Import prior run_targeted.py functions without editing them. nested_selected retains its original five inner candidates; only three outer procedures are compared.',
        seed_convention='For each run replace the old base random seed with run_seed at every existing seed formula: outer KFold=seed, outer calibration=seed+fold, inner KFold=seed+100*fold, inner calibration=seed+1000*fold+inner, inner compact=seed+10000*fold+inner, outer compact=seed+fold. All previous offsets remain unchanged.',
        frozen_plan=frozen.PLAN,prior_file_hashes=original_hashes,train_sha256=train_hash,
        decision_rule='Prefer simple unless a candidate mean pooled-OOF Score improvement across the three NEW seeds is >=0.5, its delta is positive for ALL three new seeds, all its 15 validation folds have PICP>=90, its count of sub-90 folds does not exceed simple, and its minimum fold PICP is not below simple. If multiple qualify use highest mean pooled-OOF Score, then larger minimum fold PICP. This is a pragmatic rule, not a significance test.',
        std_ddof=1,reference_excluded_from_new_seed_statistics=True,
        no_test_data=True,repeat_all_experiments_for_reproduction=True)


def compute(d):
    arrays=frozen.derive(d)
    y=d[['target_low','target_high']].to_numpy()
    rows=[];predictions=[];inners=[];members=[];choices=[]
    original_seed=frozen.SEED
    try:
        for seed in SEEDS:
            # Only the base random seed changes. Every prior algorithm is reused.
            frozen.SEED=seed
            for fold,(outer,val) in enumerate(KFold(5,shuffle=True,random_state=seed).split(d),1):
                fit,cal=train_test_split(outer,test_size=.25,random_state=seed+fold)
                assert not(set(fit)&set(cal) or set(fit)&set(val) or set(cal)&set(val))
                assert set(np.r_[fit,cal,val])==set(range(len(d)))
                for role,idx in [('fit',fit),('calibration',cal),('validation',val)]:
                    members.extend(dict(seed=seed,fold=fold,row_index=int(i),sample_id=d.iloc[i].sample_id,role=role) for i in idx)
                chosen,inner=frozen.select_inside_fit(fit,arrays,y,fold)
                inner.insert(0,'seed',seed);inners.append(inner)
                choices.append(dict(seed=seed,fold=fold,selected_model=chosen))
                cache={}
                for name in ('simple','atr8',chosen):
                    if name not in cache:
                        cache[name]=frozen.evaluate(name,fit,cal,val,arrays,y,seed+fold)
                for name in MODELS:
                    pred,met=cache[chosen if name=='nested_selected' else name]
                    rows.append(dict(seed=seed,model=name,fold=fold,n_fit=len(fit),n_calibration=len(cal),n_validation=len(val),**met))
                    predictions.extend(dict(seed=seed,model=name,fold=fold,row_index=int(i),sample_id=d.iloc[i].sample_id,true_low=y[i,0],true_high=y[i,1],pred_low=p[0],pred_high=p[1]) for i,p in zip(val,pred))
    finally:
        frozen.SEED=original_seed
    folds=pd.DataFrame(rows);oof=pd.DataFrame(predictions)
    seed_rows=[]
    for (seed,model),z in oof.groupby(['seed','model'],sort=False):
        z=z.sort_values('row_index')
        assert np.array_equal(z.row_index,np.arange(len(d)))
        f=folds[(folds.seed==seed)&(folds.model==model)]
        score=frozen.metrics(z[['true_low','true_high']],z[['pred_low','pred_high']])
        seed_rows.append(dict(seed=seed,model=model,is_reference=False,**score,
            fold_mean_Score=f.Score.mean(),fold_std_Score=f.Score.std(),
            min_fold_PICP=f.PICP.min(),min_fold_Score=f.Score.min(),
            below_90_folds=int((f.PICP<90).sum()),zero_score_folds=int((f.Score==0).sum()),
            coverage_margin=f.PICP.min()-90))
    summary=pd.DataFrame(seed_rows)
    simple=summary[summary.model=='simple'].set_index('seed').Score
    summary['delta_Score_vs_simple']=[r.Score-simple.loc[r.seed] for r in summary.itertuples()]
    # Directly check common outer validation assignments across all procedures.
    for seed in SEEDS:
        p=oof[oof.seed==seed].pivot(index='row_index',columns='model',values='fold')
        assert (p.nunique(axis=1)==1).all()
    return dict(new_seed_summary=summary,new_fold_metrics=folds,
                new_train_oof_predictions=oof,inner_selection_metrics=pd.concat(inners,ignore_index=True),
                split_membership=pd.DataFrame(members),nested_choices=pd.DataFrame(choices))


def reference():
    s=pd.read_csv(PRIOR/'results/candidate_comparison.csv')
    f=pd.read_csv(PRIOR/'results/fold_metrics.csv')
    o=pd.read_csv(PRIOR/'results/train_oof_predictions.csv')
    s=s[s.model.isin(MODELS)].copy()
    f=f[f.model.isin(MODELS)].copy();f.insert(0,'seed',REFERENCE_SEED)
    # Recompute the stored reference OOF scores; do not rerun or overwrite it.
    for model in MODELS:
        z=o[o.model==model]
        m=frozen.metrics(z[['true_low','true_high']],z[['pred_low','pred_high']])
        for metric in METRICS:
            assert np.isclose(m[metric],s.loc[s.model==model,metric].iloc[0],rtol=0,atol=1e-10)
    s=s.rename(columns={'fold_mean_score':'fold_mean_Score','fold_std_score':'fold_std_Score','failed_folds':'below_90_folds'})
    s.insert(0,'seed',REFERENCE_SEED);s.insert(2,'is_reference',True)
    s['zero_score_folds']=[int((f[f.model==m].Score==0).sum()) for m in s.model]
    s['coverage_margin']=s.min_fold_PICP-90
    s['delta_Score_vs_simple']=s.Score-s.loc[s.model=='simple','Score'].iloc[0]
    cols=['seed','model','is_reference']+METRICS+['fold_mean_Score','fold_std_Score','min_fold_PICP','min_fold_Score','below_90_folds','zero_score_folds','coverage_margin','delta_Score_vs_simple']
    return s[cols],f


def statistics(s,folds):
    rows=[]
    cols=METRICS+['fold_mean_Score','fold_std_Score','min_fold_PICP','min_fold_Score','below_90_folds','zero_score_folds','coverage_margin','delta_Score_vs_simple']
    for model in MODELS:
        t=s[s.model==model]
        for col in cols:
            rows.append(dict(model=model,metric=col,mean=t[col].mean(),min=t[col].min(),max=t[col].max(),std=t[col].std(ddof=1),n_seeds=len(t)))
    stats=pd.DataFrame(rows)
    aggregate=[]
    baseline=folds[folds.model=='simple']
    baseline_min=baseline.PICP.min();baseline_fail=int((baseline.PICP<90).sum())
    for model in MODELS:
        t=s[s.model==model];f=folds[folds.model==model]
        delta=t.delta_Score_vs_simple
        eligible=bool(model!='simple' and delta.mean()>=.5 and (delta>0).all() and f.PICP.min()>=90 and int((f.PICP<90).sum())<=baseline_fail and f.PICP.min()>=baseline_min)
        aggregate.append(dict(model=model,mean_OOF_Score=t.Score.mean(),min_OOF_Score=t.Score.min(),max_OOF_Score=t.Score.max(),std_OOF_Score=t.Score.std(),
            mean_delta=delta.mean(),min_delta=delta.min(),max_delta=delta.max(),std_delta=delta.std(),positive_delta_seeds=int((delta>0).sum()),
            mean_MAE=t.MAE.mean(),mean_MAPE=t.MAPE.mean(),mean_PICP=t.PICP.mean(),mean_WSMAPE=t.WSMAPE.mean(),
            min_fold_PICP=f.PICP.min(),coverage_margin=f.PICP.min()-90,
            total_below_90_folds=int((f.PICP<90).sum()),total_zero_score_folds=int((f.Score==0).sum()),
            mean_fold_Score=f.Score.mean(),std_fold_Score=f.Score.std(),passes_pragmatic_rule=eligible))
    a=pd.DataFrame(aggregate)
    candidates=a[a.passes_pragmatic_rule]
    recommended='simple' if candidates.empty else candidates.sort_values(['mean_OOF_Score','min_fold_PICP'],ascending=False).iloc[0].model
    decision=dict(recommended_model=recommended,decision_standard='Pragmatic threshold and coverage/consistency guard; not a significance test.',
                  aggregate_new_seeds_only=a.to_dict(orient='records'),
                  new_model_trials=0,training_samples=442,reference_is_independent_validation=False,
                  stop_after_this_stability_check=True,test_predictions_created=False)
    return stats,a,decision


def wide_folds(f):
    a=f.pivot(index=['seed','fold'],columns='model',values=['PICP','Score'])
    a=a.reindex(columns=pd.MultiIndex.from_product([['PICP','Score'],MODELS]))
    a.columns=[f'{model}_{metric}' for metric,model in a.columns]
    return a.reset_index()


def report(s,refs,folds,reffolds,a,decision,choices):
    md=frozen.md_table
    reco=decision['recommended_model']
    per_metric=[]
    for model in MODELS:
        z=s[s.model==model]
        for metric in METRICS:
            per_metric.append(dict(model=model,metric=metric,mean=z[metric].mean(),min=z[metric].min(),max=z[metric].max(),std=z[metric].std(ddof=1)))
    lines=['# 股票日线区间预测：重复交叉验证稳定性检验',
        '\n## 最终建议',
        f'最终候选：**{reco}**。本轮完成3个预先指定新种子×5折×3种外层流程，且全部实验重复执行并核对完全一致。前两轮所有文件保持原样，未读取test.csv，未生成测试预测或submission。',
        '442条训练样本均已参与前期OOF分析，本轮只能称为重复交叉验证稳定性检验，不能称为独立验证；不同种子和各折使用大量相同样本，不是独立重复观测。',
        '\n## 冻结设置与比较公平性',
        '直接导入上一轮run_targeted.py，不修改算法、特征、alpha=10、95%校准目标、校准分位数、内部选模规则。仅把原base seed按相同既有偏移公式替换成20261028、20261029、20261030。具体公式见frozen_stability_plan.json。外层均为shuffle=True的5折，每折按25%保留校准集，模型拟合264/265条，校准89条，验证88/89条。三个外层流程共享同一划分；拟合、标准化、校准与内层选择均在对应外层训练折内完成。',
        '仅比较simple、atr8、nested_selected。nested_selected内部继续保留原先冻结的5个候选和3折内层选择，不能删成2个候选而改变算法；这不是新增外层模型。内层选择仅使用外层proper-fit子集，外层校准标签不参与选模。评分直接复用原函数：PICP<90则Score=0，PICP在95封顶；ref保持1.104245、1.127963%、39.065748%。',
        '\n## 每个种子的汇总OOF',
        'MAE为匿名价格单位，MAPE/PICP/WSMAPE为百分数；delta为该种子相对simple的Score差。表内Score是442条OOF拼接后重新计算，fold_mean_Score才是5个验证折Score的平均值，二者不可混用。',
        md(s[['seed','model']+METRICS+['fold_mean_Score','min_fold_PICP','below_90_folds','delta_Score_vs_simple']]),
        '\n## 三个新种子统计',
        '以下统计只包含20261028～20261030，不混入原种子。标准差均用ddof=1。完整五项指标及覆盖/折均分的均值、最小、最大、标准差见new_seed_statistics.csv。',
        md(a[['model','mean_OOF_Score','min_OOF_Score','max_OOF_Score','std_OOF_Score','mean_delta','min_delta','max_delta','std_delta','positive_delta_seeds']]),
        md(a[['model','mean_MAE','mean_MAPE','mean_PICP','mean_WSMAPE','min_fold_PICP','coverage_margin','total_below_90_folds','total_zero_score_folds','mean_fold_Score']]),
        '五项汇总OOF指标在三个新种子下的完整统计：',md(pd.DataFrame(per_metric)),
        '\n## 每折覆盖率与Score',md(wide_folds(folds)),
        '\n## 原20261027结果（仅参考，不纳入三个新种子统计）',
        md(refs[['seed','model']+METRICS+['fold_mean_Score','min_fold_PICP','below_90_folds','delta_Score_vs_simple']]),
        md(wide_folds(reffolds)),
        '\n## 稳定性判断与务实决策']
    for name in ['atr8','nested_selected']:
        z=a.set_index('model').loc[name]
        lines.append(f"{name}：3个新种子中有{int(z.positive_delta_seeds)}个种子Score优于simple，平均差{z.mean_delta:+.4f}分，范围[{z.min_delta:+.4f}, {z.max_delta:+.4f}]；最低折PICP={z.min_fold_PICP:.4f}%，距90%的最小安全余量{z.coverage_margin:+.4f}个百分点，低于90%的折数{int(z.total_below_90_folds)}/15，Score为0的折数{int(z.total_zero_score_folds)}/15。是否达到预先固定务实替换标准：{'是' if z.passes_pragmatic_rule else '否'}。")
    b=a.set_index('model').loc['simple']
    lines.append(f"simple的最低折PICP={b.min_fold_PICP:.4f}%，安全余量{b.coverage_margin:+.4f}个百分点，低于90%的折数{int(b.total_below_90_folds)}/15。覆盖风险比较依据最差折和归零次数，不能只看汇总OOF覆盖率。")
    lines.extend([
        '本轮决策标准在运行前固定：替代方案平均OOF Score提升至少0.5分、3个新种子差值均为正、全部15折PICP≥90%、归零风险不高于simple且最低折覆盖率不更差；否则优先simple。若多个方案符合，以平均OOF Score选择，再比较最低折PICP。这是作业中的务实决策标准，不是统计显著性检验，也不根据某个种子的最高分选择。',
        f'据此推荐 **{reco}**。simple与atr8都使用第9日收盘价作中点，ATR8只改变波幅窗口，复杂度差别很小；nested_selected需要额外内层训练与选择，因此尤其需要可重复且有实际幅度的收益。若微小提升不能通过上述门槛，不值得为其增加流程复杂度。该选择不表示未来覆盖率得到保证；95%是校准目标，并不保证每个有限验证折或未来测试集都达标。',
        '\n## 内层选择记录',md(choices),
        '\n## 复现与产物',
        '运行python run_stability.py。默认完整运行两遍全部15个新外层折并逐表严格比较，保存哈希；检查旧文件哈希未变、原参考OOF指标重算一致、外层划分共享、fit/calibration/validation互斥、每条训练样本在每个种子每个流程下恰有一次OOF预测。所有检查通过。',
        '主要CSV：all_seed_summary.csv（含原参考）、new_seed_statistics.csv、stability_comparison.csv、all_fold_metrics.csv、new_train_oof_predictions.csv、split_membership.csv、inner_selection_metrics.csv、nested_choices.csv。复现记录见reproducibility_check.json，最终候选和规则见final_decision.json。',
        '本轮已停止，不训练全量最终模型，不执行新的实验阶段。等待用户决定是否进入最终提交阶段。'])
    return '\n\n'.join(lines)+'\n'


def main():
    frozen.self_checks()
    assert frozen.NAMES==['simple','atr8','additive','adaptive','compact']
    assert frozen.PLAN==json.loads((PRIOR/'frozen_plan.json').read_text(encoding='utf-8'))
    before=prior_hashes()
    d,train_hash=load_data()
    out=HERE/'results';out.mkdir(parents=True,exist_ok=True)
    p=plan(before,train_hash)
    pp=HERE/'frozen_stability_plan.json'
    if pp.exists():
        assert json.loads(pp.read_text(encoding='utf-8'))==p,'Frozen plan or original inputs changed'
    else:
        pp.write_text(json.dumps(p,ensure_ascii=False,indent=2),encoding='utf-8')
    result=compute(d)
    print('First pass complete: all 15 new outer folds. Starting exact reproduction.',flush=True)
    repeat=compute(d)
    hashes={}
    for name,df in result.items():
        pd.testing.assert_frame_equal(df,repeat[name],check_exact=True)
        payload=df.to_csv(index=False).encode('utf-8')
        hashes[name+'.csv']=sha(payload)
        (out/(name+'.csv')).write_bytes(payload)
    refs,reffolds=reference()
    s=result['new_seed_summary'];f=result['new_fold_metrics']
    stats,a,decision=statistics(s,f)
    all_s=pd.concat([refs,s],ignore_index=True)
    all_f=pd.concat([reffolds.assign(is_reference=True),f.assign(is_reference=False)],ignore_index=True)
    for name,df in [('all_seed_summary',all_s),('all_fold_metrics',all_f),('new_seed_statistics',stats),('stability_comparison',a)]:
        df.to_csv(out/(name+'.csv'),index=False)
    assert prior_hashes()==before,'Previous experiment files changed'
    audit=dict(all_experiments_run_twice=True,exact_dataframe_reproduction=True,
        repeated_output_sha256=hashes,old_experiment_files_unchanged=True,
        prior_file_sha256=before,train_sha256=train_hash,plan_sha256=sha(pp.read_bytes()),
        identical_outer_splits_across_procedures=True,fit_calibration_validation_disjoint=True,
        train_oof_completeness=True,original_reference_metrics_reproduced=True,
        python=platform.python_version(),numpy=np.__version__,pandas=pd.__version__,sklearn=sklearn.__version__,
        test_data_read=False,test_predictions_created=False)
    (out/'reproducibility_check.json').write_text(json.dumps(audit,ensure_ascii=False,indent=2),encoding='utf-8')
    (out/'final_decision.json').write_text(json.dumps(decision,ensure_ascii=False,indent=2),encoding='utf-8')
    (HERE/'稳定性检验报告.md').write_text(report(s,refs,f,reffolds,a,decision,result['nested_choices']),encoding='utf-8')
    print(all_s.to_string(index=False),flush=True)
    print('\nNEW SEED AGGREGATES:\n'+a.to_string(index=False),flush=True)
    print('\nFINAL RECOMMENDATION: '+decision['recommended_model'],flush=True)
    print('PASS: complete reproduction, old files unchanged, split isolation, no test data.',flush=True)


if __name__=='__main__':
    main()
