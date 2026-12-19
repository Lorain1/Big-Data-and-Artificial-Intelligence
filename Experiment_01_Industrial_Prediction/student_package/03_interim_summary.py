"""Read completed CatBoost F0-F4 checkpoints and summarize only; NEVER trains."""
from pathlib import Path
import importlib.util,json
import pandas as pd
import numpy as np
ROOT=Path(__file__).resolve().parent
spec=importlib.util.spec_from_file_location('stage2',ROOT/'02_feature_validation.py'); s2=importlib.util.module_from_spec(spec); spec.loader.exec_module(s2)
OUT=ROOT/'stage3_tables'
months=['2024-08','2024-09','2024-10']; targets=['target_output','target_duration']
source=json.loads((OUT/'run_manifest.json').read_text())
parts=[]; recs=[]
for fs in ['F0','F1','F2','F3','F4']:
    for month in months:
        for target in targets:
            stem=f'CatBoost_{fs}_{month}_{target}'
            r=json.loads((ROOT/'stage3_checkpoints'/(stem+'.json')).read_text())
            assert r['signature']==source['signature']
            recs.append(r); parts.append(pd.read_csv(ROOT/'stage3_checkpoints'/(stem+'_pred.csv')))
pred=pd.concat(parts,ignore_index=True)
labels=pd.read_csv(ROOT/'samples_train.csv')[['sample_id',*targets]]
rows=[]; tr=[]; allwide=[]
for fs,g in pred.groupby('feature_set'):
    a=g[g.target=='target_output'][['sample_id','month','y_true','prediction']].rename(columns={'y_true':'y_output','prediction':'pred_output'})
    b=g[g.target=='target_duration'][['sample_id','month','y_true','prediction']].rename(columns={'y_true':'y_duration','prediction':'pred_duration'})
    w=a.merge(b,on=['sample_id','month'],validate='one_to_one'); w['feature_set']=fs; w['model']='CatBoost'
    assert len(w)==934 and set(w.month)==set(months)
    check=w.merge(labels,on='sample_id',validate='one_to_one')
    np.testing.assert_allclose(check.y_output,check.target_output); np.testing.assert_allclose(check.y_duration,check.target_duration)
    d={m:s2.competition_score(v.y_output,v.pred_output,v.y_duration,v.pred_duration) for m,v in w.groupby('month')}
    row=dict(model='CatBoost',feature_set=fs,Aug_Score=d[months[0]],Sep_Score=d[months[1]],Oct_Score=d[months[2]],Mean_Score=np.mean(list(d.values())),Std_Score=np.std(list(d.values()),ddof=0),Pooled_OOF_Score=s2.competition_score(w.y_output,w.pred_output,w.y_duration,w.pred_duration))
    rows.append(row); allwide.append(w)
    for target,y,pr in [('target_output','y_output','pred_output'),('target_duration','y_duration','pred_duration')]:
        wm={m:s2.wmape(v[y],v[pr]) for m,v in w.groupby('month')}
        tr.append(dict(model='CatBoost',feature_set=fs,target=target,Aug_WMAPE=wm[months[0]],Sep_WMAPE=wm[months[1]],Oct_WMAPE=wm[months[2]],Mean_WMAPE=np.mean(list(wm.values())),Std_WMAPE=np.std(list(wm.values()),ddof=0),Pooled_OOF_WMAPE=s2.wmape(w[y],w[pr])))
joint=pd.DataFrame(rows); target=pd.DataFrame(tr)
a=joint[joint.feature_set=='F3'].iloc[0]; b=joint[joint.feature_set=='F4'].iloc[0]
metrics=['Aug_Score','Sep_Score','Oct_Score','Mean_Score','Pooled_OOF_Score']
delta=pd.DataFrame([{'comparison':'F4 minus F3',**{f'Delta_{c}':b[c]-a[c] for c in metrics}}])
ds=[b[c]-a[c] for c in ['Aug_Score','Sep_Score','Oct_Score']]
verdict='Unstable' if min(ds)<0<max(ds) else 'Stable positive' if sum(x>0 for x in ds)>=2 and b.Pooled_OOF_Score>a.Pooled_OOF_Score else 'No useful gain'
delta['verdict']=verdict
trdiff=[]
for t in targets:
    old=target[(target.target==t)&(target.feature_set=='F3')].iloc[0]; new=target[(target.target==t)&(target.feature_set=='F4')].iloc[0]
    trdiff.append(dict(target=t,**{f'Delta_{c}':new[c]-old[c] for c in ['Aug_WMAPE','Sep_WMAPE','Oct_WMAPE','Mean_WMAPE','Pooled_OOF_WMAPE']}))
rank=joint.sort_values(['Pooled_OOF_Score','Mean_Score','Oct_Score','Std_Score'],ascending=[False,False,False,True]); best=rank.iloc[0]
for name,df in [('interim_joint_scores',joint),('interim_target_scores',target),('interim_event_ablation',delta),('interim_event_target_delta',pd.DataFrame(trdiff)),('interim_ranking',rank)]: df.to_csv(OUT/(name+'.csv'),index=False,encoding='utf-8-sig')
pd.concat(allwide,ignore_index=True).to_csv(ROOT/'stage3_interim_oof_predictions.csv',index=False,encoding='utf-8-sig')
allrecords=pd.read_csv(OUT/'model_feature_screening.csv'); extra=allrecords[allrecords.feature_set=='F5'][['model','feature_set','month','target','wmape','best_iteration']]
status=dict(status='PAUSED_BY_USER_AFTER_F4',completed_requested_regressors=30,completed_F5_regressors_before_pause=len(extra),LightGBM_started=False,XGBoost_started=False,interrupted_job='CatBoost F5 2024-09 target_duration',resume_requires_user_instruction=True)
(OUT/'PAUSED_AFTER_F4.json').write_text(json.dumps(status,ensure_ascii=False,indent=2),encoding='utf-8')
summary=['==============================\nINTERIM SUMMARY\n==============================',
    '仅CatBoost F0–F4，全部三折×双目标30个回归器已完成。所有结果均为Frozen-History验证。',s2.md(joint),
    'F3 vs F4 EVENT 消融：差值均为 F4−F3，Score越高越好。',s2.md(delta),
    '分目标WMAPE（越低越好；比例值，0.15=15%）：',s2.md(target[target.feature_set.isin(['F3','F4'])]),
    'EVENT分目标差值（负值为改善）：',s2.md(pd.DataFrame(trdiff)),
    f'EVENT verdict: {verdict}。8/9/10月联合Score差为 '+', '.join(f'{x:+.6f}' for x in ds)+f'；pooled差为 {b.Pooled_OOF_Score-a.Pooled_OOF_Score:+.6f}。跨月方向不一致，不能认定稳定增益；EVENT发布时间仍待确认，只作候选。',
    f'当前F0–F4最优（优先pooled OOF，其次mean/October/std）：CatBoost {best.feature_set}；Pooled={best.Pooled_OOF_Score:.6f}，Mean={best.Mean_Score:.6f}，Std={best.Std_Score:.6f}。',
    '状态：训练已停止。用户暂停指令到达时F4已完成，F5已有3个完成回归器；在运行的第4个已中断。已完成F5结果全部保留，但不纳入本次F0–F4排名。LightGBM/XGBoost尚未启动。']
report=['# Stage 3 Interim Report：暂停于F4后','\n\n'.join(summary),
    '## 指标与验证',
    'Mean Score是三月等权平均；Std为population std，ddof=0。Pooled OOF将8/9/10月934个预测拼接后按官方公式重算，不是三折分数的简单平均。验证真实标签只用于评价/早停，不进入冻结历史特征。当前属于模型开发验证，因使用同折早停与配置选择，不能视作独立最终测试估计。',
    '训练前已通过11项检查。此前发现Stage2冻结矩阵多列赋值错位，已按字段名对齐修复并重建；Baseline未改变。本次30个模型全部在修复与完整检查通过后训练。',
    '## F0–F4分目标完整表',s2.md(target),
    '## 暂停前已完成但不纳入本次排名的F5记录',s2.md(extra),
    '用户指令到达时F5已启动，此处如实保留；未声称它从未开始。中断中的F5/2024-09/target_duration没有完成检查点，不计入成果。',
    '## 文件',
    '- 03_model_screening.py：完整实验代码，已增加用户暂停标记检查，当前直接运行会拒绝启动训练。\n- 03_interim_summary.py：只读取检查点生成本报告，不训练模型。\n- stage3_tables/interim_joint_scores.csv、interim_target_scores.csv、interim_event_ablation.csv：本次主要结果。\n- stage3_interim_oof_predictions.csv：F0–F4全部验证预测（含真值供复核），无11月预测。\n- stage3_tables/model_feature_screening.csv 与 stage3_checkpoints/：保留全部已完成33个回归器结果。\n- stage3_tables/PAUSED_AFTER_F4.json：用户暂停状态。',
    '**已停止，不再训练新模型，等待进一步指令。未预测11月、未生成submission。**']
(ROOT/'stage3_interim_report.md').write_text('\n\n'.join(report)+'\n',encoding='utf-8')
(ROOT/'stage3_report.md').write_text('# Stage 3 已按用户指令暂停\n\nF0–F4完整阶段性结果见 [stage3_interim_report.md](stage3_interim_report.md)。\n\nF5仅保留暂停前完成的3项，不参与本次排名；LightGBM/XGBoost未启动。全部后续训练已停止。\n',encoding='utf-8')
(OUT/'interim_summary.txt').write_text('\n\n'.join(summary)+'\n',encoding='utf-8')
print('\n\n'.join(summary))
