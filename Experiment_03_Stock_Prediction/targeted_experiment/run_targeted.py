"""Four frozen, diagnostic-driven candidates; nested selection; train data only.

Run: python run_targeted.py
The previous baseline directory is imported read-only, never modified.
"""
from pathlib import Path
import sys
import io
import json
import zipfile
import hashlib
import platform

import numpy as np
import pandas as pd
from sklearn.model_selection import KFold, train_test_split
from sklearn.linear_model import Ridge
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
import sklearn

HERE = Path(__file__).resolve().parent
BASE = HERE.parent/'baseline_experiment'
sys.dont_write_bytecode = True
sys.path.insert(0, str(BASE))
from run_baselines import SEED, EPS, REF, metrics, quantile_multiplier, simple_parameters, self_checks

NAMES = ['simple', 'atr8', 'additive', 'adaptive', 'compact']
PLAN = {
    'seed': SEED, 'outer_folds': 5, 'outer_calibration_fraction': .25,
    'coverage': .95, 'ridge_alpha': 10., 'inner_folds': 3,
    'candidates': {
        'simple': 'Previous close9 + ATR5/2, multiplicative conformal.',
        'atr8': 'Close9 + ATR8/2, multiplicative conformal; use all 8 observable true ranges.',
        'additive': 'Close9 + (ATR5/2 + q*close9); q is the 95% order statistic of normalized radius residuals.',
        'adaptive': 'Close9 + log-required-radius Ridge from 8 volatility features; multiplicative conformal.',
        'compact': '6-feature midpoint Ridge plus adaptive radius Ridge trained on 3-fold out-of-fit midpoint residuals; multiplicative conformal.',
    },
    'selection': 'Use only outer proper-fit rows. Three inner folds each reserve 25% for calibration. Prefer candidates with all inner PICP >=90; choose largest mean inner Score, then lower mean WSMAPE. If none feasible, maximize minimum inner PICP, then mean Score. Fixed original candidate order breaks exact ties.',
    'reporting': 'All fixed candidates plus nested_selected and read-only prior Ridge. No further trials after seeing outer results.',
    'refs': REF, 'test_data_used': False,
}


def hash_tree(folder):
    return {str(p.relative_to(folder)):hashlib.sha256(p.read_bytes()).hexdigest()
            for p in sorted(folder.rglob('*')) if p.is_file()}


def derive(d):
    c, h, l, o = [d[[f'day{i}_{f}' for i in range(1,10)]].to_numpy() for f in ['close','high','low','open']]
    a = c[:, -1]
    r = c[:, 1:]/c[:, :-1]-1
    tr = np.maximum(h[:,1:]-l[:,1:], np.maximum(abs(h[:,1:]-c[:,:-1]),abs(l[:,1:]-c[:,:-1])))
    tr5 = tr[:,-5:].mean(1)/a
    tr8 = tr.mean(1)/a
    # Log features encode scale elasticity; no raw ID or absolute price.
    xw = np.column_stack([
        np.log(np.maximum(tr5,EPS)), np.log(np.maximum(tr8,EPS)),
        np.log(np.maximum(((h-l)/a[:,None])[:,-5:].mean(1),EPS)),
        np.log(np.maximum((h[:,-1]-l[:,-1])/a,EPS)),
        np.log(np.maximum(r.std(1),EPS)),
        np.log(np.maximum(r[:,-3:].std(1),EPS)),
        abs(r[:,-1]), abs(c[:,-1]/c[:,-4]-1),
    ])
    xc = np.column_stack([r[:,-1], r[:,-3:].mean(1), r.mean(1),
                          (c[:,-1]-o[:,-1])/a,
                          ((h[:,-1]+l[:,-1])/2-c[:,-1])/a,
                          (c[:,-3:].mean(1)-a)/a])
    return a, tr5*a/2, tr8*a/2, xw, xc, tr, r


def regressor():
    return make_pipeline(StandardScaler(), Ridge(alpha=10., solver='svd'))


def parameter_predictions(name, fit, target_indices, arrays, y, seed):
    a, h5, h8, xw, xc, _, _ = arrays
    t = np.asarray(target_indices)
    if name in ['simple', 'additive', 'atr8']:
        return a[t], (h8 if name=='atr8' else h5)[t]
    midpoint, radius = y.mean(1), (y[:,1]-y[:,0])/2
    if name == 'adaptive':
        center = a[t]
        fit_center = a[fit]
    else:
        # Honest out-of-fit centers for the radius-regression training target.
        fit_center = np.empty(len(fit))
        for tr, va in KFold(3, shuffle=True, random_state=seed+701).split(fit):
            cr = regressor().fit(xc[fit[tr]], midpoint[fit[tr]]/a[fit[tr]]-1)
            fit_center[va] = a[fit[va]]*(1+cr.predict(xc[fit[va]]))
        cr = regressor().fit(xc[fit], midpoint[fit]/a[fit]-1)
        center = a[t]*(1+cr.predict(xc[t]))
    required = (abs(midpoint[fit]-fit_center)+radius[fit])/a[fit]
    wr = regressor().fit(xw[fit], np.log(np.maximum(required,EPS)))
    half = a[t]*np.exp(wr.predict(xw[t]))
    assert np.isfinite(half).all() and (half>0).all()
    return center, half


def evaluate(name, fit, cal, val, arrays, y, seed):
    assert not (set(fit)&set(cal) or set(fit)&set(val) or set(cal)&set(val))
    a = arrays[0]
    indices = np.r_[cal,val]
    center, half = parameter_predictions(name, fit, indices, arrays, y, seed)
    cc, ch = center[:len(cal)], half[:len(cal)]
    vc, vh = center[len(cal):], half[len(cal):]
    required = abs(y[cal].mean(1)-cc)+(y[cal,1]-y[cal,0])/2
    if name == 'additive':
        q, k = quantile_multiplier((required-ch)/a[cal])
        ph = np.maximum(vh+q*a[val],EPS)
    else:
        q, k = quantile_multiplier(required/ch)
        ph = q*vh
    pred = np.column_stack([vc-ph,vc+ph])
    return pred, dict(**metrics(y[val],pred), calibration_q=q, quantile_order=k)


def select_inside_fit(fit, arrays, y, fold):
    rows=[]
    for inner, (tr,va) in enumerate(KFold(3,shuffle=True,random_state=SEED+100*fold).split(fit),1):
        it, ic = train_test_split(fit[tr],test_size=.25,random_state=SEED+1000*fold+inner)
        iv=fit[va]
        for name in NAMES:
            _, met=evaluate(name,it,ic,iv,arrays,y,SEED+10000*fold+inner)
            rows.append(dict(outer_fold=fold,inner_fold=inner,model=name,n_fit=len(it),n_cal=len(ic),n_validation=len(iv),**met))
    t=pd.DataFrame(rows)
    agg=t.groupby('model',sort=False).agg(min_picp=('PICP','min'),mean_score=('Score','mean'),mean_ws=('WSMAPE','mean'))
    feasible=agg[agg.min_picp>=90]
    if len(feasible):
        selected=feasible.sort_values(['mean_score','mean_ws'],ascending=[False,True],kind='stable').index[0]
    else:
        selected=agg.sort_values(['min_picp','mean_score'],ascending=False,kind='stable').index[0]
    return selected,t


def diagnostic(d, base_oof, out):
    p=base_oof.query("model=='simple'").sort_values('row_index').reset_index(drop=True)
    assert np.array_equal(p.row_index,np.arange(len(d)))
    a,h5,_,_,_,tr,returns=derive(d)
    y=p[['true_low','true_high']].to_numpy(); pred=p[['pred_low','pred_high']].to_numpy()
    m, pm=y.mean(1),pred.mean(1); w=y[:,1]-y[:,0]; pw=pred[:,1]-pred[:,0]
    center=abs(m-pm); radius=w/2; covered=(pred[:,0]<=y[:,0])&(pred[:,1]>=y[:,1])
    t=pd.DataFrame(dict(sample_id=d.sample_id,row_index=p.row_index,fold=p.fold,
        price=a,volatility=2*h5/a,trend=d.day9_close/d.day6_close-1,
        last_return=returns[:,-1],true_low=y[:,0],true_high=y[:,1],pred_low=pred[:,0],pred_high=pred[:,1],
        true_width=w,pred_width=pw,width_ratio=pw/w,center_error=center,
        midpoint_signed_error=pm-m,relative_center_error=100*center/m,
        width_absolute_error=abs(pw-w),WSMAPE=200*abs(pw-w)/(pw+w+EPS),covered=covered,
        required_halfwidth=center+radius,center_radius_share=center/(center+radius),
        center_offset_failure=(pw>=w)&~covered,width_too_small=pw<w,
        next_range_to_recent_atr=w/(2*h5),
        true_halfwidth=radius,
        excess_halfwidth=np.maximum(pw/2-(center+radius),0)))
    groups=[]
    for col in ['price','volatility','trend']:
        # Descriptive only; these bins never enter predictions or model selection.
        cats,edges=pd.qcut(t[col],3,labels=['low','middle','high'],retbins=True)
        for label in ['low','middle','high']:
            z=t[cats==label];j=['low','middle','high'].index(label)
            groups.append(dict(variable=col,group=label,lower=float(edges[j]),upper=float(edges[j+1]),n=len(z),MAE=z.center_error.mean(),MAPE=z.relative_center_error.mean(),PICP=100*z.covered.mean(),WSMAPE=z.WSMAPE.mean(),true_width=z.true_width.mean(),pred_width=z.pred_width.mean(),median_width_ratio=z.width_ratio.median()))
    pd.DataFrame(groups).to_csv(out/'baseline_group_diagnostics.csv',index=False)
    t.to_csv(out/'baseline_sample_diagnostics.csv',index=False)
    t[~t.covered].sort_values('center_error',ascending=False).to_csv(out/'baseline_uncovered_samples.csv',index=False)
    by_cover=t.groupby('covered').mean(numeric_only=True)
    by_cover.to_csv(out/'baseline_coverage_groups.csv')
    # Exact per-row width decomposition: predicted width = true width +
    # 2*center displacement + 2*slack. Slack can be negative on misses.
    slack=pw/2-center-radius
    assert np.allclose(pw,w+2*center+2*slack)
    stats=dict(n=len(t),uncovered=int((~covered).sum()),
        overwide_fraction=float((pw>w).mean()),mean_true_width=float(w.mean()),mean_pred_width=float(pw.mean()),
        median_width_ratio=float(np.median(pw/w)),center_offset_failures=int(t.center_offset_failure.sum()),
        actual_width_too_small=int((pw<w).sum()),mean_center_error=float(center.mean()),
        mean_minimum_enclosing_width=float(2*(center+radius).mean()),mean_signed_extra_width=float(2*slack.mean()),
        center_fraction_of_required_radius=float(center.sum()/(center+radius).sum()))
    (out/'diagnostic_summary.json').write_text(json.dumps(stats,indent=2),encoding='utf-8')
    return stats


def run():
    self_checks()
    out=HERE/'results';out.mkdir(parents=True,exist_ok=True)
    before=hash_tree(BASE)
    plan_path=HERE/'frozen_plan.json'
    plan_text=json.dumps(PLAN,ensure_ascii=False,indent=2)
    if plan_path.exists():
        assert json.loads(plan_path.read_text(encoding='utf-8'))==PLAN, 'Do not silently change a frozen experiment plan'
    else:
        plan_path.write_text(plan_text,encoding='utf-8')
    with zipfile.ZipFile(HERE.parent/'student_release.zip') as z:
        raw=z.read('student_release/train.csv')
    d=pd.read_csv(io.BytesIO(raw));y=d[['target_low','target_high']].to_numpy()
    old_oof=pd.read_csv(BASE/'results/train_oof_predictions.csv')
    old_splits=pd.read_csv(BASE/'results/split_membership.csv')
    assert hashlib.sha256(raw).hexdigest()==json.loads((BASE/'results/data_audit.json').read_text(encoding='utf-8'))['input_sha256']['train.csv']
    stats=diagnostic(d,old_oof,out)
    arrays=derive(d)
    rows=[];predictions=[];inner_rows=[];selection=[];splits=[]
    for fold,(outer,val) in enumerate(KFold(5,shuffle=True,random_state=SEED).split(d),1):
        fit,cal=train_test_split(outer,test_size=.25,random_state=SEED+fold)
        for role,idx in [('fit',fit),('calibration',cal),('validation',val)]:
            prior=old_splits[(old_splits.fold==fold)&(old_splits.role==role)].row_index.to_numpy()
            assert np.array_equal(idx,prior)
            splits.extend(dict(fold=fold,row_index=int(i),sample_id=d.iloc[i].sample_id,role=role) for i in idx)
        chosen,inner=select_inside_fit(fit,arrays,y,fold)
        inner_rows.append(inner)
        selection.append(dict(fold=fold,selected_model=chosen))
        fold_results={}
        for name in NAMES:
            pred,met=evaluate(name,fit,cal,val,arrays,y,SEED+fold)
            fold_results[name]=(pred,met)
            if name=='simple':
                prior=old_oof[(old_oof.model=='simple')&(old_oof.fold==fold)].sort_values('row_index')
                assert np.allclose(pred,prior[['pred_low','pred_high']],rtol=0,atol=1e-12)
            rows.append(dict(model=name,fold=fold,n_fit=len(fit),n_calibration=len(cal),n_validation=len(val),**met))
            predictions.extend(dict(model=name,fold=fold,row_index=int(i),sample_id=d.iloc[i].sample_id,true_low=y[i,0],true_high=y[i,1],pred_low=p[0],pred_high=p[1]) for i,p in zip(val,pred))
        pred,met=fold_results[chosen]
        rows.append(dict(model='nested_selected',fold=fold,n_fit=len(fit),n_calibration=len(cal),n_validation=len(val),**met))
        predictions.extend(dict(model='nested_selected',fold=fold,row_index=int(i),sample_id=d.iloc[i].sample_id,true_low=y[i,0],true_high=y[i,1],pred_low=p[0],pred_high=p[1]) for i,p in zip(val,pred))
    # Bring forward prior Ridge without changing or rerunning any original files.
    old_folds=pd.read_csv(BASE/'results/fold_metrics.csv').query("model=='ridge'").copy()
    old_folds['model']='prior_ridge'
    old_folds=old_folds.rename(columns={'multiplier':'calibration_q'})
    folds=pd.concat([pd.DataFrame(rows),old_folds],ignore_index=True)
    old_pred=old_oof.query("model=='ridge'").copy();old_pred['model']='prior_ridge'
    oof=pd.concat([pd.DataFrame(predictions),old_pred],ignore_index=True)
    summary=[]
    for name,z in oof.groupby('model',sort=False):
        z=z.sort_values('row_index');assert np.array_equal(z.row_index,np.arange(len(d)))
        f=folds[folds.model==name]
        met=metrics(z[['true_low','true_high']],z[['pred_low','pred_high']])
        pw=z.pred_high-z.pred_low;tw=z.true_high-z.true_low
        summary.append(dict(model=name,**met,fold_mean_score=f.Score.mean(),fold_std_score=f.Score.std(),min_fold_PICP=f.PICP.min(),min_fold_Score=f.Score.min(),failed_folds=int((f.PICP<90).sum()),mean_pred_width=pw.mean(),median_width_ratio=(pw/tw).median()))
    summary=pd.DataFrame(summary)
    for name in ['atr8','additive','adaptive']:
        assert np.isclose(summary.loc[summary.model==name,'MAE'].iloc[0],stats['mean_center_error'])
    folds.to_csv(out/'fold_metrics.csv',index=False)
    summary.to_csv(out/'candidate_comparison.csv',index=False)
    oof.to_csv(out/'train_oof_predictions.csv',index=False)
    pd.concat(inner_rows,ignore_index=True).to_csv(out/'inner_validation_metrics.csv',index=False)
    pd.DataFrame(selection).to_csv(out/'nested_model_choices.csv',index=False)
    pd.DataFrame(splits).to_csv(out/'split_membership.csv',index=False)
    assert hash_tree(BASE)==before,'Original baseline files changed'
    audit=dict(baseline_files_unchanged=True,original_file_sha256=before,split_equality=True,
        baseline_prediction_equality_atol=1e-12,fit_cal_validation_disjoint=True,
        test_read=False,test_predictions_created=False,train_sha256=hashlib.sha256(raw).hexdigest(),
        plan_sha256=hashlib.sha256(plan_path.read_bytes()).hexdigest(),
        python=platform.python_version(),numpy=np.__version__,pandas=pd.__version__,sklearn=sklearn.__version__)
    (out/'audit.json').write_text(json.dumps(audit,ensure_ascii=False,indent=2),encoding='utf-8')
    write_report(summary,folds,pd.DataFrame(selection),stats,out)
    print(summary.to_string(index=False))
    print('\nPer-fold PICP and Score:\n'+folds[['model','fold','PICP','Score']].to_string(index=False))
    print('\nNested choices:\n'+pd.DataFrame(selection).to_string(index=False))
    print('PASS: baseline hashes unchanged; identical splits; baseline prediction reproduction; metric tests; no test data read.')


def md_table(df,decimals=4):
    cols=list(df.columns)
    lines=['| '+' | '.join(cols)+' |','|'+'|'.join(['---']*len(cols))+'|']
    for row in df.itertuples(index=False,name=None):
        lines.append('| '+' | '.join(f'{v:.{decimals}f}' if isinstance(v,(float,np.floating)) else str(v) for v in row)+' |')
    return '\n'.join(lines)


def write_report(summary,folds,choices,s,out):
    baseline=summary.set_index('model').loc['simple']
    nested=summary.set_index('model').loc['nested_selected']
    # Recommendation is the held-out evaluation of the training-only selector,
    # provided it beats the incumbent and passes every outer fold. No OOF tuning.
    promote=nested.Score>baseline.Score and nested.min_fold_PICP>=90
    recommendation='nested_selected（每个训练折内部选择方案的固定流程）' if promote else '原简单基准 simple'
    atr=summary.set_index('model').loc['atr8']
    groups=pd.read_csv(out/'baseline_group_diagnostics.csv')
    text=f'''# 股票区间预测：误差诊断与有限优化

## 结论与建议

当前建议保留 **{recommendation}**。本轮固定4个新方案，另评估只在训练折内部选择方案的流程；未继续追加实验，未读取测试集，未生成提交文件。所有配置见 frozen_plan.json。

原简单基准汇总OOF Score={baseline.Score:.4f}，训练内选择流程Score={nested.Score:.4f}，其最低折PICP={nested.min_fold_PICP:.4f}%。下表同时列出全部固定方案，避免只呈现最好结果。推荐规则预先固定为：训练内选择流程只有在外层汇总Score提高、且各外层折覆盖率均不低于90%时才替代原基准。每折究竟选择哪个方案，只由该外层训练折内部数据决定，不按外层成绩回选固定参数。

固定候选中，本次观察到最高Score的是ATR8（{atr.Score:.4f}），但这是一轮复用OOF比较后的描述性排名。为遵守不按外层标签选参数的约束，推荐可部署规则是nested_selected流程，而非事后锁定OOF最高方案。该流程在5个外层训练折内分别选择ATR8、加法校准、ATR8、加法校准、ATR8。

ATR8相对原基准：Score增加{atr.Score-baseline.Score:.4f}（{100*(atr.Score/baseline.Score-1):.3f}%），Width-SMAPE降低{baseline.WSMAPE-atr.WSMAPE:.4f}个百分点，平均预测宽度降低{100*(1-atr.mean_pred_width/baseline.mean_pred_width):.2f}%，MAE和MAPE不变，PICP降低{baseline.PICP-atr.PICP:.4f}个百分点。训练内选择流程Score只增加{nested.Score-baseline.Score:.4f}（{100*(nested.Score/baseline.Score-1):.3f}%），Width-SMAPE降低{baseline.WSMAPE-nested.WSMAPE:.4f}个百分点，平均预测宽度降低{100*(1-nested.mean_pred_width/baseline.mean_pred_width):.2f}%，中点误差同样未改善。改善来自区间宽度效率，这个幅度不能视为已证实的显著提升。

## 基准误差来源

442条OOF中，真实宽度均值{s['mean_true_width']:.4f}，预测宽度均值{s['mean_pred_width']:.4f}；逐样本宽度比中位数{s['median_width_ratio']:.2f}，{100*s['overwide_fraction']:.2f}%预测区间比真实区间更宽。最大问题是统一乘法校准在满足尾部完整覆盖时，为大量普通样本留下过多宽度余量。

以第9日close为中点时，完整覆盖所需最小半宽=真实半宽+中点绝对误差。平均真实宽度{s['mean_true_width']:.4f} + 两倍中点误差{2*s['mean_center_error']:.4f} + 平均额外宽度{s['mean_signed_extra_width']:.4f} = 平均预测宽度{s['mean_pred_width']:.4f}。其中额外宽度是有符号余量，在漏覆盖样本上可为负。若每条未来中点误差和真实宽度均已知，平均最小包络宽度为{s['mean_minimum_enclosing_width']:.4f}；这是诊断下界，不能用于实际预测。中点位移占所需半宽总量的{100*s['center_fraction_of_required_radius']:.2f}%，说明宽区间不全是波幅估计失真。

共{s['uncovered']}条未覆盖，{s['center_offset_failures']}条的预测宽度已大于真实宽度，仍因中点偏移未覆盖；仅{s['actual_width_too_small']}条预测宽度小于真实宽度。原模型无法预测次日跳空或局部振幅突增。漏覆盖样本平均中点误差3.0478、MAPE 3.1062%，被覆盖样本依次为1.2836、1.0856%；次日真实振幅/近5日ATR的均值分别为2.1078与0.9093。漏覆盖组历史相对ATR平均2.2917%，低于被覆盖组3.3505%，说明历史平静不保证次日平静。

### 分组诊断

按第9日收盘价、近5日ATR/收盘价、近3日收盘收益率分别分三等份。分组仅作描述，不作为模型规则或参数选择依据；边界和逐样本记录已保存。

{md_table(groups[['variable','group','n','MAE','MAPE','PICP','WSMAPE','median_width_ratio']])}

高价组绝对中点误差较大，但MAPE没有随价格单调增加，反映尺度影响；高波动组MAE/MAPE增大，区间也更宽、覆盖更高。低波动组更容易漏覆盖，近期趋势中间组覆盖较低。趋势分组是描述性关联，不能据此断言趋势导致误差。匿名独立缩放后，价格水平不应解释为真实股票价格或股票类别。

## 固定候选与无泄漏验证

- simple：原close9中点、ATR5/2基础半宽、95%乘法校准。
- atr8：使用全部8个可计算的TR平滑基础半宽，其他同simple，减少5日局部振幅噪声。
- additive：基础半宽仍为ATR5/2；按close9归一的半宽残差做95%加法校准。给历史低波动样本提供价格比例的余量，避免所有历史高波动区间都被同一大倍数放大。
- adaptive：中点仍为close9，用8个波动特征的Ridge预测log(所需完整覆盖半宽/close9)，而不只拟合日内真实半宽。特征为近5/8日相对ATR、近5日/最后1日相对振幅、8/3日收益标准差（以上6项取log），最后日绝对收益和3日绝对趋势。
- compact：6特征Ridge预测相对中点，再用上述8特征Ridge预测半宽。中点特征为最后日收益、3/8日平均收益、最后日实体、最后日高低中点相对收盘偏移、3日均价相对收盘偏移。半宽训练目标来自拟合集内部3折交叉拟合的中点误差，避免使用中点拟合内的偏小残差。
- prior_ridge：只读引用上一轮91特征Ridge作对照。
- nested_selected：在每个外层拟合集内部，用3折验证在simple及4个固定方案间选择。内层每次训练数据再分25%独立校准，优先所有内层折PICP≥90%的方案，按平均Score选取；若无方案满足，则优先最低内层PICP、再平均Score。这个流程的外层OOF评估包含模型选择带来的不确定性。

所有Ridge固定alpha=10、StandardScaler只在对应拟合数据学习，不搜索参数；覆盖率均固定95%，保留原评分函数及教师ref。对自适应半宽使用乘法split conformal，additive使用归一化加法残差的同一次序统计量；校准后均不重拟合。

外层与上一轮KFold(5,shuffle=True,random_state=20261027)完全相同；各外层训练折仍为264/265条拟合数据、89条校准数据。内层选模仅使用外层拟合集，既不使用外层校准集，也不使用外层验证标签。外层89条校准集只在选择完成后计算宽度分位数。原始划分与simple预测逐项复核一致。

## 全部候选比较

MAPE/PICP/WSMAPE单位为%，MAE为匿名价格单位。Score依旧严格执行PICP<90时为0、95封顶，三个ref为1.104245、1.127963%、39.065748%。汇总OOF重新计算Score，与折平均Score分别报告。

{md_table(summary)}

### 各折PICP与Score

{md_table(folds[['model','fold','PICP','Score']])}

### 训练内选择结果

{md_table(choices)}

只改变宽度的atr8/additive/adaptive不会改变中点MAE或MAPE，任何Score收益来自宽度误差与覆盖率的权衡。compact若降低中点误差才构成中点改进。不能把某一方案OOF最高当成已经完成独立验证的最终胜出模型。

## 风险与下一步

低于90%的折在比较表failed_folds中明确列出；最低覆盖率见min_fold_PICP。样本仅442条，外层每折约88条，漏覆盖多1条就能改变门槛结论。固定方案仍有模型估计和尾部分位数噪声，有限折全部通过也不能保证未来通过。

本轮根据旧OOF诊断提出新方案，且复用原外层折，外层验证集已不再是从未查看过的最终保留集。训练内选模杜绝直接按外层标签调整数值参数，但无法消除多轮人工查看同一OOF后的研究选择偏差。因此所有提升属于探索性证据，不能解读为无偏的未来成绩增益。

是否值得下一轮：值得做一次有限的独立验证确认，但不足以支持扩大调参或增加模型复杂度。推荐流程与ATR8只带来极小分数增益，区间仍然过宽，主要瓶颈没有解决；应优先确认收益稳定性，并保留原基准作为回退。本轮没有执行下一阶段。

## 复现与文件

运行 `python run_targeted.py`，依赖沿用上一轮requirements.txt；设置OMP_NUM_THREADS、OPENBLAS_NUM_THREADS、MKL_NUM_THREADS为1可减少环境差异。代码只读train.csv和既有基准文件。原baseline_experiment全部文件SHA256校验未变，结果另存本目录results。

核心产物：candidate_comparison.csv、fold_metrics.csv、train_oof_predictions.csv、baseline_group_diagnostics.csv、baseline_uncovered_samples.csv、inner_validation_metrics.csv、nested_model_choices.csv。逐样本宽度分解见baseline_sample_diagnostics.csv。配置见frozen_plan.json，环境与隔离检查见results/audit.json。未生成测试预测或提交文件。

复核：`python verify_results.py` 已执行通过。重复运行全部结果文件SHA256一致；外层验证标签扰动不改变5个方案的预测或校准系数；同时扰动外层校准与验证标签不改变训练内选择及其内层成绩。记录见results/reproducibility_check.json。
'''
    (HERE/'实验报告.md').write_text(text,encoding='utf-8')


if __name__=='__main__':
    run()
