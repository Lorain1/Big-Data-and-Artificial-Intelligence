"""Generate the locked original simple submission; no model selection or tuning.

Run: python generate_submission.py
Dependencies: ../baseline_experiment/requirements.txt
The original data ZIP and baseline module must remain beside this directory.
"""
from pathlib import Path
import sys
sys.dont_write_bytecode = True
import hashlib
import io
import json
import platform
import zipfile

import numpy as np
import pandas as pd
import sklearn
from sklearn.model_selection import train_test_split

import os
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent/'src'))
from history_support import private_root_from_environment, mapped_legacy_path, verify_history
DATA = None
BASE = None
OUTPUT = None
original = None


def sha(b):
    return hashlib.sha256(b).hexdigest()


def protected_hashes():
    result={}
    for name in ['baseline_experiment','targeted_experiment','stability_experiment']:
        folder=DATA/name
        if not folder.is_dir():
            raise FileNotFoundError(folder)
        result.update({str(p.relative_to(DATA)):sha(p.read_bytes()) for p in sorted(folder.rglob('*')) if p.is_file()})
    archive=DATA/'student_release.zip'
    if archive.exists():
        result['student_release.zip']=sha(archive.read_bytes())
    direct=DATA/'student_release'
    if direct.exists():
        result.update({str(p.relative_to(DATA)):sha(p.read_bytes()) for p in sorted(direct.rglob('*')) if p.is_file()})
    return result


def load_inputs():
    names=['train.csv','test.csv','sample_submission.csv','metadata.json']
    archive=DATA/'student_release.zip'
    if archive.exists():
        with zipfile.ZipFile(archive) as z:
            raw={name:z.read('student_release/'+name) for name in names}
    else:
        raw={name:(DATA/'student_release'/name).read_bytes() for name in names}
    known=json.loads((BASE/'results/data_audit.json').read_text(encoding='utf-8'))['input_sha256']
    for name in names:
        assert sha(raw[name])==known[name],f'Original input changed: {name}'
    train,test,template=[pd.read_csv(io.BytesIO(raw[name])) for name in names[:3]]
    metadata=json.loads(raw['metadata.json'])
    assert list(train.columns)==['sample_id']+original.INPUTS+original.TARGETS
    assert list(test.columns)==['sample_id']+original.INPUTS
    assert list(template.columns)==['sample_id','pred_low','pred_high']
    assert len(train)==metadata['train_samples']==442
    assert len(test)==len(template)==metadata['test_samples']==231
    assert metadata['test_labels_released'] is False
    assert train.sample_id.is_unique and test.sample_id.is_unique and template.sample_id.is_unique
    assert set(test.sample_id)==set(template.sample_id)
    assert np.isfinite(train.drop(columns='sample_id').to_numpy()).all()
    assert np.isfinite(test[original.INPUTS].to_numpy()).all()
    assert (train[original.INPUTS].to_numpy()>0).all()
    assert (test[original.INPUTS].to_numpy()>0).all()
    # Always follow the teacher's template, including when source rows differ.
    test=test.set_index('sample_id').loc[template.sample_id].reset_index()
    assert test.sample_id.equals(template.sample_id)
    return train,test,template,{name:sha(raw[name]) for name in names}


def predict(train,test,template,config):
    # Original base seed, same 25% calibration proportion. No outer fold exists.
    fit,cal=train_test_split(np.arange(len(train)),test_size=config['calibration_fraction'],
                             random_state=config['seed'],shuffle=True)
    assert len(fit)==331 and len(cal)==111
    assert not set(fit)&set(cal)
    assert set(np.r_[fit,cal])==set(range(len(train)))
    # simple has no fitted label-dependent parameters; fit labels are unused.
    # Reuse the exact original functions, not an ATR reimplementation.
    cm,ch=original.simple_parameters(train.iloc[cal])
    vm,vh=original.simple_parameters(test)
    y=train.iloc[cal][['target_low','target_high']].to_numpy()
    scores=(abs(y.mean(axis=1)-cm)+(y[:,1]-y[:,0])/2)/ch
    q,order=original.quantile_multiplier(scores,coverage=config['coverage'])
    pred=np.column_stack([vm-q*vh,vm+q*vh])
    output=pd.DataFrame({'sample_id':template.sample_id.copy(),'pred_low':pred[:,0],'pred_high':pred[:,1]})
    return output,fit,cal,q,order,scores


def encode(df):
    return df.to_csv(index=False,float_format='%.17g',lineterminator='\n').encode('utf-8')


def original_contract_check(train):
    """Reproduce the old first-fold simple predictions; not a new experiment."""
    split=pd.read_csv(BASE/'results/split_membership.csv')
    cal=split[(split.fold==1)&(split.role=='calibration')].row_index.to_numpy()
    val=split[(split.fold==1)&(split.role=='validation')].row_index.to_numpy()
    cm,ch=original.simple_parameters(train.iloc[cal]);vm,vh=original.simple_parameters(train.iloc[val])
    y=train.iloc[cal][['target_low','target_high']].to_numpy()
    scores=(abs(y.mean(1)-cm)+(y[:,1]-y[:,0])/2)/ch
    q,_=original.quantile_multiplier(scores,coverage=.95)
    expected=pd.read_csv(BASE/'results/train_oof_predictions.csv')
    expected=expected[(expected.model=='simple')&(expected.fold==1)].sort_values('row_index')
    assert np.array_equal(val,expected.row_index)
    difference=float(np.max(abs(np.column_stack([vm-q*vh,vm+q*vh])-expected[['pred_low','pred_high']].to_numpy())))
    assert difference<=1e-12
    return difference


def main():
    global DATA, BASE, OUTPUT, original
    DATA = private_root_from_environment()
    BASE = DATA/'baseline_experiment'
    output_value = os.environ.get('COURSE_STOCK_HISTORY_OUTPUT')
    if not output_value:
        raise RuntimeError('历史模式需要设置环境变量 COURSE_STOCK_HISTORY_OUTPUT')
    OUTPUT = Path(output_value).resolve()
    OUTPUT.mkdir(parents=True, exist_ok=True)
    sys.path.insert(0, str(BASE))
    import run_baselines as original_module
    original = original_module
    verify_history(DATA)
    before=protected_hashes()
    # Verify prior source/results still match the recorded stability-run manifest.
    previous=json.loads((DATA/'stability_experiment/results/reproducibility_check.json').read_text(encoding='utf-8'))
    for path,digest in previous['prior_file_sha256'].items():
        assert sha(mapped_legacy_path(path, DATA).read_bytes())==digest,f'Previously frozen file changed: {path}'
    config=json.loads((BASE/'results/run_config.json').read_text(encoding='utf-8'))
    assert config['seed']==original.SEED==20261027
    assert config['calibration_fraction']==.25 and config['coverage']==.95
    assert config['epsilon']==original.EPS and config['refs']==original.REF
    train,test,template,source_hashes=load_inputs()
    contract_error=original_contract_check(train)
    first,fit,cal,q,order,scores=predict(train,test,template,config)
    second,fit2,cal2,q2,order2,_=predict(train,test,template,config)
    payload=encode(first)
    assert payload==encode(second)
    assert np.array_equal(fit,fit2) and np.array_equal(cal,cal2) and q==q2 and order==order2
    # Altering all proper-fit labels cannot change this parameter-free model.
    altered=train.copy()
    altered.loc[fit,['target_low','target_high','target_midpoint']]*=2
    independent,_,_,q3,_,_=predict(altered,test,template,config)
    assert encode(independent)==payload and q3==q
    # Check the actual serialized CSV, using round-trip parsing at float64 precision.
    parsed=pd.read_csv(io.BytesIO(payload),float_precision='round_trip')
    assert list(parsed.columns)==['sample_id','pred_low','pred_high']
    assert parsed.shape==(231,3) and parsed.sample_id.equals(template.sample_id)
    assert parsed.sample_id.is_unique and not parsed.isna().any().any()
    assert all(pd.api.types.is_numeric_dtype(parsed[c]) for c in ['pred_low','pred_high'])
    p=parsed[['pred_low','pred_high']].to_numpy()
    assert np.isfinite(p).all() and (p[:,0]<=p[:,1]).all()
    assert np.array_equal(p,first[['pred_low','pred_high']].to_numpy())
    midpoint=p.mean(axis=1);width=p[:,1]-p[:,0]
    center_error=float(np.max(abs(midpoint-test.day9_close.to_numpy())))
    assert center_error<1e-12 and (width>0).all()
    distributions=pd.DataFrame({'pred_low':p[:,0],'pred_high':p[:,1],
                                 'midpoint':midpoint,'width':width,'width_over_midpoint':width/midpoint}).describe(percentiles=[.01,.05,.5,.95,.99])
    historical_low=test[[f'day{i}_low' for i in range(1,10)]].min(axis=1).to_numpy()
    historical_high=test[[f'day{i}_high' for i in range(1,10)]].max(axis=1).to_numpy()
    flags={'nonpositive_lower_bound':p[:,0]<=0,
           'nonpositive_upper_bound':p[:,1]<=0,
           'width_exceeds_midpoint':width>midpoint,
           'lower_below_half_recent_minimum':p[:,0]<.5*historical_low,
           'upper_above_1_5_recent_maximum':p[:,1]>1.5*historical_high}
    flag_counts={name:int(mask.sum()) for name,mask in flags.items()}
    flagged=[{'check':name,'sample_ids':template.loc[mask,'sample_id'].tolist()} for name,mask in flags.items() if mask.any()]
    manual='无。未触发本次预设的极端预测检查。' if not flagged else '存在需人工查看的极端预测标记；仅记录，不裁剪或修改已冻结算法：'+json.dumps(flagged,ensure_ascii=False)
    base=pd.read_csv(BASE/'results/model_comparison.csv')
    reference=base[(base.model=='simple')&(base.aggregation=='pooled_oof')].iloc[0]
    stability=pd.read_csv(DATA/'stability_experiment/results/stability_comparison.csv')
    stable=stability[stability.model=='simple'].iloc[0]
    assert protected_hashes()==before,'Original data or prior experiments were modified'
    details=dict(model='original_simple',base_seed=config['seed'],split_random_state=config['seed'],
        calibration_fraction=config['calibration_fraction'],coverage=config['coverage'],
        available_training_pool=len(train),proper_fit_size=len(fit),calibration_size=len(cal),
        label_fitted_parameters=0,fit_labels_used=False,calibration_multiplier=q,
        quantile_order=order,calibration_count=len(scores),
        final_split_convention='Single final split uses base seed 20261027, with no outer-fold offset.',
        score_rule_changed=False,test_true_labels_used=False,
        original_first_fold_prediction_max_abs_difference=contract_error,
        midpoint_max_abs_difference_from_day9_close=center_error,
        repeat_generation_byte_identical=True,fit_label_perturbation_prediction_identical=True,
        parsed_output_exact_float64_roundtrip=True,source_sha256=source_hashes,
        imported_baseline_module=str(Path(original.__file__).resolve()),
        baseline_module_sha256=sha(Path(original.__file__).read_bytes()),
        calibration_sample_ids=train.iloc[cal].sample_id.tolist(),
        proper_fit_sample_ids=train.iloc[fit].sample_id.tolist(),
        previous_files_unchanged=True,protected_file_sha256=before,
        submission_sha256=sha(payload),extreme_check_counts=flag_counts,
        python=platform.python_version(),numpy=np.__version__,pandas=pd.__version__,sklearn=sklearn.__version__)
    check='''最终提交检查结果：PASS

模型：只使用已冻结 original simple；没有ATR8、Ridge拟合、nested_selected或新增优化。
读取：原student_release/train.csv、test.csv、sample_submission.csv（当前直接读取原ZIP内文件）。
训练池442条；proper-fit 331条与校准111条完全隔离。simple无标签拟合参数，不使用proper-fit标签。
最终单次划分使用原基础种子20261027、25%校准比例；不存在外层fold，故不加原OOF的fold偏移。
校准：仅111条校准标签；目标95%；使用原有限样本分位次序统计量，不插值、不重拟合。

格式检查：231行、3列，列顺序sample_id,pred_low,pred_high；无索引列。
sample_id及顺序与模板完全一致，无重复、缺失、NaN或Inf；预测列为float64。
所有pred_low<=pred_high，宽度为正；CSV用17位有效数字，回读float64数值完全一致。
区间中点等于第9日close（仅浮点舍入误差）。
复现：同一生成函数两次CSV字节一致；修改proper-fit标签后预测仍完全一致。
一致性：重现原第一折simple预测，最大差异不超过1e-12。
原始输入及前几轮实验文件SHA256在生成前后保持一致。
没有测试真实标签；未计算或声称获得真实测试Score。

极端预测检查（仅诊断，不改变输出）：
非正上下界、区间宽度大于中点、下界低于最近9日最低价的一半、上界高于最近9日最高价的1.5倍。
这些阈值仅用于本次提交文件的人工检查，不是模型参数。
人工处理事项：'''+manual+'\n\n预测分布：\n'+distributions.to_string()+'\n\n配置、校准成员与文件SHA256：\n'+json.dumps(details,ensure_ascii=False,indent=2)+'\n'
    description=f'''# 最终模型说明

最终采用原始 **simple**，没有新增优化。脚本直接导入`../baseline_experiment/run_baselines.py`的`simple_parameters`和`quantile_multiplier`，并重现原第一折simple预测核对一致性。

中点为第9日close。第2～9日各自计算TR=max(high-low, |high-前日close|, |low-前日close|)，取其中最近5个TR（第5～9日）的均值除以2作为基础半宽h；保留原EPS保护。未使用ATR8或回归模型。

全部442条训练数据作为可用池，用原基础种子20261027、shuffle=True、25%校准比例作一次最终划分：331条proper-fit、111条校准。原OOF对每折用基础种子加fold；最终没有外层fold，固定直接使用基础种子，未尝试其他划分。simple没有需要标签拟合的模型参数，所以331条标签不参与训练；仅111条校准标签用于计算宽度系数。没有用442条训练内残差校准，也没有在校准后重拟合。

校准分数为s=(|真实中点−预测中点|+真实半宽)/基础半宽，调用原函数取第ceil((111+1)×0.95)={order}小的分数，得到乘法系数q={q:.17g}。测试区间严格为[close9−q×h, close9+q×h]，不裁剪、不额外收缩或扩张。所有测试ID顺序来自老师模板。

原种子5折汇总OOF：MAE={reference.MAE:.6f}，MAPE={reference.MAPE:.6f}%，PICP={reference.PICP:.6f}%，Width-SMAPE={reference.WSMAPE:.6f}%，Score={reference.Score:.6f}。三个新种子的汇总OOF Score平均{stable.mean_OOF_Score:.6f}、最小{stable.min_OOF_Score:.6f}、最大{stable.max_OOF_Score:.6f}、标准差{stable.std_OOF_Score:.6f}。这些均为已查看过训练数据上的重复交叉验证结果，不是独立验证。新种子15折中有{int(stable.total_below_90_folds)}折PICP低于90%，最低{stable.min_fold_PICP:.6f}%；95%为校准目标，不能保证测试覆盖率达标。

最终选择simple是既定务实决策：优化方案平均提升不足0.5分且不稳定。评分公式和ref保持不变，但测试标签未提供，不能计算真实测试Score。

输出submission.csv包含231条、3列，17位有效数字，无索引；详情、分布、校准成员及原文件哈希见FINAL_CHECK.txt。生成程序中重复两次及proper-fit标签扰动检查均通过。人工处理事项：{manual}

复现命令：`python generate_submission.py`，依赖版本沿用`../baseline_experiment/requirements.txt`；需要保留原数据与baseline_experiment目录。已有submission.csv若与本次字节不同，脚本会停止而非静默覆盖。本轮只生成本地提交文件，没有执行平台上传。
'''
    outputs={'submission.csv':payload,'FINAL_CHECK.txt':check.encode('utf-8'),
             '最终模型说明.md':description.encode('utf-8')}
    destination=OUTPUT/'submission.csv'
    if destination.exists() and destination.read_bytes()!=payload:
        raise RuntimeError('Existing submission differs: preserve it and inspect; no silent overwrite')
    for name,content in outputs.items():
        (OUTPUT/name).write_bytes(content)
    assert sha(destination.read_bytes())==sha(payload)
    assert protected_hashes()==before
    print('SUCCESS:',destination.resolve())
    print('rows=231; proper_fit=331; calibration=111; quantile_order='+str(order)+'; multiplier='+format(q,'.17g'))
    print('submission_sha256='+sha(payload))
    print('manual_action='+manual)
    print(distributions.to_string())


if __name__=='__main__':
    main()
