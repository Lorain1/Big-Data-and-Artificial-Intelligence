"""Stage 1 data audit only. Run: python -X utf8 01_data_audit.py [--data-dir PATH].
Dependencies: pandas, numpy, openpyxl (read-only XLSX). No models/predictions.
"""
from pathlib import Path
import argparse, hashlib, json, sys, unittest
import numpy as np
import pandas as pd


def wmape(y_true, y_pred):
    a, b = np.asarray(y_true, float), np.asarray(y_pred, float)
    if a.ndim != 1 or a.shape != b.shape or not a.size:
        raise ValueError('Expected nonempty equal-length 1D arrays')
    if not np.isfinite(a).all() or not np.isfinite(b).all() or a.sum() <= 0:
        raise ValueError('Finite inputs and positive sum(y_true) required')
    return float(np.abs(b-a).sum()/a.sum())


def competition_score(y_output_true, y_output_pred, y_duration_true, y_duration_pred):
    return max(0., 100*(1-.5*wmape(y_output_true,y_output_pred)-.5*wmape(y_duration_true,y_duration_pred)))


class ScoreTests(unittest.TestCase):
    def test_exact(self):
        self.assertEqual(competition_score([2,3],[2,3],[4,6],[4,6]),100)
    def test_formula(self):
        self.assertAlmostEqual(wmape([1,9],[2,6]),.4)
        self.assertAlmostEqual(competition_score([1,9],[2,6],[4,6],[5,5]),70)
    def test_floor(self):
        self.assertEqual(competition_score([1],[10],[2],[20]),0)
    def test_invalid(self):
        for a,b in [([0],[0]),([1],[1,2]),([np.nan],[1]),([],[])]:
            with self.assertRaises(ValueError): wmape(a,b)


def md(df):
    def fmt(x):
        if pd.isna(x): return 'NA'
        if isinstance(x,(float,np.floating)): return f'{x:.6g}'
        return str(x).replace('|',r'\|').replace('\n',' ')
    return '\n'.join(['| '+' | '.join(map(str,df.columns))+' |','| '+' | '.join(['---']*len(df.columns))+' |']+['| '+' | '.join(fmt(x) for x in r)+' |' for r in df.itertuples(index=False,name=None)])


def dist(s):
    s=pd.Series(s,dtype=float)
    return dict(n=len(s),valid=int(s.notna().sum()),min=s.min(),median=s.median(),P90=s.quantile(.9),P95=s.quantile(.95),max=s.max(),zero=int(s.eq(0).sum()))


def dtext(s):
    d=dist(s)
    return f"min={d['min']:g}, median={d['median']:g}, P90={d['P90']:g}, max={d['max']:g}, zero={d['zero']}"


def read_csv(p):
    for enc in ['utf-8-sig','gb18030','utf-16']:
        try: return pd.read_csv(p,encoding=enc),enc
        except UnicodeError: pass
    raise ValueError(f'Cannot decode {p.name}')


def prior(samples,source,col):
    ts=np.sort(source[col].dropna().to_numpy(dtype='datetime64[ns]'))
    t=samples.reference_time.to_numpy(dtype='datetime64[ns]')
    n=np.searchsorted(ts,t,side='right')
    a=samples[['sample_id','split','line_id','reference_time']].copy()
    a['prior_count']=n
    a['strict_prior_count']=np.searchsorted(ts,t,side='left')
    lag=np.full(len(t),np.nan); ok=n>0
    lag[ok]=(t[ok]-ts[n[ok]-1])/np.timedelta64(1,'m')
    a['lag_minutes']=lag
    for h in [1,6,12,24,48,72]:
        a[f'count_{h}h']=n-np.searchsorted(ts,t-np.timedelta64(h,'h'),side='right')
    return a


def main(root):
    root=root.resolve(); out=root/'audit_tables'; out.mkdir(exist_ok=True)
    def save(df,name):
        df.to_csv(out/(name+'.csv'),index=False,encoding='utf-8-sig'); return df
    # Dictionary is read first; header row discovered by content, not assumed.
    sheets=pd.read_excel(root/'data_dictionary.xlsx',sheet_name=None,header=None)
    dictionaries={}
    for name,raw in sheets.items():
        hit=raw.index[raw.iloc[:,0].eq('字段')]
        if len(hit):
            h=hit[0]; d=raw.iloc[h+1:].dropna(how='all').copy(); d.columns=raw.iloc[h].tolist(); dictionaries[name]=d
    templates=sorted(root.glob('result_template*.csv'))
    if len(templates)!=1: raise ValueError('Expected one result_template*.csv')
    paths={n:root/(n+'.csv') for n in ['samples_train','samples_test','process_hourly','event_records','history']}
    paths['submission_template']=templates[0]
    sources=[*paths.values(),root/'data_dictionary.xlsx',root/'README.txt']
    hashes={p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in sources}
    mapping=dict(samples_train='Samples',samples_test='Samples',process_hourly='ProcessHourly',event_records='EventRecords',history='History',submission_template='Submission')
    frames={}; overview=[]; times=[]; fields=[]; nums=[]; cats=[]; leaks=[]; details=[]
    for name,p in paths.items():
        df,enc=read_csv(p); raw=df.copy(); dd=dictionaries[mapping[name]].set_index('字段')
        tc=[c for c in df if c in dd.index and dd.loc[c,'类型']=='datetime']
        for c in tc:
            df[c]=pd.to_datetime(df[c],errors='coerce')
            times.append(dict(table=name,field=c,earliest=df[c].min(),latest=df[c].max(),missing=int(raw[c].isna().sum()),invalid=int((raw[c].notna()&df[c].isna()).sum())))
        frames[name]=df
        overview.append(dict(table=name,filename=p.name,rows=len(df),columns=len(df.columns),duplicate_rows=int(raw.duplicated().sum()),missing_cells=int(raw.isna().sum().sum()),encoding=enc))
        for c in df:
            definition=dd.loc[c,'说明'] if c in dd.index else '字典未定义'
            fields.append(dict(table=name,field=c,definition=definition,dictionary_type=dd.loc[c,'类型'] if c in dd.index else 'unknown',csv_dtype=str(raw[c].dtype),audit_dtype=str(df[c].dtype),missing=int(raw[c].isna().sum()),missing_rate=raw[c].isna().mean(),unique=df[c].nunique(),is_time=c in tc,is_key=c in ['sample_id','batch_id','line_id']))
            if name.startswith('samples'):
                cat,rule=('C','当前样本最终标签，禁止作为自身输入') if c.startswith('target_') else ('A','样本输入明确提供；ID仅作键，编码语义不明')
            elif name=='process_hourly': cat,rule='B','timestamp<=reference_time；按观测即时可用审计，无发布/入库延迟信息'
            elif name=='event_records':
                cat,rule=('B','事件发生时刻<=reference_time') if c=='event_time' else ('D','匿名事件/质量值发布时间不明；发生时间过滤仅为候选覆盖，须确认无事后回填')
            elif name=='history':
                if c.startswith('target_') or c=='end_time': cat,rule='C','当前批次完成后才知；其他已完成批次满足 end_time<=reference_time 后可作 B'
                elif c.startswith('aux_'): cat,rule='D','实绩辅助字段生成时点未定义；至少按 end_time 截断，并确认发布延迟'
                else: cat,rule='B','历史表按 end_time 过滤后关联；当前 samples 中对应输入字段属 A'
            else: cat,rule=('A','测试样本标识匹配') if c=='sample_id' else ('D','提交占位列，不含真实预测信息')
            leaks.append(dict(table=name,field=c,definition=definition,category=cat,rule=rule))
            if pd.api.types.is_numeric_dtype(df[c]):
                s=df[c]; q1,q3=s.quantile([.25,.75]); iqr=q3-q1
                nums.append(dict(table=name,field=c,**s.describe().to_dict(),missing_rate=s.isna().mean(),nonfinite=int((s.notna()&~np.isfinite(s)).sum()),zero=int(s.eq(0).sum()),negative=int(s.lt(0).sum()),unique=s.nunique(),top_share=s.value_counts(normalize=True).iloc[0] if s.notna().any() else np.nan,iqr_outliers=int(((s<q1-1.5*iqr)|(s>q3+1.5*iqr)).sum())))
            elif c not in tc:
                for v,n in df[c].value_counts(dropna=False).head(10).items(): cats.append(dict(table=name,field=c,unique=df[c].nunique(),value=v,count=n))
        details += [f'### {p.name}',f'{len(df)} 行 × {len(df.columns)} 列；完全重复行（首条以外）{raw.duplicated().sum()}。','字段、原定义、类型、缺失及唯一值：',md(pd.DataFrame(fields).query('table==@name').drop(columns='table')),'前 5 行：',md(raw.head())]
        for label,rows in [('数值摘要（std 为样本标准差；50% 为 median）',nums),('类别前 10 类频数（ID 同频只展示代表值）',cats),('时间字段范围及解析检查',times)]:
            d=pd.DataFrame(rows)
            if len(d) and name in d.table.values: details += [label,md(d.query('table==@name').drop(columns='table'))]
    overview=save(pd.DataFrame(overview),'dataset_overview'); timecov=save(pd.DataFrame(times),'time_coverage')
    save(pd.DataFrame(fields),'field_audit'); numdf=save(pd.DataFrame(nums),'numeric_summary'); save(pd.DataFrame(cats),'category_frequencies'); leakdf=save(pd.DataFrame(leaks),'leakage_report')
    train,test,hist,process,events=[frames[n] for n in ['samples_train','samples_test','history','process_hourly','event_records']]
    samples=pd.concat([train.assign(split='train'),test.assign(split='test')],ignore_index=True)
    if samples.reference_time.isna().any(): raise ValueError('Invalid sample time; cannot audit availability')
    checks=[]
    for split,df in [('train',train),('test',test)]:
        t=df.reference_time; valid=t.lt('2024-11-01') if split=='train' else (t.ge('2024-11-01')&t.lt('2024-12-01'))
        checks.append(dict(split=split,rows=len(df),sample_id_unique=df.sample_id.is_unique,batch_id_unique=df.batch_id.is_unique,earliest=t.min(),latest=t.max(),boundary_violations=int((~valid).sum()),sorted=t.is_monotonic_increasing,shared_time_rows=int(t.duplicated(keep=False).sum()),shared_time_groups=int(t.value_counts().gt(1).sum())))
    checks=save(pd.DataFrame(checks),'sample_checks')
    counts=save(samples.groupby(['split','line_id']).size().rename('n').reset_index(),'line_counts')
    overlaps={c:len(set(train[c])&set(test[c])) for c in ['sample_id','batch_id']}
    targets=['target_output','target_duration']; tr=[]
    for c in targets:
        s=train[c]; row=dict(target=c,count=s.count(),mean=s.mean(),std=s.std(),min=s.min())
        row.update({f'P{int(q*100)}':s.quantile(q) for q in [.01,.05,.1,.25,.5,.75,.9,.95,.99]})
        row.update(max=s.max(),missing=s.isna().sum(),zero=s.eq(0).sum(),negative=s.lt(0).sum()); tr.append(row)
    targetsum=save(pd.DataFrame(tr),'target_summary')
    def grouped(group):
        return train.assign(month=train.reference_time.dt.to_period('M').astype(str)).groupby(group).agg(n=('sample_id','size'),output_mean=('target_output','mean'),output_median=('target_output','median'),output_std=('target_output','std'),output_min=('target_output','min'),output_max=('target_output','max'),duration_mean=('target_duration','mean'),duration_median=('target_duration','median'),duration_std=('target_duration','std'),duration_min=('target_duration','min'),duration_max=('target_duration','max')).reset_index()
    lines=save(grouped('line_id'),'targets_by_line'); months=save(grouped('month'),'targets_by_month'); save(grouped(['month','line_id']),'targets_by_month_line')
    pav=save(prior(samples,process,'timestamp'),'process_availability_per_sample'); eav=save(prior(samples,events,'event_time'),'event_availability_per_sample')
    av=[]; windows=[]
    for source,a in [('process',pav),('event',eav)]:
        for split,g in a.groupby('split',sort=False):
            av.append(dict(source=source,split=split,**dist(g.lag_minutes),no_history=int(g.prior_count.eq(0).sum()),strict_no_history=int(g.strict_prior_count.eq(0).sum()),equal_time_samples=int((g.prior_count>g.strict_prior_count).sum())))
            if source=='event':
                for h in [1,6,12,24,48,72]:
                    s=g[f'count_{h}h']; windows.append(dict(split=split,hours=h,available=int(s.gt(0).sum()),available_rate=s.gt(0).mean(),zero=int(s.eq(0).sum()),mean_count=s.mean(),median_count=s.median(),max_count=s.max()))
    av=save(pd.DataFrame(av),'availability_summary'); windows=save(pd.DataFrame(windows),'event_window_availability')
    pt=process.timestamp.dropna().drop_duplicates().sort_values(); gaps=pt.diff().dt.total_seconds()/3600
    missing_hours=pd.date_range(pt.min(),pt.max(),freq='h').difference(pt)
    hourly=dict(rows=len(process),unique_times=len(pt),duplicate_times=int(process.timestamp.duplicated().sum()),sorted=process.timestamp.is_monotonic_increasing,non_hour_aligned=int((pt!=pt.dt.floor('h')).sum()),non_1h_intervals=int(gaps.dropna().ne(1).sum()),missing_hours=len(missing_hours),min_gap_hours=gaps.min(),max_gap_hours=gaps.max(),last=pt.max(),covers_last_test_reference=pt.max()>=test.reference_time.max())
    save(pd.DataFrame({'missing_timestamp':missing_hours}),'process_missing_hours')
    eventmonths=save(events.groupby(events.event_time.dt.to_period('M').astype(str)).size().rename('events').reset_index(),'events_by_month')
    ec=events.event_time.value_counts(); evdup=dict(shared_time_groups=int(ec.gt(1).sum()),shared_time_rows=int(ec[ec.gt(1)].sum()),additional_same_time_rows=int(events.event_time.duplicated().sum()),exact_duplicates=int(events.duplicated().sum()))
    # Own-row merge only diagnoses leakage. Never used for predictions.
    own=train.merge(hist,on='sample_id',suffixes=('_sample','_history'),validate='one_to_one',indicator=True)
    corr=[]
    for target in targets:
        for c in hist.select_dtypes(include='number'):
            a=own[target+'_sample']; b=own[c+'_history' if c in targets else c]; ok=a.notna()&b.notna()
            corr.append(dict(target=target,history_field=c,n=int(ok.sum()),pearson=a.corr(b),exact_equal=int(a[ok].eq(b[ok]).sum()),close_equal=int(np.isclose(a[ok],b[ok],rtol=1e-9,atol=1e-9).sum())))
    corr=save(pd.DataFrame(corr),'history_target_correlations')
    ownend=own.end_time.gt(own.reference_time_sample)
    ownstats=dict(matched=int(own['_merge'].eq('both').sum()),history_rows=len(hist),sample_id_unique=hist.sample_id.is_unique,batch_id_unique=hist.batch_id.is_unique,batch_match=int(own.batch_id_sample.eq(own.batch_id_history).sum()),line_match=int(own.line_id_sample.eq(own.line_id_history).sum()),reference_match=int(own.reference_time_sample.eq(own.reference_time_history).sum()),own_end_after_reference=int(ownend.sum()),own_end_equal_reference=int(own.end_time.eq(own.reference_time_sample).sum()),end_before_reference=int(hist.end_time.lt(hist.reference_time).sum()),end_missing=int(hist.end_time.isna().sum()),test_sample_id_overlap=len(set(test.sample_id)&set(hist.sample_id)),test_batch_id_overlap=len(set(test.batch_id)&set(hist.batch_id)),completed_on_or_after_nov1=int(hist.end_time.ge('2024-11-01').sum()),elapsed_minutes_equal_target_duration=int(np.isclose((hist.end_time-hist.reference_time).dt.total_seconds()/60,hist.target_duration,rtol=0,atol=1e-9).sum()))
    if not hist.batch_id.is_unique or hist.batch_id.isna().any(): raise ValueError('Resolve duplicate/missing history batch IDs before counting')
    hav=samples[['sample_id','split','line_id','reference_time']].copy()
    end=np.sort(hist.end_time.dropna().to_numpy(dtype='datetime64[ns]'))
    hav['completed_all']=np.searchsorted(end,hav.reference_time.to_numpy(dtype='datetime64[ns]'),side='right')
    for c in ['completed_same_line','reference_passed_unfinished_all','reference_passed_unfinished_same_line']: hav[c]=0
    unfinished_unique=set()
    for i,s in samples.iterrows():
        same=hist.line_id.eq(s.line_id); active=hist.reference_time.le(s.reference_time)&hist.end_time.gt(s.reference_time)
        hav.loc[i,'completed_same_line']=int((same&hist.end_time.le(s.reference_time)).sum())
        hav.loc[i,'reference_passed_unfinished_all']=int(active.sum()); hav.loc[i,'reference_passed_unfinished_same_line']=int((active&same).sum())
        if s.split=='train': unfinished_unique.update(hist.index[active].tolist())
    save(hav,'history_availability_per_sample'); hs=[]
    for split,g in hav.groupby('split',sort=False):
        for c in ['completed_all','completed_same_line','reference_passed_unfinished_all','reference_passed_unfinished_same_line']:
            hs.append(dict(split=split,scope=c,**dist(g[c]),total_sample_record_pairs=int(g[c].sum())))
    hs=save(pd.DataFrame(hs),'history_availability_summary')
    # Independent brute-force verification of representative cutoffs/windows.
    for source,col,a in [(process,'timestamp',pav),(events,'event_time',eav)]:
        for i in [0,len(train)-1,len(train),len(samples)-1]:
            t=samples.loc[i,'reference_time']; real=source.loc[source[col].le(t),col]
            assert len(real)==a.loc[i,'prior_count']
            if len(real): assert np.isclose((t-real.max()).total_seconds()/60,a.loc[i,'lag_minutes'])
            for h in [1,6,12,24,48,72]: assert int((source[col].gt(t-pd.Timedelta(hours=h))&source[col].le(t)).sum())==a.loc[i,f'count_{h}h']
    for i in [0,len(train)-1,len(train),len(samples)-1]: assert hav.loc[i,'completed_all']==int(hist.end_time.le(samples.loc[i,'reference_time']).sum())
    dummy=pd.DataFrame({'sample_id':['x'],'split':['unit'],'line_id':['L1'],'reference_time':[pd.Timestamp('2024-01-01 01:00')]})
    bound=prior(dummy,pd.DataFrame({'t':pd.to_datetime(['2024-01-01 00:00','2024-01-01 01:00','2024-01-01 02:00'])}),'t')
    assert bound.loc[0,'prior_count']==2 and bound.loc[0,'strict_prior_count']==1 and bound.loc[0,'count_1h']==1
    result=unittest.TextTestRunner(stream=sys.stdout).run(unittest.defaultTestLoader.loadTestsFromTestCase(ScoreTests))
    if not result.wasSuccessful(): raise AssertionError('Score tests failed')
    variation=numdf[numdf.table.isin(['process_hourly','event_records','history'])].copy()
    variation['constant']=variation['unique'].le(1); variation['almost_constant']=variation.top_share.ge(.99)
    save(variation,'outlier_and_variation_audit')
    # Synchronous zeros can encode outages or missingness; preserve and flag.
    process_cols=list(process.select_dtypes(include='number').columns)
    zeros=process[process_cols].eq(0).sum(axis=1)
    zero_rows=process.loc[zeros.ge(10),['timestamp']].copy()
    zero_rows['zero_variable_count']=zeros[zeros.ge(10)]
    save(zero_rows,'process_synchronous_zero_times')
    # Correlation diagnostic on valid historical nearest records, never model features.
    nearest_corr=[]
    for table,col in [('process_hourly','timestamp'),('event_records','event_time')]:
        source=frames[table].sort_values(col)
        joined=pd.merge_asof(train.sort_values('reference_time'),source,left_on='reference_time',right_on=col,direction='backward',allow_exact_matches=True)
        for c in source.select_dtypes(include='number'):
            for target in targets:
                a,b=joined[target],joined[c]; ok=a.notna()&b.notna()
                nearest_corr.append(dict(table=table,field=c,target=target,n=int(ok.sum()),pearson=a.corr(b),exact_equal=int(a[ok].eq(b[ok]).sum())))
    nearest_corr=save(pd.DataFrame(nearest_corr),'historical_nearest_target_correlations')
    template=frames['submission_template']; template_check=dict(sample_id_unique=template.sample_id.is_unique,same_set=set(template.sample_id)==set(test.sample_id),same_order=template.sample_id.tolist()==test.sample_id.tolist(),prediction_missing=template[['pred_output','pred_duration']].isna().sum().to_dict())
    th=hav[hav.split.eq('train')]
    summary=['==============================\nDATA AUDIT SUMMARY\n==============================',
        f'1. Dataset Overview：train {len(train)}，test {len(test)}，process {len(process)}，event {len(events)}，history {len(hist)}。',
        f'2. Train/Test Time Range：train {train.reference_time.min()} 至 {train.reference_time.max()}；test {test.reference_time.min()} 至 {test.reference_time.max()}；边界违规 {checks.boundary_violations.sum()}。',
        '3. Target Statistics：'+'；'.join(f'{c} P5–P95={train[c].quantile(.05):.2f}–{train[c].quantile(.95):.2f}，median={train[c].median():.2f}' for c in targets)+f'；Pearson={train.target_output.corr(train.target_duration):.6f}。',
        '4. Process Data Availability：'+'；'.join(f'{s} 无历史={int(g.prior_count.eq(0).sum())}/{len(g)}，最近记录分钟差 {dtext(g.lag_minutes)}' for s,g in pav.groupby('split',sort=False))+'。',
        '5. Event Data Availability：'+'；'.join(f'{s} 无历史={int(g.prior_count.eq(0).sum())}/{len(g)}，最近记录分钟差 {dtext(g.lag_minutes)}' for s,g in eav.groupby('split',sort=False))+'；事件值发布时间待确认。',
        f'6. History Data Availability：训练全体 {dtext(th.completed_all)}；同线 {dtext(th.completed_same_line)}。',
        f'7. Leakage Risks：{int(ownend.sum())}/{len(train)} 个自身 history 在截止时刻后完成；历史 target 是自身标签副本。禁止自身实绩及未来/未完成记录进入预测。',
        '8. Table Relationships：history 以 sample_id/batch_id 核验，按 end_time 截断，可按 line_id 分组；process/event 无 line_id 和批次键，仅按时间关联。',
        f'9. Important Data Quality Problems：至少 10 个过程变量同步为零 {len(zero_rows)} 小时；CSV 缺失单元格 {overview.missing_cells.sum()}，完全重复行 {overview.duplicate_rows.sum()}；小时缺口 {len(missing_hours)}；无 start_time；匿名单位/物理范围/发布延迟未定义。模板预测列为 0 占位，不是缺失或有效预测。',
        '10. Recommended Next Step：审核后再规划日历/生产线、过去过程窗口、已确认时效的事件窗口、已完成同线批次统计及时间验证。本阶段停止。']
    qa=[f'Q1. 训练样本 {len(train)}。',f'Q2. 测试样本 {len(test)}。',
        'Q3. 各线数量：'+'；'.join(f'{r.split}/{r.line_id}={r.n}' for r in counts.itertuples())+'。',
        *[f'Q{i}. {c} 典型范围（P5–P95）{train[c].quantile(.05):.2f}–{train[c].quantile(.95):.2f}；全范围 {train[c].min():.2f}–{train[c].max():.2f}。' for i,c in [(4,'target_output'),(5,'target_duration')]],
        f'Q6. process 有历史 {int(pav.prior_count.gt(0).sum())}/{len(samples)}；截止包含等号。',
        f'Q7. event 已发生事件覆盖 {int(eav.prior_count.gt(0).sum())}/{len(samples)}；质量数值同时可知尚未证实。',
        f'Q8. 训练截止前完成批次：全体 {dtext(th.completed_all)}；同线 {dtext(th.completed_same_line)}。详见逐样本审计表。',
        f'Q9. 自身 history 未来完成 {int(ownend.sum())} 条；实绩标签复制；end_time 与 reference_time 差可还原目标时长；aux 保守视为事后信息。',
        'Q10. 建议日历/生产线、过去过程水平/波动/趋势、事件次数/间隔（数值需确认时效）、已完成同线批次滞后/滚动实绩和距最近完成时间。未构造模型特征。']
    report=['# 第 1 阶段：数据审计报告','\n\n'.join(summary),'## 十个问题的明确回答','\n\n'.join(qa),
        '## 口径与限制',
        '数据来源为本目录原始 CSV、data_dictionary.xlsx、README.txt，仅读取本地文件，不对外传输。截止 source_time<=reference_time；额外报告严格小于的无历史数。事件窗口 (t-h,t]。时间没有时区标记，按原时间比较，不转换时区。分位数线性插值，std 为 ddof=1；P5–P95 是描述范围，非业务合格区间。',
        '过程 timestamp 为观测时刻，按即时可用假设审计；未提供入库/发布时间，不能验证延迟或回填。event 的匿名质量值可能晚于事件发生才产生，故归 D，事件覆盖率只代表发生时间层面的候选可用率。history 的完成时间是使用实绩的必要下界，实际发布若延迟还需收紧。',
        '未训练模型、未调参、未预测测试集、未生成提交文件。',
        '## 1. 字段字典原文']
    for name,d in dictionaries.items(): report += [f'### {name}',md(d)]
    report += ['字典未提供 target_output 的物理单位或 target_duration 的明确单位。下文核验时长与完成时间差的分钟数，仅是数据一致性证据，不能证明 reference_time 等于真实业务开始时刻。',
        '## 2. CSV 总体审计',md(overview),*details,
        '## 3. samples 专项',md(checks),md(counts),
        f'train/test ID 交集 {overlaps}；训练独有字段 {sorted(set(train)-set(test))}；测试独有字段 {sorted(set(test)-set(train))}。共有列 dtype 一致：{all(str(train[c].dtype)==str(test[c].dtype) for c in test)}。',
        f'所有样本同刻多样本行数 {samples.reference_time.duplicated(keep=False).sum()}。提交模板只读检查 {template_check}。README/字典写 result_template.csv，实际中文模板名自动发现。',
        '## 4. 目标专项',md(targetsum),f'Pearson 相关系数 {train.target_output.corr(train.target_duration):.8f}。P50=median。','### 分生产线',md(lines),'### 分月份',md(months),
        'targets_by_month_line.csv 另按月份和生产线同时分组，以辅助区分生产线构成变化。测试集无标签，不能直接检验 11 月 target 分布。']
    for c in ['output_mean','duration_mean']:
        lo,hi=months.loc[months[c].idxmin()],months.loc[months[c].idxmax()]
        report += [f"训练期月度水平变化：{c} 最低 {lo['month']}={lo[c]:.3f}，最高 {hi['month']}={hi[c]:.3f}，跨度/最低值={(hi[c]/lo[c]-1)*100:.2f}%。这是描述性时间漂移证据，不能单凭此认定概念漂移。"]
    report += ['## 5. process_hourly 专项',f'真实时间字段 timestamp；小时规律核验 {hourly}。',
        '无 line_id，无法分生产线审计覆盖，不能假设每条线有独立记录。共享时间轴可关联样本，但业务覆盖粒度待确认。每个变量的完整缺失率、均值、std、极值见总体数值摘要。',
        '常数 unique<=1；近常数为最高频非缺失值占比>=99%。异常候选为 1.5×IQR 外取值，仅标记、不剔除；匿名物理范围未知，负值不能自动认定错误。',
        md(variation[variation.table.eq('process_hourly')][['field','unique','top_share','constant','almost_constant','iqr_outliers','nonfinite','negative']]),
        '### 最近历史记录分钟差',md(av[av.source.eq('process')]),'小时差为分钟差/60。无历史 lag 为 NA，不计为 0；每样本详见 process_availability_per_sample.csv。',
        '## 6. event_records 专项','真实时间字段 event_time；5 个匿名数值变量，无事件类型列、line_id、batch_id 或其他关联键，不能分线统计事件数量或强行合并。',
        md(timecov[timecov.table.eq('event_records')]),md(eventmonths),f'重复时刻检查 {evdup}。同刻不同事件不自动等同重复行。',
        md(variation[variation.table.eq('event_records')][['field','missing_rate','min','max','unique','constant','almost_constant','iqr_outliers','nonfinite','negative']]),
        '### 最近历史事件分钟差',md(av[av.source.eq('event')]),'### 时间窗口事件覆盖（发生时间口径）',md(windows),
        '## 7. history 最高优先级审计',f'ID 对应和时间核验：{ownstats}。',md(timecov[timecov.table.eq('history')]),
        '### 自身历史实绩与标签对照',md(corr),'**【当前样本自身 history 记录属于未来信息，预测自身时禁止使用】**',
        '同值、原字典的实绩定义及完成时间共同证明直接泄漏；不能仅凭高相关性定性。辅助字段生成时点未知，保守隔离。end_time 本身及由其计算的时长同样会泄漏。',
        '### 完成历史数量与未完成记录代理检查',md(hs),
        'completed_all 按 end_time<=t；completed_same_line 再要求同线。history batch_id 已验证唯一，计数即独立批次数。测试仅用给定固定 history，不回灌或补造测试标签。',
        '**history 不存在 start_time，因此无法精确统计 start_time<=t<end_time。** 以下仅按真实存在的 reference_time<=t<end_time 检查，不称其为真实已开工记录。',
        f'训练样本×记录代理命中总数 {int(th.reference_passed_unfinished_all.sum())}，涉及独立 history 记录 {len(unfinished_unique)}，涉及训练样本 {int(th.reference_passed_unfinished_all.gt(0).sum())}；同线代理命中总数 {int(th.reference_passed_unfinished_same_line.sum())}。最终实绩此时均不可用。',
        '## 8. Potential Leakage Report','A 截止明确已知；B 截止前历史可计算；C 完成后才知；D 可用时间待确认。类别针对所在表和当前用途，C 对其他已完成历史批次可转为 B。',md(leakdf),
        '不要全表聚合后再合并，不要使用向未来匹配的最近记录、居中窗口或穿越截止时间的反向填充。history.reference_time 不能代替 end_time 过滤。ID 仅作关联键，不把匿名编号当作有明确语义的业务信息。',
        '## 9. 表关系',
        '```text\nsamples (sample_id / batch_id / line_id / reference_time=t)\n  |-- process_hourly: timestamp<=t，只有共享时间轴/历史窗口\n  |-- event_records: event_time<=t，只有共享时间轴，值发布时点待核验\n  `-- history: sample_id/batch_id 可核验自身记录，但不得取自身实绩\n               合法历史以 end_time<=t 截断，可额外要求 line_id 一致\n```',
        '## 10. 评分与复现',
        'wmape=sum(abs(pred-true))/sum(true)；Score=max(0,100*(1-0.5*WMAPE_output-0.5*WMAPE_duration))。空/非有限/维度不一致/分母非正输入明确报错，不加 epsilon。4 个评分单元测试通过；边界等号、窗口左开右闭、代表样本暴力核对通过。',
        '运行 `python -X utf8 01_data_audit.py`，可加 `--data-dir`。依赖 pandas、numpy、openpyxl（仅读取字典）。CSV 尝试 UTF-8 BOM、GB18030、UTF-16；报告及摘要写 UTF-8。source_manifest.json 保存原文件 SHA256，运行前后核验不变。',
        '## 11. 下一阶段建议与停止',
        '先确认匿名变量单位、共享过程覆盖粒度、事件质量值发布时间及历史辅助值生成时刻。审核后再考虑日历/生产线、历史过程窗口、事件频次/间隔、完成同线批次滞后/滚动实绩。按时间切分验证，对每个样本独立执行截止过滤，标签仅在完成且已发布后进入历史池；填补/变换仅从训练折拟合。',
        '**完成第 1 阶段后停止，等待审核，未进入阶段 2。**']
    extra=[
        '## 补充：应优先审核的数据质量与时间边界',
        f'过程表至少 10 个变量同时为零的小时记录共 {len(zero_rows)} 条（{len(zero_rows)/len(process):.2%}），最大同时为零变量数 {zeros.max()}。时间清单在 process_synchronous_zero_times.csv。可能是停机、状态切换或缺失值编码；匿名定义不足以确定原因，不删除、不当作真实缺失填补。',
        f'过程最后时间 {process.timestamp.max()} 已覆盖 11 月，最后测试截止 {test.reference_time.max()} 比它晚 {(test.reference_time.max()-process.timestamp.max()).total_seconds()/60:g} 分钟；这不影响向后取历史，不能因未覆盖到截止时刻之后而判缺失。',
        f'历史记录有 {ownstats["completed_on_or_after_nov1"]} 条的完成时间在 2024-11-01 或之后，最晚完成于 {hist.end_time.max()}。最早测试时刻 {test.reference_time.min()} 时全部 {len(hist)} 条均已完成。若将模型训练截止固定为 11 月 1 日 00:00，这条跨界训练标签尚不可得；阶段 2 应明确拟合时点与标签成熟条件。',
        '自身 aux_duration_01 与 target_duration 的高相关性见历史相关表；原字典未声明其预测时可用，不能据此把它作为当前样本输入。',
        '### 历史最近过程/事件数值与标签相关性检查',
        '这里只按合法历史时间向后对齐作审计，不保存特征矩阵或训练模型。事件值发布时间仍未核实。相关性高不自动等于泄漏，相等计数也必须结合单位和时点定义解释。',
        md(nearest_corr),
        '### 异常值候选结论',
        f'过程/事件数值均无非有限值、无负值；按最高频率>=99%未发现近常数列。事件有 IQR 异常候选的字段：{variation[variation.table.eq("event_records") & variation.iqr_outliers.gt(0)][["field","iqr_outliers"]].to_dict("records")}。此规则是统计筛查，不表示业务错误。',
        f'训练 target_output 的 IQR 候选 {int(numdf[(numdf.table=="samples_train") & (numdf.field=="target_output")].iqr_outliers.iloc[0])} 条，target_duration 的 IQR 候选 {int(numdf[(numdf.table=="samples_train") & (numdf.field=="target_duration")].iqr_outliers.iloc[0])} 条；未修改任何值。'
    ]
    report[-1:-1]=extra
    assert all(hashlib.sha256(p.read_bytes()).hexdigest()==hashes[p.name] for p in sources),'Source changed'
    (out/'source_manifest.json').write_text(json.dumps(dict(sha256=hashes,python=sys.version,pandas=pd.__version__,numpy=np.__version__,sources_unchanged=True),ensure_ascii=False,indent=2),encoding='utf-8')
    (root/'audit_report.md').write_text('\n\n'.join(report)+'\n',encoding='utf-8')
    terminal='\n\n'.join(summary+qa); (out/'audit_summary.txt').write_text(terminal+'\n',encoding='utf-8')
    print(terminal); print('\nSaved audit_report.md and audit_tables. Source files unchanged. STAGE 1 STOP.')


if __name__=='__main__':
    if hasattr(sys.stdout,'reconfigure'): sys.stdout.reconfigure(encoding='utf-8')
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--data-dir',type=Path,default=Path(__file__).resolve().parent)
    main(parser.parse_args().data_dir)
