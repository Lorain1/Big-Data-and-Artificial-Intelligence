"""Stage 2: causal features, frozen monthly validation and simple medians only.
Run: python -X utf8 02_feature_validation.py [--data-dir PATH]
No estimator library, final-test predictions, fitted preprocessing, or submission.
Feature windows are (reference_time-window, reference_time]; std uses ddof=1.
"""
from pathlib import Path
import argparse
import hashlib
import json
import sys
import time
import numpy as np
import pandas as pd

KEYS = ['sample_id', 'batch_id', 'line_id', 'reference_time']
TARGETS = ['target_output', 'target_duration']
P_COLS = [f'process_f{i:02d}' for i in range(1,17)]
E_COLS = [f'event_f{i:02d}' for i in range(1,6)]
MONTHS = ['2024-08','2024-09','2024-10']
KS = [3,5,10,20,50,100]
DAYS = [1,3,7,14,30]
NS_HOUR = 3600 * 10**9


def wmape(y_true, y_pred):
    a,b=np.asarray(y_true,float),np.asarray(y_pred,float)
    if a.ndim!=1 or a.shape!=b.shape or not a.size:
        raise ValueError('Expected matching nonempty vectors')
    if not np.isfinite(a).all() or not np.isfinite(b).all() or a.sum()<=0:
        raise ValueError('Finite inputs and positive truth sum required')
    return float(np.abs(a-b).sum()/a.sum())


def competition_score(y_output_true,y_output_pred,y_duration_true,y_duration_pred):
    return max(0.,100*(1-.5*wmape(y_output_true,y_output_pred)-.5*wmape(y_duration_true,y_duration_pred)))


def md(df):
    def f(x):
        if pd.isna(x): return 'NA'
        if isinstance(x,(float,np.floating)): return f'{x:.6g}'
        return str(x).replace('|',r'\|').replace('\n',' ')
    return '\n'.join(['| '+' | '.join(map(str,df.columns))+' |','| '+' | '.join(['---']*len(df.columns))+' |']+['| '+' | '.join(f(x) for x in row)+' |' for row in df.itertuples(index=False,name=None)])


def log(s):
    print(s,flush=True)


def nanos(s):
    return pd.to_datetime(s).to_numpy(dtype='datetime64[ns]').astype(np.int64)


def stats(a):
    """Matrix column stats, preserving no-observation/singleton NA."""
    if not len(a):
        return {k:np.full(a.shape[1],np.nan) for k in ['mean','std','min','max','median']}
    result={k:getattr(np,k)(a,axis=0) for k in ['mean','min','max','median']}
    result['std']=a.std(axis=0,ddof=1) if len(a)>1 else np.full(a.shape[1],np.nan)
    return result


def build_base_features(samples):
    s=samples[KEYS]; t=s.reference_time
    f=pd.DataFrame(index=s.index)
    f['line_id']=s.line_id.astype('string')
    for name in ['year','month','day','hour','minute','dayofweek']:
        f[name]=getattr(t.dt,name)
    f['dayofmonth']=t.dt.day
    f['is_weekend']=(t.dt.dayofweek>=5).astype(int)
    f['days_since_2024_03_01']=(t-pd.Timestamp('2024-03-01')).dt.total_seconds()/86400
    # Include fractional hour for a continuous daily phase.
    phase=t.dt.hour+t.dt.minute/60+t.dt.second/3600
    f['hour_sin']=np.sin(2*np.pi*phase/24); f['hour_cos']=np.cos(2*np.pi*phase/24)
    f['dow_sin']=np.sin(2*np.pi*t.dt.dayofweek/7); f['dow_cos']=np.cos(2*np.pi*t.dt.dayofweek/7)
    return f


def build_process_features(samples,process):
    src=process.sort_values('timestamp',kind='stable')
    ts=nanos(src.timestamp); vals=src[P_COLS].to_numpy(float)
    zero=(vals==0).sum(axis=1); sync=zero>=10; sync_ts=ts[sync]
    rows=[]
    for t in nanos(samples.reference_time):
        end=np.searchsorted(ts,t,side='right'); row={}
        latest=vals[end-1] if end else np.full(len(P_COLS),np.nan)
        for c,v in zip(P_COLS,latest): row[c+'_latest']=v
        row['minutes_since_latest_process']=(t-ts[end-1])/6e10 if end else np.nan
        for h in [6,12,24,48,72]:
            start=np.searchsorted(ts,t-h*NS_HOUR,side='right'); a=vals[start:end]
            row[f'process_{h}h_count']=len(a)
            st=stats(a)
            for stat,v in st.items():
                for c,x in zip(P_COLS,v): row[f'{c}_{h}h_{stat}']=x
            for c,j in zip(P_COLS,range(len(P_COLS))):
                row[f'{c}_{h}h_last_minus_mean']=a[-1,j]-st['mean'][j] if len(a) else np.nan
                row[f'{c}_{h}h_last_minus_first']=a[-1,j]-a[0,j] if len(a)>=2 else np.nan
                row[f'{c}_{h}h_range']=st['max'][j]-st['min'][j]
            if h in [6,24,72]:
                x=(ts[start:end]-t)/NS_HOUR; xc=x-x.mean() if len(x) else x
                slope=(xc[:,None]*(a-a.mean(axis=0))).sum(axis=0)/(xc@xc) if len(a)>=2 and xc@xc>0 else np.full(len(P_COLS),np.nan)
                for c,v in zip(P_COLS,slope): row[f'{c}_{h}h_slope_per_hour']=v
        row['latest_process_zero_count']=int(zero[end-1]) if end else np.nan
        row['latest_sync_zero_state']=int(sync[end-1]) if end else np.nan
        for h in [24,72]:
            start=np.searchsorted(ts,t-h*NS_HOUR,side='right')
            row[f'past_{h}h_sync_zero_hours']=int(sync[start:end].sum())
        si=np.searchsorted(sync_ts,t,side='right')
        row['hours_since_last_sync_zero']=(t-sync_ts[si-1])/NS_HOUR if si else np.nan
        rows.append(row)
    return pd.DataFrame(rows,index=samples.index)


def build_event_features(samples,events):
    src=events.sort_values('event_time',kind='stable')
    ts=nanos(src.event_time); vals=src[E_COLS].to_numpy(float); rows=[]
    for t in nanos(samples.reference_time):
        end=np.searchsorted(ts,t,side='right'); row={}
        latest=vals[end-1] if end else np.full(len(E_COLS),np.nan)
        for c,v in zip(E_COLS,latest): row[c+'_latest']=v
        row['event_minutes_since_last_event']=(t-ts[end-1])/6e10 if end else np.nan
        for h in [1,6,12,24,48,72]:
            start=np.searchsorted(ts,t-h*NS_HOUR,side='right'); a=vals[start:end]
            row[f'event_count_{h}h']=len(a)
            if h in [6,24,72]:
                for stat,vs in stats(a).items():
                    for c,v in zip(E_COLS,vs): row[f'{c}_{h}h_{stat}']=v
        rows.append(row)
    f=pd.DataFrame(rows,index=samples.index)
    assert all(c.startswith('event_') for c in f)
    return f


def build_history_features(samples,history_pool,return_audit=False):
    """Only selected pool targets and end_time are used; aux is never read.
    Frozen mode must supply a prefiltered, immutable eligible training pool.
    """
    pool=history_pool[['sample_id','line_id','end_time',*TARGETS]].sort_values(['end_time','sample_id'],kind='stable')
    scopes={'all':pool}
    scopes.update({str(line):g for line,g in pool.groupby('line_id')})
    indexed={k:(nanos(g.end_time),g[TARGETS].to_numpy(float),g.sample_id.to_numpy()) for k,g in scopes.items()}
    empty=(np.array([],dtype=np.int64),np.empty((0,2)),np.array([],dtype=object))
    rows=[]; audit=[]
    for s in samples[KEYS].itertuples(index=False):
        t=pd.Timestamp(s.reference_time).value; row={}; ar={'sample_id':s.sample_id,'reference_time':s.reference_time}
        for scope,key in [('all','all'),('same_line',str(s.line_id))]:
            ts,vals,ids=indexed.get(key,empty); end=np.searchsorted(ts,t,side='right')
            used=ids[:end]
            assert s.sample_id not in used, f'Own history leak: {s.sample_id}'
            assert end==0 or ts[end-1]<=t
            ar[scope+'_used_count']=end
            ar[scope+'_latest_end']=pd.Timestamp(ts[end-1]) if end else pd.NaT
            ar[scope+'_own_id_used']=False
            for lag in [1,2,3,5]:
                for j,target in enumerate(['output','duration']): row[f'hist_{scope}_{target}_lag{lag}']=vals[end-lag,j] if end>=lag else np.nan
            for k in KS:
                a=vals[max(0,end-k):end]
                row[f'hist_{scope}_last{k}_count']=len(a)
                for stat,v in stats(a).items():
                    for j,target in enumerate(['output','duration']): row[f'hist_{scope}_{target}_last{k}_{stat}']=v[j]
            for days in DAYS:
                start=np.searchsorted(ts,t-days*24*NS_HOUR,side='right'); a=vals[start:end]
                row[f'hist_{scope}_{days}d_count']=len(a)
                st=stats(a)
                for stat in ['mean','median','std']:
                    for j,target in enumerate(['output','duration']): row[f'hist_{scope}_{target}_{days}d_{stat}']=st[stat][j]
            if scope=='all':
                row['minutes_since_last_completed_batch']=(t-ts[end-1])/6e10 if end else np.nan
                row['completed_count_total']=end
            else:
                row['minutes_since_last_completed_same_line']=(t-ts[end-1])/6e10 if end else np.nan
                row['completed_count_same_line']=end
        rows.append(row); audit.append(ar)
    f=pd.DataFrame(rows,index=samples.index)
    return (f,pd.DataFrame(audit)) if return_audit else f


def build_features_for_samples(samples,process,events,history_pool,use_event=True):
    # Explicit allowlist: validation targets and own end_time cannot reach builders.
    s=samples[KEYS].copy()
    parts={'BASE':build_base_features(s),'PROCESS':build_process_features(s,process),'HISTORY':build_history_features(s,history_pool)}
    if use_event: parts['EVENT']=build_event_features(s,events)
    return pd.concat(parts.values(),axis=1),{g:list(v.columns) for g,v in parts.items()}


def select_feature_set(matrix,inventory,use_event=False):
    return matrix[[c for g,cols in inventory.items() if use_event or g!='EVENT' for c in cols]].copy()


def build_frozen_validation_fold(samples,history,month):
    cutoff=pd.Timestamp(month+'-01'); stop=cutoff+pd.offsets.MonthBegin(1)
    endmap=history.set_index('sample_id').end_time
    past=samples.reference_time.lt(cutoff)
    mature=samples.sample_id.map(endmap).le(cutoff)
    eligible=samples.loc[past&mature].copy()
    validation=samples.loc[samples.reference_time.ge(cutoff)&samples.reference_time.lt(stop)].copy()
    pool=history.loc[history.sample_id.isin(eligible.sample_id)&history.end_time.le(cutoff)].copy()
    assert len(pool)==len(eligible)
    assert set(pool.sample_id).isdisjoint(validation.sample_id)
    assert pool.end_time.le(cutoff).all()
    return dict(month=month,cutoff=cutoff,train=eligible,validation=validation,pool=pool,
                excluded=samples.loc[past&~mature].copy(),
                definition=dict(fold={'2024-08':'A','2024-09':'B','2024-10':'C'}[month],month=month,validation_start=cutoff,eligible_train_rows=len(eligible),excluded_unmatured_rows=int((past&~mature).sum()),validation_rows=len(validation),history_pool_rows=len(pool),history_latest_end=pool.end_time.max()))


def baseline_methods():
    return ['B0_global_median','B1_line_median']+[
        f'B2_{scope}_last{k}' for scope in ['all','same_line'] for k in [20,50,100]]+[
        f'B3_{scope}_{d}d' for scope in ['all','same_line'] for d in [3,7,14,30]]


def predict_baseline(method,eligible_train,sample_keys,hfeatures):
    """No validation target argument; all fallback medians fit eligible train only."""
    s=sample_keys[KEYS]
    global_med=eligible_train[TARGETS].median().to_numpy(float)
    line_med=eligible_train.groupby('line_id')[TARGETS].median()
    fallback=np.array([line_med.loc[line].to_numpy(float) if line in line_med.index else global_med for line in s.line_id])
    if method=='B0_global_median': return np.tile(global_med,(len(s),1)),0
    if method=='B1_line_median': return fallback,0
    if method.startswith('B2_'):
        scope=method[3:method.rfind('_last')]; suffix=method[method.rfind('_last')+1:]+'_median'
    else:
        scope=method[3:method.rfind('_')]; suffix=method.rsplit('_',1)[1]+'_median'
    cols=[f'hist_{scope}_{target}_{suffix}' for target in ['output','duration']]
    raw=hfeatures[cols].to_numpy(float); missing=np.isnan(raw)
    pred=np.where(missing,fallback,raw)
    assert np.isfinite(pred).all()
    return pred,int(missing.any(axis=1).sum())


def feature_quality(matrix,split):
    rows=[]
    for c in matrix:
        s=matrix[c]; n=s.notna().sum(); freq=s.value_counts(normalize=True)
        numeric=pd.api.types.is_numeric_dtype(s)
        rows.append(dict(matrix=split,feature=c,rows=len(s),dtype=str(s.dtype),missing_count=int(s.isna().sum()),missing_rate=s.isna().mean(),unique=int(s.nunique()),top_nonmissing_share=float(freq.iloc[0]) if len(freq) else np.nan,constant=bool(n>0 and s.nunique()==1),near_constant=bool(n>0 and len(freq) and freq.iloc[0]>=.99),all_missing=bool(n==0),infinite=int(np.isinf(s.to_numpy(float)).sum()) if numeric else 0))
    return pd.DataFrame(rows)


def leakage_scan(matrix,targets,split):
    rows=[]
    for c in matrix.select_dtypes(include='number'):
        a=matrix[c].to_numpy(float)
        for target in TARGETS:
            b=targets[target].to_numpy(float); ok=np.isfinite(a)&np.isfinite(b); n=int(ok.sum())
            if not n: continue
            exact=float(np.mean(a[ok]==b[ok])); close=float(np.mean(np.isclose(a[ok],b[ok],rtol=.001,atol=1e-8)))
            rel=float(np.mean(np.abs(a[ok]-b[ok]))/np.mean(np.abs(b[ok])))
            corr=float(np.corrcoef(a[ok],b[ok])[0,1]) if n>1 and np.std(a[ok])>0 and np.std(b[ok])>0 else np.nan
            alarm=n>=20 and (exact==1 or close>=.99 or (rel<=.001 and abs(corr)>=.9999))
            rows.append(dict(matrix=split,feature=c,target=target,valid_pairs=n,exact_fraction=exact,within_0_1pct_fraction=close,relative_mae=rel,pearson=corr,potential_leakage=alarm))
    return pd.DataFrame(rows)


def run_time_tests(samples,process,events,history,full_features,inventory,folds):
    results=[]
    def run(name,fn,detail):
        try:
            fn(); results.append(dict(test=name,status='PASS',detail=detail))
        except Exception as exc:
            results.append(dict(test=name,status='FAIL',detail=repr(exc)))
    def same(a,b): pd.testing.assert_frame_equal(a,b,check_dtype=False,atol=1e-9,rtol=1e-9)
    t=pd.Timestamp('2024-06-10 12:00')
    one=pd.DataFrame({'sample_id':['current'],'batch_id':['batch'],'line_id':['L1'],'reference_time':[t]})
    times=[t-pd.Timedelta(hours=6),t,t+pd.Timedelta(seconds=1)]
    synthetic_p=pd.DataFrame({'timestamp':times,**{c:[1.,2.,1e12] for c in P_COLS}})
    synthetic_e=pd.DataFrame({'event_time':times,**{c:[1.,2.,1e12] for c in E_COLS}})
    def t1():
        a=build_process_features(one,synthetic_p); b=build_process_features(one,synthetic_p.iloc[:2])
        same(a,b); assert a.iloc[0].process_f01_latest==2 and a.iloc[0].process_f01_6h_mean==2 and a.iloc[0].process_6h_count==1
    run('TEST 1 future process and exact window boundaries',t1,'t+1秒巨值不影响特征；t纳入；t-6h排除')
    def t2():
        a=build_event_features(one,synthetic_e); b=build_event_features(one,synthetic_e.iloc[:2])
        same(a,b); assert a.iloc[0].event_f01_latest==2 and a.iloc[0].event_f01_6h_mean==2 and a.iloc[0].event_count_6h==1
    run('TEST 2 future event and exact window boundaries',t2,'未来事件注入不影响；同刻纳入；左边界排除')
    sh=pd.DataFrame({'sample_id':['past','equal','current','future'],'line_id':['L1']*4,'end_time':[t-pd.Timedelta(days=1),t,t+pd.Timedelta(minutes=1),t+pd.Timedelta(days=1)],'target_output':[10.,20.,1e12,2e12],'target_duration':[30.,40.,1e12,2e12]})
    def t3():
        a=build_history_features(one,sh); b=build_history_features(one,sh.iloc[:2]); same(a,b)
        assert a.iloc[0].completed_count_total==2 and a.iloc[0].hist_all_output_lag1==20 and a.iloc[0].hist_all_1d_count==1
    run('TEST 3 history end cutoff',t3,'end_time<=t，future excluded；自然时间窗口左开右闭')
    rng=np.random.default_rng(20260919); chosen=np.sort(rng.choice(samples.index,size=24,replace=False))
    def t4():
        for i in chosen:
            row=samples.loc[i]; usable=history[history.end_time.le(row.reference_time)]
            assert row.sample_id not in set(usable.sample_id)
        a=build_history_features(one,sh); mutated=sh.copy(); mutated.loc[mutated.sample_id.eq('current'),TARGETS]=-1e14
        same(a,build_history_features(one,mutated))
        invalid=sh.copy(); invalid.loc[invalid.sample_id.eq('current'),'end_time']=t
        try: build_history_features(one,invalid)
        except AssertionError: pass
        else: raise AssertionError('Own ID guard did not fail closed')
    run('TEST 4 exclude own history',t4,'24个随机训练样本+修改自身未来标签不影响；非法自身入池主动报错')
    def t5():
        for fold in folds:
            val=fold['validation']; pool=fold['pool']; cutoff=fold['cutoff']
            assert set(val.sample_id).isdisjoint(pool.sample_id) and pool.end_time.le(cutoff).all()
            altered=history.copy(); altered.loc[altered.sample_id.isin(val.sample_id),TARGETS]=1e14
            rebuilt=build_frozen_validation_fold(samples,altered,fold['month'])
            pd.testing.assert_frame_equal(pool,rebuilt['pool'])
            small=val.iloc[[0,len(val)//2,-1]][KEYS]
            same(build_history_features(small,pool),build_history_features(small,rebuilt['pool']))
            _,audit=build_history_features(val[KEYS],pool,return_audit=True)
            assert audit.all_latest_end.le(cutoff).all() and not audit.all_own_id_used.any()
    run('TEST 5 frozen validation blocks month feedback',t5,'三个Fold全部验证ID与来源池无交集；篡改整月标签不改变池及特征')
    def close(a,b): np.testing.assert_allclose(a,b,rtol=1e-8,atol=1e-8,equal_nan=True)
    def t6():
        for i in chosen:
            s=samples.loc[i]; t=s.reference_time; f=full_features.loc[i]
            p=process[process.timestamp.le(t)].sort_values('timestamp')
            e=events[events.event_time.le(t)].sort_values('event_time')
            close(f.process_f01_latest,p.process_f01.iloc[-1])
            close(f.event_f01_latest,e.event_f01.iloc[-1])
            for h in [6,24,72]:
                w=p[p.timestamp.gt(t-pd.Timedelta(hours=h))]
                close(f[f'process_f01_{h}h_mean'],w.process_f01.mean())
                close(f[f'process_f01_{h}h_std'],w.process_f01.std())
                close(f[f'process_f01_{h}h_last_minus_first'],w.process_f01.iloc[-1]-w.process_f01.iloc[0] if len(w)>1 else np.nan)
                if len(w)>1:
                    x=(w.timestamp-t).dt.total_seconds().to_numpy()/3600
                    close(f[f'process_f01_{h}h_slope_per_hour'],np.polyfit(x,w.process_f01.to_numpy(),1)[0])
                ew=e[e.event_time.gt(t-pd.Timedelta(hours=h))]
                close(f[f'event_count_{h}h'],len(ew)); close(f[f'event_f01_{h}h_median'],ew.event_f01.median())
            for scope in ['all','same_line']:
                pool=history[history.end_time.le(t)]
                if scope=='same_line': pool=pool[pool.line_id.eq(s.line_id)]
                pool=pool.sort_values(['end_time','sample_id'])
                assert s.sample_id not in set(pool.sample_id)
                close(f['completed_count_total' if scope=='all' else 'completed_count_same_line'],len(pool))
                for target,short in [('target_output','output'),('target_duration','duration')]:
                    close(f[f'hist_{scope}_{short}_lag1'],pool[target].iloc[-1] if len(pool) else np.nan)
                    close(f[f'hist_{scope}_{short}_last20_median'],pool.tail(20)[target].median())
                    w=pool[pool.end_time.gt(t-pd.Timedelta(days=7))]
                    close(f[f'hist_{scope}_{short}_7d_mean'],w[target].mean())
            z=process.loc[process.timestamp.le(t)].copy(); z['sync']=z[P_COLS].eq(0).sum(axis=1).ge(10)
            close(f.past_24h_sync_zero_hours,z.loc[z.timestamp.gt(t-pd.Timedelta(hours=24)),'sync'].sum())
    run('TEST 6 brute-force 24 random samples',t6,'独立布尔筛选核对过程统计/slope、事件窗口、全体/同线历史lag与滚动、归零状态')
    def t7():
        for fold in folds:
            small=fold['validation'].iloc[:2].copy()
            altered=small.copy(); altered[TARGETS]=1e15
            a,_=build_features_for_samples(small,process,events,fold['pool'])
            b,_=build_features_for_samples(altered,process,events,fold['pool'])
            same(a,b)
            for method in baseline_methods():
                pa,_=predict_baseline(method,fold['train'],small[KEYS],a)
                pb,_=predict_baseline(method,fold['train'],altered[KEYS],b)
                close(pa,pb)
        # No fitted imputer/scaler/encoder exists; line mapping is categorical only.
    run('TEST 7 validation target cannot affect preprocessing',t7,'显式输入列白名单；改验证标签，特征及全部Baseline预测不变；无拟合预处理')
    def t8():
        a=select_feature_set(full_features,inventory,use_event=False)
        assert not any(c.startswith('event_') for c in a)
        assert set(full_features)-set(a)==set(inventory['EVENT'])
        assert all(c.startswith('event_') for c in inventory['EVENT'])
    run('TEST 8 EVENT switch',t8,'一键整体移除EVENT，其他列数值不变')
    def t9():
        assert wmape([1,9],[2,6])==.4
        close(competition_score([1,9],[2,6],[4,6],[5,5]),70)
        assert competition_score([1],[10],[2],[20])==0
        assert competition_score([1],[1],[2],[2])==100
    run('TEST 9 official scoring',t9,'分母为真实值总和，双目标各0.5，下限0')
    return pd.DataFrame(results),chosen


def main(root):
    start=time.monotonic(); root=root.resolve(); out=root/'stage2_tables'; out.mkdir(exist_ok=True)
    feature_dir=root/'stage2_features'; feature_dir.mkdir(exist_ok=True)
    def save(df,name): df.to_csv(out/(name+'.csv'),index=False,encoding='utf-8-sig'); return df
    sources=[root/n for n in ['samples_train.csv','samples_test.csv','process_hourly.csv','event_records.csv','history.csv','data_dictionary.xlsx','README.txt']]+list(root.glob('result_template*.csv'))
    hashes={p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in sources}
    prior_manifest=json.loads((root/'audit_tables/source_manifest.json').read_text(encoding='utf-8'))['sha256']
    assert all(hashes[n]==v for n,v in prior_manifest.items()),'Source changed since Stage 1'
    # Test labels are not loaded/generated; samples_test is hashed only.
    samples=pd.read_csv(root/'samples_train.csv',encoding='utf-8-sig',parse_dates=['reference_time'])
    process=pd.read_csv(root/'process_hourly.csv',parse_dates=['timestamp'])
    events=pd.read_csv(root/'event_records.csv',parse_dates=['event_time'])
    history=pd.read_csv(root/'history.csv',parse_dates=['reference_time','end_time'])
    assert samples.sample_id.is_unique and history.sample_id.is_unique and history.batch_id.is_unique
    assert set(samples.sample_id)==set(history.sample_id)
    assert history.end_time.notna().all() and samples.reference_time.notna().all()
    assert process[P_COLS].notna().all().all() and events[E_COLS].notna().all().all()
    assert history[TARGETS].notna().all().all()
    assert np.isfinite(process[P_COLS].to_numpy()).all() and np.isfinite(events[E_COLS].to_numpy()).all()
    assert history.end_time.gt(history.reference_time).all()
    assert process.timestamp.notna().all() and process.timestamp.is_unique and events.event_time.notna().all()
    log('Building chronological training features (no final-test predictions)...')
    full,inventory=build_features_for_samples(samples[KEYS],process,events,history,use_event=True)
    assert full.columns.is_unique and not {'sample_id','batch_id','reference_time','end_time',*TARGETS}&set(full)
    assert not any('aux_' in c for c in full)
    inv=save(pd.DataFrame([dict(group=g,feature=c,dtype=str(full[c].dtype),candidate_event=g=='EVENT') for g,cols in inventory.items() for c in cols]),'feature_inventory')
    qualities=[feature_quality(full,'train_all_chronological')]
    scans=[leakage_scan(full,samples[TARGETS],'train_all_chronological')]
    def stop_if_leak(scan):
        hits=scan[scan.potential_leakage]
        if len(hits):
            save(hits,'potential_leakage'); (root/'stage2_report.md').write_text('# Potential Leakage: STOP\n\n'+md(hits),encoding='utf-8')
            raise RuntimeError('Potential Leakage: immediately stopped, no feature matrices saved')
    stop_if_leak(scans[-1])
    log(f'Feature columns: '+str({g:len(c) for g,c in inventory.items()})+f'; total={len(full.columns)}')
    folds=[build_frozen_validation_fold(samples,history,m) for m in MONTHS]
    definitions=save(pd.DataFrame([f['definition'] for f in folds]),'fold_definition')
    membership=[]; freeze=[]; predictions=[]; scores=[]; frozen_matrices={}
    _,train_audit=build_history_features(samples[KEYS],history,return_audit=True)
    save(train_audit,'training_history_boundary_audit')
    for fold in folds:
        month=fold['month']; cutoff=fold['cutoff']; fit=fold['train']; val=fold['validation']; pool=fold['pool']
        log(f'Fold {month}: eligible={len(fit)}, excluded immature={len(fold["excluded"])}, validation={len(val)}')
        for status,frame in [('eligible_train',fit),('validation',val),('excluded_unmatured',fold['excluded'])]:
            membership.extend(dict(month=month,sample_id=sid,role=status) for sid in frame.sample_id)
        hf,audit=build_history_features(val[KEYS],pool,return_audit=True)
        # Non-history observations continue to arrive during the validation month.
        x=full.loc[val.index].copy(); x[inventory['HISTORY']]=hf[inventory['HISTORY']]
        pd.testing.assert_frame_equal(x[inventory['HISTORY']],hf[inventory['HISTORY']],check_dtype=False)
        frozen_matrices[month]=x
        qualities.extend([feature_quality(full.loc[fit.index],month+'_train'),feature_quality(x,month+'_frozen_validation')])
        scans.append(leakage_scan(x,val[TARGETS],month+'_frozen_validation')); stop_if_leak(scans[-1])
        source_ids=set(pool.sample_id); valid_ids=set(val.sample_id)
        pool_hash=hashlib.sha256('\n'.join(sorted(source_ids)).encode()).hexdigest()
        for row in audit.to_dict('records'):
            row.update(month=month,validation_start=cutoff,source_pool_rows=len(pool),source_pool_hash=pool_hash,validation_source_overlap=len(source_ids&valid_ids),pool_fixed=True)
            freeze.append(row)
        # Only deliberate diagnostic difference: eligible pool plus same-month labels,
        # with end_time<=sample time still enforced. Never saved as a feature matrix.
        seq_pool=pd.concat([pool,history[history.sample_id.isin(valid_ids)]],ignore_index=True)
        seq_h=build_history_features(val[KEYS],seq_pool)
        for mode,h in [('Frozen',hf),('Sequential_DIAGNOSTIC_ONLY',seq_h)]:
            for method in baseline_methods():
                pred,fallbacks=predict_baseline(method,fit,val[KEYS],h)
                wo=wmape(val.target_output,pred[:,0]); wd=wmape(val.target_duration,pred[:,1])
                score=competition_score(val.target_output,pred[:,0],val.target_duration,pred[:,1])
                scores.append(dict(month=month,mode=mode,method=method,validation_rows=len(val),wmape_output=wo,wmape_duration=wd,score=score,fallback_rows=fallbacks,fallback_rate=fallbacks/len(val)))
                if mode=='Frozen':
                    predictions.extend(dict(month=month,method=method,sample_id=sid,pred_output=float(p[0]),pred_duration=float(p[1])) for sid,p in zip(val.sample_id,pred))
        log(f'Fold {month} complete; frozen pool={len(pool)}, validation label overlap=0')
    scores=save(pd.DataFrame(scores),'baseline_scores')
    save(pd.DataFrame(membership),'fold_membership')
    freeze=save(pd.DataFrame(freeze),'history_freeze_audit')
    quality=save(pd.concat(qualities,ignore_index=True),'feature_missingness')
    scan=save(pd.concat(scans,ignore_index=True),'feature_target_similarity')
    save(scan[scan.potential_leakage],'potential_leakage')
    log('Running time-boundary, mutation-invariance and 24-sample independent tests...')
    tests,chosen=run_time_tests(samples,process,events,history,full,inventory,folds)
    save(tests,'time_boundary_tests')
    save(samples.loc[chosen,KEYS],'random_spotcheck_samples')
    if not tests.status.eq('PASS').all():
        (root/'stage2_report.md').write_text('# Stage 2 tests FAILED\n\n'+md(tests),encoding='utf-8')
        log(tests.to_string(index=False)); raise AssertionError('Boundary tests failed; matrices not saved')
    frozen=scores[scores['mode'].eq('Frozen')]
    rank=frozen.groupby('method').agg(mean_score=('score','mean'),std_score=('score',lambda s:s.std(ddof=0)),min_score=('score','min')).reset_index()
    wide=frozen.pivot(index='method',columns='month',values='score').rename(columns={'2024-08':'Aug_score','2024-09':'Sep_score','2024-10':'Oct_score'})
    rank=rank.merge(wide,on='method').sort_values(['mean_score','Oct_score','method'],ascending=[False,False,True]).reset_index(drop=True)
    save(rank,'baseline_ranking'); best=rank.iloc[0]; best_method=best['method']
    diag=scores.pivot(index=['month','method'],columns='mode',values='score').reset_index()
    diag['optimism_gap']=diag['Sequential_DIAGNOSTIC_ONLY']-diag.Frozen
    save(diag,'frozen_sequential_diagnostic')
    bestdiag=diag[diag.method.eq(best_method)]
    diag_rank=diag.groupby('method').agg(frozen_mean=('Frozen','mean'),sequential_mean=('Sequential_DIAGNOSTIC_ONLY','mean'),mean_gap=('optimism_gap','mean')).reset_index()
    save(diag_rank,'diagnostic_summary')
    log('All boundary tests passed. Saving audited causal matrices...')
    # No parquet engine is bundled: use interoperable gzip CSV without installing packages.
    # Keys separate from model columns. Target labels remain in original CSV only.
    full.rename_axis('row_index').to_csv(root/'features_train.csv.gz',index=True,compression='gzip')
    save(samples[KEYS].rename_axis('row_index').reset_index(),'feature_row_keys')
    for month,x in frozen_matrices.items():
        x.rename_axis('row_index').to_csv(feature_dir/('frozen_validation_'+month+'.csv.gz'),index=True,compression='gzip')
    save(pd.DataFrame(predictions),'frozen_baseline_validation_predictions')
    (out/'feature_sets.json').write_text(json.dumps(dict(groups=inventory,feature_set_A=[c for g,cols in inventory.items() if g!='EVENT' for c in cols],feature_set_B=list(full.columns),key_columns=KEYS,metadata_index='row_index',event_availability_assumption='event_time <= reference_time; publication delay unknown'),ensure_ascii=False,indent=2),encoding='utf-8')
    # Verify saved artifact shape/order and values for representative columns.
    saved=pd.read_csv(root/'features_train.csv.gz',index_col='row_index')
    assert saved.shape==full.shape and saved.index.tolist()==full.index.tolist() and saved.columns.tolist()==full.columns.tolist()
    for c in ['process_f01_latest','hist_same_line_output_lag1','event_count_24h']:
        np.testing.assert_allclose(saved[c],full[c],equal_nan=True)
    source_unchanged=all(hashlib.sha256(p.read_bytes()).hexdigest()==hashes[p.name] for p in sources)
    assert source_unchanged
    (out/'run_manifest.json').write_text(json.dumps(dict(source_sha256=hashes,source_unchanged=source_unchanged,python=sys.version,pandas=pd.__version__,numpy=np.__version__,random_seed=20260919,random_check_rows=24,near_copy_rule='valid_pairs>=20 and (100% exact or 99% within 0.1% relative or relative_MAE<=0.1% and abs(corr)>=0.9999)',std_feature_ddof=1,std_fold_score_ddof=0,baseline3_window='(sample.reference_time-days,sample.reference_time] within frozen pool',history_aux_used=False,final_test_prediction=False),ensure_ascii=False,indent=2),encoding='utf-8')
    write_report(root,out,full,inventory,definitions,scores,rank,bestdiag,diag_rank,quality,tests,scan,freeze,folds,time.monotonic()-start)
    log('STAGE 2 STOP. No final-test predictions or submission generated.')


def write_report(root,out,full,inventory,definitions,scores,rank,bestdiag,diag_rank,quality,tests,scan,freeze,folds,elapsed):
    best=rank.iloc[0]; trainq=quality[quality.matrix.eq('train_all_chronological')]
    counts=pd.DataFrame([dict(group=g,feature_count=len(cols)) for g,cols in inventory.items()])
    counts.to_csv(out/'feature_group_counts.csv',index=False,encoding='utf-8-sig')
    qsummary=quality.groupby('matrix').agg(columns=('feature','size'),missing_gt20=('missing_rate',lambda s:int(s.gt(.2).sum())),missing_gt50=('missing_rate',lambda s:int(s.gt(.5).sum())),all_missing=('all_missing','sum'),constant=('constant','sum'),near_constant=('near_constant','sum'),infinite_cells=('infinite','sum')).reset_index()
    qsummary.to_csv(out/'feature_quality_summary.csv',index=False,encoding='utf-8-sig')
    problem=quality[quality.missing_rate.gt(.2)|quality.constant|quality.near_constant|quality.infinite.gt(0)].copy()
    problem.to_csv(out/'feature_quality_flags.csv',index=False,encoding='utf-8-sig')
    # Quantify duplication explicitly rather than silently pruning requested features.
    duplicate_columns=[]
    for a,b in [('day','dayofmonth')]:
        if full[a].equals(full[b]): duplicate_columns.append(f'{a} 与 {b} 完全重复（按要求保留）')
    freeze_summary=freeze.groupby('month').agg(validation_samples=('sample_id','size'),pool_rows=('source_pool_rows','first'),pool_hash_count=('source_pool_hash','nunique'),validation_source_overlap=('validation_source_overlap','max'),max_source_end=('all_latest_end','max')).reset_index()
    frozen=scores[scores['mode'].eq('Frozen')]
    best_scores=frozen[frozen.method.eq(best['method'])]
    gap=bestdiag.optimism_gap.mean(); maxdiag=diag_rank.loc[diag_rank.mean_gap.idxmax()]
    summary=['==============================\nSTAGE 2 SUMMARY\n==============================',
        '1. Feature counts: '+', '.join(f'{g}={len(cols)}' for g,cols in inventory.items())+f', TOTAL={full.shape[1]}; training rows={len(full)}.',
        '2. Validation folds:\n'+'\n'.join(f'{r.month}: eligible train={r.eligible_train_rows}, excluded unmatured={r.excluded_unmatured_rows}, validation={r.validation_rows}' for r in definitions.itertuples()),
        f'3. Best simple Baseline: {best["method"]}; Aug={best.Aug_score:.4f}, Sep={best.Sep_score:.4f}, Oct={best.Oct_score:.4f}, Mean={best.mean_score:.4f}, Std={best.std_score:.4f}.',
        f'4. Frozen vs Sequential (same selected method): Frozen={bestdiag.Frozen.mean():.4f}, Sequential={bestdiag.Sequential_DIAGNOSTIC_ONLY.mean():.4f}, optimism gap={gap:+.4f}; diagnostic only.',
        f'5. Time leakage tests: {tests.status.eq("PASS").sum()}/{len(tests)} PASS; independent random spot checks=24.',
        '6. Potential leakage found in feature matrices: '+('YES' if scan.potential_leakage.any() else 'NO under declared tests')+'; EVENT publication time remains unverified.',
        f'7. Feature quality: train missing>20%={trainq.missing_rate.gt(.2).sum()}, missing>50%={trainq.missing_rate.gt(.5).sum()}, constants={trainq.constant.sum()}, near-constants={trainq.near_constant.sum()}, infinite={trainq.infinite.sum()}. Frozen short history windows expire; preserve NA.',
        f'8. Stage 3 feature sets: A=BASE+HISTORY+PROCESS ({full.shape[1]-len(inventory["EVENT"])} columns); B=A+EVENT ({full.shape[1]} columns); use_event switch implemented.',
        '9. Main workflow blocks own history targets, future process, future event and validation-month label feedback. Sequential feedback exists only in explicitly isolated diagnostic scores.',
        '10. Next: review Stage 2, confirm EVENT publication assumptions; then compare feature groups using frozen monthly validation. No boosting, neural networks, hyperparameter search, final-test predictions or submission. STOP.']
    parts=['# 第 2 阶段：合法特征工程、冻结时间验证与 Baseline',
        '\n\n'.join(summary),
        '## 范围与时间口径',
        '本阶段只生成历史特征和中位数 Baseline。原文件 SHA256 与第 1 阶段一致，执行前后不变。未读取/生成 11 月标签，未生成正式 submission。全部时间使用数据原有无时区时间；窗口左开右闭 (t-window,t]。过程、事件按每个样本实际 reference_time 持续可见；历史实绩在验证月初冻结。',
        '本地可用 Python 环境不含 Parquet 引擎，因此保存 features_train.csv.gz（gzip 压缩 CSV），无需安装依赖。这个全训练矩阵中每行均仅使用该行截止前的信息，但 **不能直接将其中验证月行当作 Frozen 验证矩阵**：三个验证月的 HISTORY 已另行冻结并分别保存。使用 build_frozen_validation_fold 配合对应冻结矩阵；fit 行按 fold_membership.csv 选择。',
        '## 1. 特征组与计算细节',md(counts),
        'BASE：line_id 保留类别字符串；year/month/day/hour/minute/dayofweek/dayofmonth/is_weekend；距 2024-03-01 的连续天数；含分钟/秒的小时周期 sin/cos，星期周期 sin/cos。sample_id、batch_id、reference_time 保存在独立 row key 表，绝不作为模型数值特征。day 与 dayofmonth 按要求保留，属于重复列。',
        'PROCESS：16列最新值、最近观测分钟差；6/12/24/48/72h 的 mean/std/min/max/median、last-minus-mean、last-minus-first、range，以及每窗口 count；6/24/72h 的线性斜率（单位为每小时，按实际观测时间回归）。最新归零数/归零状态、24/72h归零小时数、距最近归零小时。原始零值全部保留，不删除、不填补；第一次归零前的等待时间为 NA。',
        'EVENT：所有列以 event_ 开头。5列最新值、event_minutes_since_last_event、1/6/12/24/48/72h 次数、6/24/72h 数值统计 mean/std/min/max/median。没有事件时 count=0，数值为 NA。严格过滤 event_time<=t，但实际发布时间未知，仍属候选可用信息。',
        'HISTORY：仅实绩 target_output/target_duration，aux 三列完全不用。全体/同线 lag1/2/3/5；最近3/5/10/20/50/100批次的 mean/median/std/min/max 与实际 count；过去1/3/7/14/30天按 end_time 的 count、双目标 mean/median/std；距最近完成分钟差和完成总数。完成时间相同按 sample_id 稳定排序，仅为确定性排序，不将 ID 编码为特征。',
        '所有 std 为样本标准差 ddof=1；不足2条时 std、斜率及 last-minus-first 为 NA。最近 K 条不足 K 时用已有记录，并输出 count；lag 不足对应条数则为 NA。无历史时连续值为 NA、计数为0。保留 NaN，不使用未来填充。',
        '## 2. 主验证 Fold 与标签成熟',md(definitions),
        'eligible train 同时满足 reference_time<validation_start 且自身 history.end_time<=validation_start；冻结 history_pool 还必须属于 eligible train ID 集合。仅参考时刻较早但标签尚未成熟的样本不进入拟合，也不进入本月冻结池。每个训练行的 history 则按该行自己的 reference_time 截断，自动加 own-ID 不入池断言。',
        '### 冻结来源核验',md(freeze_summary),
        'history_freeze_audit.csv 对每个验证样本保存固定池哈希、来源池数量、最大来源完成时刻、当前ID命中及验证ID交集。一个Fold只有一个池哈希，验证ID来源交集必须为0。不会在月中加入刚成熟的验证标签，也不会月中加入边界排除的训练标签。',
        '## 3. Baseline 定义及回退',
        'B0：成熟训练 Fold 全局双目标中位数。B1：成熟训练 Fold 同线中位数，未知生产线回退全局。B2：冻结池内最近20/50/100已完成批次，全体或同线中位数。B3：冻结池内 (样本t-d天,t] 的3/7/14/30天中位数，全体或同线。',
        '**B3 的窗口锚定各样本 reference_time，而不是月初。** 因为池固定，窗口会逐渐过期；这与 HISTORY 自然时间窗口特征保持一致。窗口无历史时先回退到 eligible train 同线中位数，再回退全局。B2 同样在没有可用记录时执行该回退。所有回退只读取成熟训练标签，baseline_scores.csv 明确记录 fallback_rows/rate。',
        '这里只枚举用户指定的16个简单中位数规则，未做复杂模型拟合或超参数搜索。按3个Frozen Fold等权平均Score选择，均值并列时看Oct Score。std使用3个Fold的总体标准差 ddof=0；不采用Sequential排名。',
        '### 全部 Frozen 成绩（官方双目标 WMAPE 与 Score）',md(frozen),
        '### Frozen Baseline 排名',md(rank),
        '### 最优简单规则',md(best_scores),
        '## 4. Frozen vs Sequential 诊断',
        'Sequential 仅在原冻结池上追加验证月样本的历史实绩，仍要求 end_time<=当前样本reference_time。B0/B1训练中位数不变，B2/B3规则与窗口锚点也不变，因此差异只来自验证月标签回灌。未保存Sequential特征矩阵，不参与主Score或方法选择。',md(bestdiag),
        '### 所有方法的诊断均值',md(diag_rank),
        f'已选方法均值差 {gap:+.4f} 分。所有方法最大平均差来自 {maxdiag.method}：{maxdiag.mean_gap:+.4f} 分。正差表示验证月标签逐步回灌导致的乐观偏差；负差表示该方法回灌未改善，不改变其只能用于诊断的性质。差值为描述性比较，不是显著性检验。',
        '## 5. 特征质量',md(qsummary),
        '常数=非缺失唯一值数1；近常数=非缺失最高频值占比>=99%（包含常数）；全缺失单列另标识，不伪装为常数。各列、各Fold训练/验证的完整缺失率及标记见 feature_missingness.csv、feature_quality_flags.csv。',
        '### 完整训练矩阵：缺失率超过20%的列',md(trainq[trainq.missing_rate.gt(.2)][['feature','missing_count','missing_rate']]),
        '### 完整训练矩阵：缺失率超过50%的列',md(trainq[trainq.missing_rate.gt(.5)][['feature','missing_count','missing_rate']]),
        '### 完整训练矩阵：常数及近常数列',md(trainq[trainq.constant|trainq.near_constant][['feature','unique','top_nonmissing_share','constant','near_constant']]),
        '冻结验证池的短时间窗口逐渐没有记录，属于真实一次性月度预测的信息限制，不是应该用验证标签修补的缺失。窗口count为0而数值为NA；月份/年份和固定历史lag在单Fold内常数也有合理原因。',
        '## 6. Potential Leakage 检查',
        '扫描完整训练及每个Frozen验证矩阵的每个数值特征，对比双目标。至少20个有效配对时，若100%精确相等、99%在0.1%相对误差内，或relative MAE<=0.1%且|相关系数|>=0.9999，则立即停止。缺失列不参与无意义比较；所有配对数和指标保存在 feature_target_similarity.csv。',
        f'本次命中 {int(scan.potential_leakage.sum())} 项；这说明在声明的阈值和来源断言下未发现目标副本，不代表可证明未知发布延迟为零。EVENT依然需要后续有/无组消融与可用时点核验。',
        '禁止当前样本自身 target/end_time/aux 进入输入；end_time 只用于其他已完成批次的筛选和新鲜度。生成器只读 samples 的键与reference_time，不接收验证标签作为预处理输入。无imputer/scaler/encoder的fit步骤，后续引入时必须仅拟合训练Fold。',
        '## 7. 时间边界单元测试',md(tests),
        '随机24行使用固定种子20260919，清单保存为random_spotcheck_samples.csv。除了布尔筛选独立复算，还测试未来极端值注入、修改自身未来标签、篡改整月验证标签、边界等号与左边界排除，以及EVENT整体开关。',
        '## 8. 推荐进入 Stage 3 的特征集合',
        f'A：BASE+HISTORY+PROCESS，共 {full.shape[1]-len(inventory["EVENT"])} 列；B：A+EVENT，共 {full.shape[1]} 列。通过 select_feature_set(matrix, inventory, use_event=False/True) 或 build_features_for_samples 的同名开关选择；精确列名写入 feature_sets.json。',
        'HISTORY已由中位数规则提供直接Baseline证据。BASE/PROCESS保留为下一阶段候选，当前Baseline未利用其全部信息，不能据本阶段声称这些组已经提高成绩；EVENT同样尚无有效性结论。常数、day/dayofmonth重复、max-min/range等代数冗余应在下一阶段按训练Fold诊断后处理，当前保留用户要求的完整第一版。',
        '下一阶段优先做严格Frozen特征组消融，兼顾三折均值、波动和10月成绩；核验EVENT质量值发布延迟。不要以Sequential较高分替代主验证。11月实际拟合截止也须单独设定，尤其最后一条训练标签于11月1日01:04成熟，不能默认月初00:00已可用。',
        '## 9. 产物与复现',
        '运行 `python -X utf8 02_feature_validation.py`，可加 `--data-dir`。依赖numpy/pandas，未使用机器学习库。代码包含用户建议的全部构建函数及官方评分函数。',
        '- `features_train.csv.gz`：全部训练行的逐样本因果特征，不含标签；row_index是对齐元数据，禁止作为模型特征。\n- `stage2_features/frozen_validation_YYYY-MM.csv.gz`：对应月份的真正Frozen矩阵，不含标签。\n- `stage2_tables/feature_row_keys.csv`：行号与样本键、生产线、时间。\n- `fold_membership.csv`：各Fold拟合、验证、标签未成熟排除的ID清单。\n- `baseline_scores.csv`、`baseline_ranking.csv`：官方评分和Frozen排名。\n- `frozen_baseline_validation_predictions.csv`：仅8/9/10月验证预测，供复核；不是11月提交。\n- `history_freeze_audit.csv`、`time_boundary_tests.csv`、特征清单/缺失/质量/相似度表与run_manifest.json：来源和检查证据。',
        f'全部测试通过后才保存矩阵，并读取压缩文件核验shape、列顺序和代表数值。运行用时约 {elapsed:.1f} 秒；原始输入哈希不变。',
        '**第 2 阶段到此停止，等待审核。未训练Boosting/神经网络，未执行模型融合/搜索，未预测11月测试标签或生成正式提交。**']
    (root/'stage2_report.md').write_text('\n\n'.join(parts)+'\n',encoding='utf-8')
    (out/'stage2_summary.txt').write_text('\n\n'.join(summary)+'\n',encoding='utf-8')
    log('\n\n'.join(summary))


if __name__=='__main__':
    if hasattr(sys.stdout,'reconfigure'): sys.stdout.reconfigure(encoding='utf-8')
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--data-dir',type=Path,default=Path(__file__).resolve().parent)
    main(parser.parse_args().data_dir)
