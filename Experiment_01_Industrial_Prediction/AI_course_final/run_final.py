from pathlib import Path
import numpy as np
import pandas as pd
from catboost import CatBoostRegressor

ROOT=Path(__file__).resolve().parent
DATA_DIR=ROOT/"data"

KEYS = ['sample_id', 'batch_id', 'line_id', 'reference_time']

TARGETS = ['target_output', 'target_duration']

P_COLS = [f'process_f{i:02d}' for i in range(1,17)]

KS = [3,5,10,20,50,100]

DAYS = [1,3,7,14,30]

NS_HOUR = 3600 * 10**9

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

def prepare(xtrain,xvalid,columns):
    """Constant selection and category vocabulary read training data only."""
    tr=xtrain[columns].copy(); va=xvalid[columns].copy()
    dropped=[c for c in columns if tr[c].nunique(dropna=True)<=1]
    tr=tr.drop(columns=dropped); va=va.drop(columns=dropped)
    vocab={}
    if 'line_id' in tr:
        vocab={v:i for i,v in enumerate(sorted(tr.line_id.dropna().unique()))}
        tr['line_id']=tr.line_id.map(vocab).fillna(-1)
        va['line_id']=va.line_id.map(vocab).fillna(-1)
    tr=tr.astype(np.float32); va=va.astype(np.float32)
    assert not np.isinf(tr.to_numpy()).any() and not np.isinf(va.to_numpy()).any()
    return tr,va,dropped,vocab


# 1. 读取数据
def load_data():
    train=pd.read_csv(DATA_DIR/"samples_train.csv")
    test=pd.read_csv(DATA_DIR/"samples_test.csv")
    process=pd.read_csv(DATA_DIR/"process_hourly.csv")
    history=pd.read_csv(DATA_DIR/"history.csv")
    template=pd.read_csv(DATA_DIR/"result_template_提交模板.csv",encoding="utf-8-sig")
    for data in (train,test): data["reference_time"]=pd.to_datetime(data["reference_time"])
    process["timestamp"]=pd.to_datetime(process["timestamp"])
    history["end_time"]=pd.to_datetime(history["end_time"])
    return train,test,process,history,template


def catboost_params(iterations):
    return dict(iterations=iterations,loss_function="MAE",eval_metric="MAE",learning_rate=.03,depth=6,l2_leaf_reg=5,random_seed=42,verbose=False,thread_count=4,allow_writing_files=False)


# 5. 训练产量模型
def train_output_model(features,target):
    model=CatBoostRegressor(**catboost_params(365));model.fit(features,target);return model


# 6. 训练时长模型
def train_duration_model(features,target):
    model=CatBoostRegressor(**catboost_params(192));model.fit(features,target);return model


# 8. 生成提交文件
def create_submission(template,pred_output,pred_duration):
    submission=template.copy()
    submission["pred_output"]=pred_output
    submission["pred_duration"]=pred_duration
    submission=submission[["sample_id","pred_output","pred_duration"]]
    path=ROOT/"submission_final.csv"
    submission.to_csv(path,index=False,encoding="utf-8-sig")
    check=pd.read_csv(path,encoding="utf-8-sig")
    assert len(check)==329 and check.sample_id.tolist()==template.sample_id.tolist()
    return path


def main():
    train,test,process,history,template=load_data()
    assert len(train)==2425 and len(test)==329 and test.sample_id.is_unique

    # 2. 构造基础特征
    train_base=build_base_features(train[KEYS]);test_base=build_base_features(test[KEYS])

    # 3. 构造生产过程特征：函数内部只选择 timestamp <= reference_time
    train_process=build_process_features(train[KEYS],process)
    test_process=build_process_features(test[KEYS],process)

    # 4. 构造历史批次特征：函数内部只选择 end_time <= reference_time，并拒绝自身历史
    train_history=build_history_features(train[KEYS],history)
    test_history=build_history_features(test[KEYS],history)

    output_columns=list(train_base.columns)+list(train_process.columns)
    duration_columns=list(train_base.columns)+list(train_history.columns)
    output_train_raw=pd.concat([train_base,train_process],axis=1)
    output_test_raw=pd.concat([test_base,test_process],axis=1)
    duration_train_raw=pd.concat([train_base,train_history],axis=1)
    duration_test_raw=pd.concat([test_base,test_history],axis=1)
    output_train,output_test,_,_=prepare(output_train_raw,output_test_raw,output_columns)
    duration_train,duration_test,_,_=prepare(duration_train_raw,duration_test_raw,duration_columns)

    forbidden={"sample_id","batch_id"}
    assert not forbidden.intersection(output_train.columns) and not forbidden.intersection(duration_train.columns)
    assert not any(c.startswith(("hist_","event_")) for c in output_train.columns)
    assert not any(c.startswith(("process_","event_")) for c in duration_train.columns)

    output_model=train_output_model(output_train,train.target_output)
    duration_model=train_duration_model(duration_train,train.target_duration)

    # 7. 预测测试集，只做非负截断
    pred_output=np.maximum(output_model.predict(output_test),0)
    pred_duration=np.maximum(duration_model.predict(duration_test),0)
    assert np.isfinite(pred_output).all() and np.isfinite(pred_duration).all()
    assert (pred_output>=0).all() and (pred_duration>=0).all()
    create_submission(template,pred_output,pred_duration)
    print("DONE")
    print("submission_final.csv generated successfully.")


if __name__=="__main__":
    main()
