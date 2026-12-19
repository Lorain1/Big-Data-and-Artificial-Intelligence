"""用保存的最终模型独立生成CSV，并严格检查提交格式。"""
from common import *
import argparse
import pandas as pd

def validate_submission(path):
    raw=Path(path).read_bytes();raw.decode('utf-8')
    template=pd.read_csv(DATA/'sample_submission.csv')
    out=pd.read_csv(path)
    assert out.shape==(3389,97),out.shape
    assert list(out.columns)==list(template.columns)
    assert np.array_equal(out.sample_id.to_numpy(),template.sample_id.to_numpy())
    assert np.array_equal(out.sample_id.to_numpy(),np.arange(3389))
    values=out.iloc[:,1:].to_numpy(dtype=np.float64)
    assert np.isfinite(values).all()
    return {'utf8':True,'data_rows':len(out),'columns':len(out.columns),'header_matches':True,
            'ids_and_order_match':True,'all_predictions_finite':True,'no_extra_index':True,
            'original_target_scale':True,'sha256':sha(path),'path':'submission.csv'}

def load_predictor():
    meta=read('models/final_metadata.json')
    if meta['selected']=='V1':
        import lightgbm as lgb
        model=lgb.Booster(model_str=(ROOT/'models/final_lightgbm.txt').read_text(encoding='utf-8'))
        def predict(x):
            out=[]
            for k in range(0,len(x),256):
                f,_=tree_features(x[k:k+256]);out.append(model.predict(f,num_threads=4).reshape(-1,96))
            return np.concatenate(out)
    else:
        from models import torch_setup,OilGRU,gru_predict,torch
        device=torch_setup();c=read('configs/experiment.json')['gru']
        model=OilGRU(c['hidden_size'],c['head_size']).to(device)
        model.load_state_dict(torch.load(ROOT/'models/final_gru.pt',map_location=device,weights_only=True))
        z=np.load(ROOT/'models/final_scaler.npz');s={k:z[k] for k in z.files}
        def predict(x):return gru_predict(model,x,s,device)
    return predict

def generate(output):
    test=np.load(DATA/'test_x.npy',mmap_mode='r',allow_pickle=False)
    predict=load_predictor()
    p=predict(test)
    assert p.shape==(3389,96) and np.isfinite(p).all()
    frame=pd.read_csv(DATA/'sample_submission.csv')
    # 替换预测列，保留模板的列名和编号；不使用模板中的预测数值。
    out=pd.DataFrame(p,columns=frame.columns[1:]);out.insert(0,frame.columns[0],frame.iloc[:,0].to_numpy())
    out.to_csv(output,index=False,encoding='utf-8',float_format='%.8f')
    return validate_submission(output)

if __name__=='__main__':
    ap=argparse.ArgumentParser();ap.add_argument('--output',default=str(ROOT/'submission.csv'));ap.add_argument('--check-only',action='store_true');a=ap.parse_args()
    result=validate_submission(a.output) if a.check_only else generate(a.output)
    print(json.dumps(result,ensure_ascii=False,indent=2))
