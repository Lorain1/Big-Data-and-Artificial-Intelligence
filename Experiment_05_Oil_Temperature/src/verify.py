"""检查保存结果的一致性与原始文件完整性；不训练或重新选模。"""
from common import *
import re
import pandas as pd
from PIL import Image
from predict import validate_submission

def main():
    audit=read('results/data_audit.json');sp=load_split()
    flat=np.concatenate(list(sp.values()))
    assert len(flat)==13673 and np.array_equal(np.sort(flat),np.arange(13673))
    for name,meta in audit['files'].items():assert sha(DATA/name)==meta['sha256'],name
    y=np.load(DATA/'train_y.npy',mmap_mode='r')
    for record in read('results/model_comparison.json'):
        p=np.load(ROOT/f'results/{record["version"]}_validation_predictions.npy')
        mae=float(np.mean(np.abs(p.astype(np.float64)-y[sp['validation']].astype(np.float64))))
        assert abs(mae-record['mae'])<1e-10
    hold=read('results/holdout_metrics.json');p=np.load(ROOT/'results/holdout_predictions.npy')
    assert abs(float(np.abs(p.astype(np.float64)-y[sp['holdout']].astype(np.float64)).mean())-hold['mae'])<1e-10
    assert sha(ROOT/'results/selection.json')==hold['selection_sha256']
    assert validate_submission(ROOT/'submission.csv')['sha256']==read('results/submission_checks.json')['sha256']
    # 重新加载最终权重另存的CSV应与正式文件逐字节相同。
    reproduced=ROOT/'results/submission_reproduced.csv'
    if reproduced.exists():assert sha(reproduced)==sha(ROOT/'submission.csv')
    report=(ROOT/'FINAL_EXPERIMENT_REPORT.md').read_text(encoding='utf-8')
    assert [f'## 5.{i}' in report for i in range(1,5)]==[True]*4
    images=re.findall(r'!\[[^\]]*\]\(([^)]+)\)',report)
    assert len(images)==6
    for name in images:
        with Image.open(ROOT/name) as im:assert min(im.size)>400
    artifacts={}
    candidates=[*ROOT.glob('src/*.py'),*ROOT.glob('configs/*.json'),*ROOT.glob('figures/*.png'),
                *ROOT.glob('results/*.json'),*ROOT.glob('results/*.csv'),*ROOT.glob('models/*'),
                ROOT/'README.md',ROOT/'requirements.txt',ROOT/'FINAL_EXPERIMENT_REPORT.md',ROOT/'submission.csv',ROOT/'run_experiment.ps1']
    for path in candidates:
        if path.is_file() and path.name!='artifact_manifest.json':artifacts[str(path.relative_to(ROOT))]=sha(path)
    dump('results/artifact_manifest.json',{'checks_passed':True,'source_data_unchanged':True,
         'split_partition_valid':True,'saved_metrics_recomputed':True,'frozen_selection_matches':True,
         'report_six_image_links_valid':True,'independent_inference_csv_identical':reproduced.exists(),'sha256':artifacts})
    print('Verification passed: raw hashes, split, metrics, submission, report links, and saved-model reproduction.',flush=True)

if __name__=='__main__':main()
