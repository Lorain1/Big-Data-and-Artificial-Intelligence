"""Reproduction and label-perturbation checks; no new candidates."""
import sys
sys.dont_write_bytecode = True
import io
import json
import zipfile
import hashlib
import numpy as np
import pandas as pd
from sklearn.model_selection import KFold, train_test_split
import run_targeted as exp


def main():
    out=exp.HERE/'results'
    paths=[p for p in out.glob('*') if p.is_file() and p.name!='reproducibility_check.json']
    old={p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in paths}
    exp.run()
    same={p.name:old[p.name]==hashlib.sha256(p.read_bytes()).hexdigest() for p in paths}
    assert all(same.values()),same
    with zipfile.ZipFile(exp.HERE.parent/'student_release.zip') as z:
        d=pd.read_csv(io.BytesIO(z.read('student_release/train.csv')))
    y=d[['target_low','target_high']].to_numpy()
    arrays=exp.derive(d)
    outer,val=next(KFold(5,shuffle=True,random_state=exp.SEED).split(d))
    fit,cal=train_test_split(outer,test_size=.25,random_state=exp.SEED+1)
    changed=y.copy();changed[val]*=1.5
    invariant={}
    for name in exp.NAMES:
        p1,m1=exp.evaluate(name,fit,cal,val,arrays,y,exp.SEED+1)
        p2,m2=exp.evaluate(name,fit,cal,val,arrays,changed,exp.SEED+1)
        invariant[name]=bool(np.array_equal(p1,p2) and m1['calibration_q']==m2['calibration_q'])
    assert all(invariant.values())
    changed[cal]*=2
    c1,t1=exp.select_inside_fit(fit,arrays,y,1)
    c2,t2=exp.select_inside_fit(fit,arrays,changed,1)
    assert c1==c2 and t1.equals(t2)
    record=dict(repeated_run_identical=same,
                validation_label_perturbation_predictions_unchanged=invariant,
                outer_calibration_and_validation_labels_do_not_affect_selection=True,
                original_output_sha256=old)
    (out/'reproducibility_check.json').write_text(json.dumps(record,indent=2),encoding='utf-8')
    print('PASS: all result hashes reproduced; validation-label invariance; selection uses only fit labels.')


if __name__=='__main__':
    main()
