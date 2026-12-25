"""Independently verify the replay and quantify rank changes from tiny probability differences."""
from pathlib import Path
import json
import hashlib
import sys
import numpy as np
import pandas as pd

sys.dont_write_bytecode=True
sys.path.insert(0,str(Path.cwd()))
from src.data import CLASS_NAMES
from src.metrics import compute_multilabel_metrics

work=Path('step2/member_b/private/val_work')
ref=work.parent/'step1_inputs/frozen_prompts'
out=work/'outputs'
audit=json.loads((out/'replay_audit.json').read_text())
labels=['label_'+c for c in CLASS_NAMES]
masks=['mask_'+c for c in CLASS_NAMES]
probs=['prob_'+c for c in CLASS_NAMES]
def sha(x):
    return hashlib.sha256(x.read_bytes()).hexdigest()

def metric(frame):
    return compute_multilabel_metrics(frame[labels].to_numpy(),frame[probs].to_numpy(),frame[masks].to_numpy(bool),CLASS_NAMES)
checks=[]
for key,run in audit['runs'].items():
    for filename,expected in run['output_sha256'].items():
        assert sha(out/filename)==expected
    method,domain,split=run['method'],run['domain'],run['split']
    name=f'experiment_{method}_{domain}_{split}_100pct_seed42'
    current=pd.read_csv(out/f'predictions_{name}.csv')
    man=pd.read_csv(f'data/{domain}_manifest.csv')
    man=man.loc[man['split'].eq(split) & man[masks].astype(bool).any(axis=1)].sort_values(['patient_id','study_id','image_id'])
    expected=man[['domain','patient_id','study_id','image_id']].astype(str).agg('|'.join,axis=1).to_numpy()
    assert np.array_equal(expected,current.sample_id.to_numpy())
    assert np.array_equal(man[masks].to_numpy(),current[masks].to_numpy())
    assert np.array_equal(man[labels].to_numpy(),current[labels].to_numpy())
    with np.load(out/f'features_{name}.npz',allow_pickle=False) as f:
        assert np.array_equal(expected,f['sample_id'])
        assert np.array_equal(f['probabilities'],current[probs].to_numpy(np.float32))
        assert np.array_equal(f['labels'],current[labels].to_numpy())
        assert np.array_equal(f['mask'],current[masks].to_numpy())
        assert np.isfinite(f['text_features']).all()
        assert np.array_equal(f['z'],np.c_[f['v'],f['q']])
    record={'run':key,'rows':len(current),'label_pairs':int(current[masks].to_numpy().sum()),'artifact_identity':'pass'}
    if split=='test':
        true=pd.read_csv(ref/f'predictions_{name}.csv')
        assert np.array_equal(expected,true.sample_id.to_numpy())
        original,computed=metric(true),metric(current)
        record['metric_change_replay_minus_official']={s:computed[s]-original[s] for s in ('macro_auc','macro_f1','macro_auprc')}
        record['probability_check']=run['reference_check']
    checks.append(record)
result={'status':audit['status'],'checked':checks}
(work/'independent_comparison.json').write_text(json.dumps(result,ensure_ascii=False,indent=2))
print(json.dumps([{k:v for k,v in c.items() if k!='probability_check'} for c in checks],indent=2))
