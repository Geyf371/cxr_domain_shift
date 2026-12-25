"""Replay the Step 1 frozen prompt protocol on MIMIC val and both test sets.

Run from the repository root with a clean Python 3.10-3.12 environment, repository
requirements and nltk/regex/requests/tqdm/filelock/packaging. Use the supplied
Step 0 model cache with its pinned transformers and slow BERT tokenizer.
"""
from __future__ import annotations
import argparse
import json
import os
from pathlib import Path
import platform
import sys
import time

sys.dont_write_bytecode = True
parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument('--brief', action='store_true', help='Print a one-line summary for each CPU evaluation and control.')
parser.add_argument('--repo', type=Path, default=Path.cwd())
parser.add_argument('--resources', type=Path, default=Path('../step0交接资源'))
parser.add_argument('--reference', type=Path, default=Path('step2/member_b/private/step1_inputs/frozen_prompts'))
parser.add_argument('--output-dir', type=Path, default=Path('step2/member_b/private/val_work/outputs'))
parser.add_argument('--splits', nargs='+', choices=['mimic_val', 'mimic_test', 'chexpert_test'], default=['mimic_val', 'mimic_test', 'chexpert_test'])
args = parser.parse_args()
repo = args.repo.resolve()
resources = args.resources.resolve()
reference = args.reference.resolve()
out = args.output_dir.resolve()
out.mkdir(exist_ok=True, parents=True)
sys.path.insert(0, str(repo))
os.environ['HF_HOME'] = str(out.parent/'hf_home')
os.environ['MPLCONFIGDIR'] = str(out.parent/'mpl_cache')
os.environ['XDG_CACHE_HOME'] = str(out.parent/'cache')
os.environ['HF_HUB_OFFLINE'] = '1'
os.environ['TRANSFORMERS_OFFLINE'] = '1'

import numpy as np
import pandas as pd
import PIL
import sklearn
import torch
import torchvision
from src.artifact_contract import validate_step1_artifacts
from src.data import CLASS_NAMES, load_manifest, assert_patient_disjoint, make_loader
from src.evaluator import evaluate_model
from src.model_adapter import MedCLIPAdapter
from src.model_loader import load_medclip
from src.prompts import PROMPT_SET_VERSION
from src.runtime import seed_everything, write_json, sha256_file
from src.feature_analysis import compare_feature_caches

P = ['prob_' + x for x in CLASS_NAMES]
L = ['logit_' + x for x in CLASS_NAMES]
MASK = ['mask_' + x for x in CLASS_NAMES]
Y = ['label_' + x for x in CLASS_NAMES]
METHODS = {1:'pretrained',5:'pretrained_5prompts'}
report = {'status':'started','device':'cpu','batch_size':4,'cpu_threads':4,'seed':42,
          'prompt_set_version':PROMPT_SET_VERSION,'versions':{'python':platform.python_version(),
          'torch':torch.__version__,'torchvision':torchvision.__version__,'numpy':np.__version__,
          'pandas':pd.__version__,'scikit_learn':sklearn.__version__,'pillow':PIL.__version__},
          'source_sha256':{str(p.relative_to(repo)):sha256_file(p) for p in
          [repo/'src'/name for name in ('model_adapter.py','model_loader.py','prompts.py','data.py','evaluator.py','metrics.py')]+
          [repo/'data'/f'{d}_manifest.csv' for d in ('mimic','chexpert')]},
          'script_sha256':sha256_file(Path(__file__)), 'runs':{}, 'feature_checks':{}}
report_path = out/'replay_audit.json'
def log(event, details):
    write_json(report_path,report)
    if not args.brief:
        print(json.dumps({'event':event,**details},ensure_ascii=False),flush=True)
    elif event == 'loading_model':
        print(f"MedCLIP | {report['device']} | batch={report['batch_size']} | seed={report['seed']} | torch={details['torch']}",flush=True)
    elif event.startswith('smoke_'):
        print(f"{event}  n={details['rows']}  max probability error={details['max_abs_probability_difference']:.2e}",flush=True)
    elif event.startswith('completed_'):
        delta = details.get('reference_check',{}).get('max_abs_probability_difference')
        err = 'NA' if delta is None else f'{delta:.2e}'
        print(f"{details['domain']}_{details['split']:<4} {details['method']:<20} n={details['rows']:3}  labels={details['valid_labels']:4}  max|dp|={err:>8}  {details['elapsed_seconds']:.2f}s",flush=True)
    elif event.startswith('feature_check_'):
        print(f"{event}  max|dv|={details['max_absolute_difference']:.2e}  within tolerance={details['within_tolerance']}",flush=True)
    elif event=='complete':
        print(f"{details['runs']} completed runs. Audit status: {report['status']}.",flush=True)

def frame_for(domain, split):
    frame = load_manifest(repo/'data'/f'{domain}_manifest.csv')
    assert_patient_disjoint([group for _,group in frame.groupby('split')])
    sel = frame.loc[frame.split.eq(split)].copy().sort_values(['patient_id','study_id','image_id'])
    assert len(sel) == (500 if domain=='mimic' else 1000)
    anchor = 'files' if domain=='mimic' else 'train'
    def mapped(p):
        suffix = str(p).replace(chr(92),'/').split(f'/{anchor}/',1)[1]
        path = resources/domain/anchor/suffix
        if not path.is_file():
            raise FileNotFoundError(path)
        return str(path)
    sel['image_path'] = sel['image_path'].map(mapped)
    return sel

def compare(frame, name, domain, full):
    official_path = reference/f'predictions_experiment_{name}_{domain}_test_100pct_seed42.csv'
    truth = pd.read_csv(official_path).set_index('sample_id')
    got = frame.set_index('sample_id')
    assert truth.index.is_unique and got.index.is_unique
    if full:
        assert set(truth.index)==set(got.index)
    aligned = truth.loc[got.index]
    for columns in [MASK,Y,['patient_id','image_id']]:
        assert np.array_equal(got[columns].to_numpy(),aligned[columns].to_numpy())
    a = got[P].to_numpy(float)
    b = aligned[P].to_numpy(float)
    diff = np.abs(a-b)
    label_flip = (a>=.5)!=(b>=.5)
    valid = aligned[MASK].to_numpy(bool)
    result = {'reference':official_path.name,'reference_sha256':sha256_file(official_path),'rows':len(got),
              'compared_values':int(a.size),'exact_probability_values':int(np.count_nonzero(a==b)),
              'max_abs_probability_difference':float(diff.max()),
              'mean_abs_probability_difference':float(diff.mean()),
              'max_abs_logit_difference':float(np.abs(got[L].to_numpy(float)-aligned[L].to_numpy(float)).max()),
              'threshold_disagreements':int(label_flip.sum()),
              'valid_threshold_disagreements':int((valid & label_flip).sum())}
    if not np.isfinite(diff).all() or diff.max()>1e-5:
        log('incompatible',result)
        raise RuntimeError('Replay probabilities do not match the supplied Step 1 test predictions within 1e-5.')
    return result

def evaluate(frame,domain,split,k,folder,check=False):
    name = METHODS[k]
    loader = make_loader(frame,bundle.processor,batch_size=4,shuffle=False,seed=42)
    start = time.monotonic()
    ret = evaluate_model(models[k],loader,domain=domain,split=split,method=name,budget='100pct',
                         seed=42,output_dir=folder,threshold=.5,scope='experiment',provenance=bundle.provenance)
    paths = {k:Path(p) for k,p in ret['paths'].items()}
    arr = ret['feature_arrays']
    arr['probabilities'] = ret['predictions'][P].to_numpy(np.float32)
    arr['logits'] = ret['predictions'][L].to_numpy(np.float32)
    np.savez_compressed(paths['features'],**arr)
    meta = json.loads(paths['metadata'].read_text())
    meta['feature_shapes'] = {a:list(b.shape) for a,b in arr.items()}
    meta['local_replay'] = True
    meta['subset_check_only'] = check
    write_json(paths['metadata'],meta)
    validate_step1_artifacts(predictions=paths['predictions'], features=paths['features'],metadata=paths['metadata'])
    csv = pd.read_csv(paths['predictions'])
    assert len(csv)==int(frame[MASK].astype(bool).any(axis=1).sum())
    assert np.array_equal(arr['probabilities'],csv[P].to_numpy(np.float32))
    assert np.array_equal(arr['z'],np.concatenate([arr['v'],arr['q']],axis=1))
    result = {'method':name,'domain':domain,'split':split,'input_count':len(frame),
              'rows':len(csv),'valid_labels':int(csv[MASK].to_numpy(bool).sum()),
              'elapsed_seconds':round(time.monotonic()-start,3),
              'output_sha256':{p.name:sha256_file(p) for p in paths.values()}}
    if split=='test':
        result['reference_check'] = compare(csv,name,domain,not check)
    return result,paths['features']

seed_everything(42)
torch.set_num_threads(4)
cache = out.parent/'model_overlay'
cache.mkdir(exist_ok=True)
for child in (resources/'step0_model').iterdir():
    if child.name=='hf_cache':continue
    link = cache/child.name
    if not link.exists():link.symlink_to(child,target_is_directory=child.is_dir())
    if link.resolve()!=child.resolve():raise ValueError('Unexpected model overlay path')
(cache/'hf_cache').mkdir(exist_ok=True)
log('loading_model',report['versions'])
bundle = load_medclip({'model':{'device':'cpu','cache_dir':str(cache)}})
import transformers
assert transformers.__version__=='4.24.0'
report['versions']['transformers'] = transformers.__version__
report['weights_sha256'] = bundle.provenance['weights_sha256']
models = {k:MedCLIPAdapter(bundle,templates=k) for k in METHODS}
smoke = frame_for('mimic','test').iloc[:40]
report['smoke_check'] = {}
for k,name in METHODS.items():
    meta = json.loads((reference/f'metadata_experiment_{name}_mimic_test_100pct_seed42.json').read_text())
    assert meta['prompts']==models[k].prompt_texts and meta['sha256']==bundle.provenance['sha256']
    checks,_ = evaluate(smoke,'mimic','test',k,out.parent/'smoke',True)
    report['smoke_check'][name] = checks['reference_check']
    log('smoke_'+name,checks['reference_check'])
for key in args.splits:
    domain,split = key.split('_')
    frame = frame_for(domain,split)
    outputs = []
    for k,name in METHODS.items():
        info,feature_path = evaluate(frame,domain,split,k,out)
        outputs.append(feature_path)
        report['runs'][key+'_'+name] = info
        log('completed_'+key+'_'+name,{k:v for k,v in info.items() if k!='output_sha256'})
    check = compare_feature_caches(*outputs,expect_frozen=True)
    assert check['within_tolerance']
    report['feature_checks'][key] = check
    log('feature_check_'+key,check)
report['status'] = 'passed'
log('complete',{'runs':len(report['runs'])})
