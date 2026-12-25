"""Audit six CPU replays, the formal test CSVs and the supplementary analyses."""
from pathlib import Path
import csv
import hashlib
import json
import math

B=Path(__file__).resolve().parent
R=B/'results/supplement'
CACHE=B/'private/val_work/outputs'

def read(path):
    return json.loads(path.read_text(encoding='utf8'))

def check(ok, message):
    if not ok: raise RuntimeError(message)

def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()

def main():
    audit=read(CACHE/'replay_audit.json')
    summary=read(R/'summary.json')
    drift=read(R/'drift/summary.json')
    check(audit['status']=='passed' and len(audit['runs'])==6, 'Incomplete replay')
    check(sha(B/'reproduce_frozen.py')==audit['script_sha256'], 'Replay script changed')
    check(drift['status']=='validated' and sha(B/'frozen_drift.py')==drift['script_sha256'], 'Feature analysis mismatch')
    print('Frozen MedCLIP replay | CPU | batch 4 | seed 42 | clinical_v1')
    print('Split         Prompt   Inputs  Patients  Labels  Seconds   Max |dp|   Changed@0.5')
    tests,compared,changed,masked,peak=0,0,0,0,0.
    official={a['filename']:a['sha256'] for a in summary['formal_inputs']}
    for run in audit['runs'].values():
        for file,digest in run['output_sha256'].items():
            check(sha(CACHE/file)==digest, 'Modified replay output: '+file)
        method=run['method']
        split=run['domain']+'_'+run['split']
        name='single' if method=='pretrained' else 'five'
        if run['split']=='test':
            ref=run['reference_check']
            f=ref['reference']
            check(sha(B/'private/step1_inputs/frozen_prompts'/f)==official[f]==ref['reference_sha256'], 'Wrong reference')
            err=ref['max_abs_probability_difference']
            check(err<=1e-5, 'Replay error exceeds tolerance')
            tests+=1
            peak=max(peak,err)
            compared+=ref['compared_values']
            changed+=ref['threshold_disagreements']
            masked+=ref['valid_threshold_disagreements']
            tail=f"{err:8.2e}   {ref['threshold_disagreements']}"
        else:
            key=next(k for k in run['output_sha256'] if k.startswith('predictions_'))
            check(run['output_sha256'][key]==summary['val_sha256'][method], 'Wrong validation file')
            tail='      NA   NA'
        print(f"{split:14}{name:9}{run['input_count']:5}  {run['rows']:8}  {run['valid_labels']:6}  {run['elapsed_seconds']:7.2f}   {tail}")
    check(tests==4 and compared==9680, 'Unexpected test size')
    check(len(audit['feature_checks'])==3 and all(c['within_tolerance'] for c in audit['feature_checks'].values()), 'Frozen control failed')
    print(f'Formal test probability comparisons: {compared}, max |dp|={peak:.3g}.')
    print(f'All decision changes: {changed}. Changes among valid labels: {masked}.')
    check(len(summary['thresholds'])==10 and not summary['target_tuning'], 'Threshold protocol')
    check(all(row['threshold']==.45 and row['tied_optima']==9 for row in summary['thresholds']), 'Unexpected threshold optima')
    individual=[x for x in summary['test_f1'] if x['class_name']!='Macro']
    check(len(individual)==20, 'Missing test cells')
    for row in individual:
        check(row['predicted_positive']==row['valid'], 'Not all positive')
        check(math.isclose(row['adaptive_f1'],2*row['positive']/(row['valid']+row['positive'])), 'Check F1 against all-positive baseline')
    with (R/'bootstrap_draws.csv').open() as handle:
        draws=list(csv.DictReader(handle))
    invalid=[d for d in draws if d['valid']=='False']
    check(len(draws)==1000 and len(invalid)==71 and all(d['invalid_classes']=='Atelectasis' for d in invalid),'Bootstrap exclusion mismatch')
    check(summary['case_summary']==dict(total=5,still_corrected=0,both_correct=3,both_wrong=2,regressed=0), 'Case review mismatch')
    check(len(drift['svd'])==12 and len(drift['same_image'])==6, 'Missing feature cells')
    print('Verified: 30 replay artifacts, 4 official inputs, 1,000 paired draws, 5 cases.')
    print('Adaptive F1 equals the all-positive baseline in all 20 disease comparisons.')
    result=dict(replays=6,test_comparisons=compared,max_abs_prob_diff=peak,decision_changes=changed,
                valid_decision_changes=masked,all_positive_cells=len(individual),invalid_draws=len(invalid),
                scripts={s:sha(B/s) for s in ['supplement.py','reproduce_frozen.py','frozen_drift.py','audit_supplement.py']})
    (R/'verification.json').write_text(json.dumps(result,indent=2)+'\n')

if __name__=='__main__':main()
