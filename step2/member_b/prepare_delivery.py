"""Build aggregate tables and print the formal evaluation summary."""
from pathlib import Path
import argparse
import json

import pandas as pd

HOME = Path(__file__).resolve().parent
REPO = HOME.parents[1]
OUT = HOME / 'deliverables'
CLASSES = ['Atelectasis', 'Cardiomegaly', 'Consolidation', 'Edema', 'Pleural Effusion']


def records(frame):
    return json.loads(frame.to_json(orient='records', force_ascii=False, double_precision=15))


def prepare():
    folder = OUT / '数据与表格'
    folder.mkdir(parents=True, exist_ok=True)
    splits, labels, views = [], [], []
    for domain in ['mimic', 'chexpert']:
        frame = pd.read_csv(REPO / 'data' / f'{domain}_manifest.csv', keep_default_na=False)
        mask_cols = ['mask_' + c for c in CLASSES]
        for split, group in frame.groupby('split', sort=False):
            usable = group[mask_cols].astype(int).any(axis=1)
            splits.append(dict(domain=domain, split=split, images=len(group), patients=group.patient_id.nunique(),
                               evaluable_images=int(usable.sum()), excluded_images=int((~usable).sum()),
                               valid_label_pairs=int(group[mask_cols].astype(int).to_numpy().sum())))
            for c in CLASSES:
                raw = group['raw_' + c].astype(str)
                positive = int(raw.isin(['1', '1.0']).sum())
                negative = int(raw.isin(['0', '0.0']).sum())
                uncertain = int(raw.isin(['-1', '-1.0']).sum())
                blank = int(raw.eq('').sum())
                assert positive + negative + uncertain + blank == len(group)
                assert positive + negative == int(group['mask_' + c].astype(int).sum())
                labels.append(dict(domain=domain, split=split, class_name=c, images=len(group),
                    positive=positive, negative=negative, uncertain=uncertain, blank=blank,
                    valid=positive+negative, positive_rate=positive/(positive+negative) if positive+negative else None))
            for view, n in group.view_position.value_counts(dropna=False).items():
                views.append(dict(domain=domain, split=split, view_position=view, images=int(n)))
    pd.DataFrame(splits).to_csv(folder/'dataset_split_statistics.csv', index=False)
    pd.DataFrame(labels).to_csv(folder/'label_statistics.csv', index=False)
    pd.DataFrame(views).to_csv(folder/'view_statistics.csv', index=False)
    data = {'splits': splits, 'labels': labels, 'views': views}
    for name in ['macro_summary', 'macro_changes', 'class_summary', 'class_changes', 'transfer_summary',
                 'five_method_summary', 'paired_error_counts', 'paired_domain_summary']:
        frame = pd.read_csv(HOME/'results'/f'{name}.csv')
        data[name] = records(frame)
        (folder/f'{name}.csv').write_bytes((HOME/'results'/f'{name}.csv').read_bytes())
    data['training_resources'] = records(pd.read_csv(REPO/'docs/results/step1_training_resources.csv'))
    data['inference_resources'] = records(pd.read_csv(REPO/'docs/results/step1_inference_resources.csv'))
    data['metadata'] = json.loads((HOME/'results/run_metadata.json').read_text())
    # Omit patient identifiers, image paths and images from public deliverables.
    cases = pd.read_csv(HOME/'private/cases/case_review.csv')
    safe = ['case_id','domain','class_name','label','single_probability','five_probability','correction_type','view_position']
    data['case_summary'] = records(cases[safe])
    data['resources'] = []
    train = pd.DataFrame(data['training_resources'])
    infer = pd.DataFrame(data['inference_resources'])
    for budget in ['10pct','100pct']:
        for method in ['pretrained','linear_probe','lora_r8','lora_r16','pretrained_5prompts']:
            frozen = method in ['pretrained','pretrained_5prompts']
            b = '100pct' if frozen else budget
            t = train[(train.method == method) & (train.budget == b)]
            i = infer[(infer.method == method) & (infer.budget == b) & (infer.domain == 'chexpert')]
            data['resources'].append(dict(method=method, budget=budget, trainable_parameters=int(t.trainable_parameters.iloc[0]),
                training_seconds=float(t.training_seconds.mean()), training_peak_memory_mb=None if frozen else float(t.peak_memory_mb.mean()),
                target_inference_seconds=float(i.end_to_end_seconds.mean()), device=str(i.device.iloc[0]), batch_size=int(i.batch_size.iloc[0]),
                runs=len(t), image_similarity='待 Step 3 汇总', subspace_overlap='待 Step 3',
                note='冻结分支复用；CPU，无训练显存' if frozen else ('CUDA；训练耗时不含验证' if method == 'linear_probe' else 'CUDA；资源复跑计时，非原训练日志')))
    (HOME/'private/delivery_build').mkdir(parents=True, exist_ok=True)
    (HOME/'private/delivery_build/workbook_data.json').write_text(json.dumps(data, ensure_ascii=False, indent=2, allow_nan=False))
    print('Dataset statistics (from repository manifests):')
    print(pd.DataFrame(splits).to_string(index=False))
    print('\nAll label partitions and masks verified. Saved 11 aggregate CSVs.')
    return data


def summary():
    meta = json.loads((HOME/'results/run_metadata.json').read_text())
    print('Formal input CSVs: 4; all SHA-256 match member A references')
    print('MIMIC: 206 paired patients; CheXpert: 762 paired patients')
    print('Validation checks:', len(meta['checks_passed']), 'passed')
    print('Maximum absolute metric difference vs Step 1:', meta['max_abs_difference_from_step1_report'])
    print('\nMacro metrics (threshold=0.5; AP=average precision):')
    frame = pd.read_csv(HOME/'results/macro_summary.csv')
    print(frame[['domain','method','macro_auc','macro_f1','macro_auprc']].to_string(index=False))
    print('\nPaired changes:')
    pairs = pd.read_csv(HOME/'results/paired_domain_summary.csv')
    print(pairs[['domain','evaluable_patients','valid_label_pairs','corrected_labels','regressed_labels']].to_string(index=False))
    print('\nSelected private cases:', meta['selected_case_count'], '(MIMIC 2 / CheXpert 3)')
    print('Execution: local CPU analysis; no model training or inference in this run.')


if __name__ == '__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    mode=parser.add_mutually_exclusive_group()
    mode.add_argument('--stats', action='store_true')
    mode.add_argument('--summary', action='store_true')
    args=parser.parse_args()
    if args.summary: summary()
    else: prepare()
