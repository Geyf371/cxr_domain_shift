"""Frozen-prompt supplement. Test probabilities always come from the four original CSVs."""
from __future__ import annotations

import argparse
import html
import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import f1_score, roc_auc_score
from build_summary import CLASSES, DOMAINS, METHODS, check, write_csv, plt
from evaluate_predictions import (LABELS, PROBS, MASKS, checksum, load_predictions,
                                  manifest, masks)

HOME = Path(__file__).resolve().parent
REPO = HOME.parents[1]
OUT = HOME / 'results/supplement'
SINGLE, FIVE = METHODS.values()
SEED = 42
DRAWS = 1000
GRID = [k / 20 for k in range(1, 20)]


def read_val(root, method, tests):
    """Check formal identity, split, valid IDs, labels, masks and patient independence."""
    file = root / f'predictions_experiment_{method}_mimic_val_100pct_seed42.csv'
    val = pd.read_csv(file, dtype=str, keep_default_na=False)
    for key, value in dict(method=method, domain='mimic', split='val', seed='42',
                           budget='100pct', scope='experiment').items():
        check(set(val[key]) == {value}, f'Unexpected {key} in {file.name}')
    val = val.set_index('sample_id').sort_index()
    src = pd.read_csv(REPO / 'data/mimic_manifest.csv', dtype=str, keep_default_na=False)
    src = src.loc[src.split.eq('val')].copy()
    src['sample_id'] = src[['domain', 'patient_id', 'study_id', 'image_id']].agg('|'.join, axis=1)
    src = src.set_index('sample_id').sort_index()
    src = src.loc[masks(src).any(axis=1)]
    check(len(src) == 191 and src.index.is_unique and src.index.equals(val.index), 'Validation IDs differ')
    check(val.patient_id.equals(src.patient_id) and val.patient_id.is_unique, 'Validation patient mismatch')
    check(set(val.patient_id).isdisjoint(tests['mimic'].patient_id), 'Patient overlap between val and test')
    valid = masks(src).to_numpy()
    check(np.array_equal(valid, masks(val).to_numpy()), 'Validation masks differ')
    check(np.array_equal(src[LABELS].to_numpy(float)[valid], val[LABELS].to_numpy(float)[valid]),
          'Validation labels differ')
    val[MASKS] = masks(val)
    val[LABELS + PROBS] = val[LABELS + PROBS].apply(pd.to_numeric, errors='raise')
    probs = val[PROBS].to_numpy(float)
    check(np.isfinite(probs).all() and np.all((0 <= probs) & (probs <= 1)), 'Bad validation probability')
    return val, checksum(file)


def choose_thresholds(val, method):
    rows, grid = [], []
    for c in CLASSES:
        v = val.loc[val['mask_' + c]]
        truth, probs = v['label_' + c].to_numpy(int), v['prob_' + c].to_numpy(float)
        check(len(truth) > 0 and truth.sum() > 0, f'No validation positives for {c}')
        scores = [(float(f1_score(truth, probs >= t, zero_division=0)), t) for t in GRID]
        score, threshold = max(scores)
        rows.append(dict(method=method, class_name=c, threshold=threshold, val_f1=score,
                         val_valid=len(v), val_positive=int(truth.sum()), val_negative=int(len(v)-truth.sum()),
                         tied_optima=sum(s == score for s, _ in scores)))
        grid.extend(dict(method=method, class_name=c, threshold=t, val_f1=s,
                         selected=(t == threshold)) for s, t in scores)
    return rows, grid


def compare_f1(predictions, levels):
    rows = []
    for domain in DOMAINS:
        for method in METHODS.values():
            f = predictions[domain, method]
            group = []
            for c in CLASSES:
                v = f.loc[f['mask_'+c]]
                truth, prob = v['label_'+c].to_numpy(int), v['prob_'+c].to_numpy(float)
                t = levels[method, c]
                fixed = float(f1_score(truth, prob >= .5, zero_division=0))
                adapted = float(f1_score(truth, prob >= t, zero_division=0))
                group.append(dict(domain=domain, method=method, class_name=c, fixed_f1=fixed,
                                  adaptive_f1=adapted, delta_f1=adapted-fixed, valid=len(v),
                                  positive=int(truth.sum()), negative=int(len(v)-truth.sum()),
                                  threshold=t, predicted_positive=int((prob >= t).sum())))
            fixed, adaptive = [float(np.mean([row[k] for row in group])) for k in ('fixed_f1', 'adaptive_f1')]
            rows.append(dict(domain=domain, method=method, class_name='Macro', fixed_f1=fixed,
                             adaptive_f1=adaptive, delta_f1=adaptive-fixed, valid=len(f), positive=None,
                             negative=None, threshold=None, predicted_positive=None))
            rows.extend(group)
    baseline = pd.read_csv(HOME/'results/macro_summary.csv').set_index(['domain','method'])
    for r in rows:
        if r['class_name'] == 'Macro':
            check(abs(baseline.loc[(r['domain'],r['method']),'macro_f1']-r['fixed_f1']) < 1e-12,
                  'Fixed F1 did not match the official test table')
    return rows


def bootstrap(predictions, manifests):
    f1, f5 = (predictions['chexpert', m] for m in (SINGLE, FIVE))
    check(f1.index.equals(f5.index) and f1.patient_id.equals(f5.patient_id), 'Unpaired test data')
    check(f1.patient_id.is_unique and f1.patient_id.equals(manifests['chexpert'].loc[f1.index, 'patient_id']),
          'Sampling requires one aligned row per patient')
    truth, valid = f1[LABELS].to_numpy(int), f1[MASKS].to_numpy(bool)
    probs = [f[PROBS].to_numpy(float) for f in (f1, f5)]
    n = len(f1)
    check(n == 762, 'Unexpected CheXpert patient count')
    rng = np.random.default_rng(SEED)
    # One draw for both methods, all five classes and their missing-label masks.
    scores = np.full((DRAWS + 1, 2, len(CLASSES)), np.nan)
    audit = []
    for draw in range(DRAWS+1):
        idx = np.arange(n) if draw == 0 else rng.integers(0, n, size=n)
        invalid = []
        for j, disease in enumerate(CLASSES):
            keep = idx[valid[idx, j]]
            y = truth[keep, j]
            if y.sum() in (0,len(y)):
                invalid.append(disease)
                continue
            for k, p in enumerate(probs):
                scores[draw,k,j] = roc_auc_score(y, p[keep,j])
        if draw:
            # No partial-class mean and no replacement of rejected replicates.
            pair = scores[draw].mean(axis=1) if not invalid else (None,None)
            audit.append(dict(draw=draw, valid=not invalid, invalid_classes='|'.join(invalid),
                              single_auc=pair[0], five_auc=pair[1],
                              delta_auc=pair[1]-pair[0] if not invalid else None))
    write_csv(OUT/'bootstrap_draws.csv', audit)
    rows = []
    for scope, cols in [('macro_5', list(range(5))), ('macro_common_4', [1,2,3,4])]+[(c,[i]) for i,c in enumerate(CLASSES)]:
        selected = scores[:,:,cols].mean(axis=2)
        point = selected[0]
        delta = selected[1:,1] - selected[1:,0]
        ok = np.isfinite(delta)
        lo, hi = np.quantile(delta[ok], [.025,.975])
        rows.append(dict(scope=scope, single_auc=float(point[0]), five_auc=float(point[1]),
                         delta_auc=float(point[1]-point[0]), ci_low=float(lo), ci_high=float(hi),
                         n_valid=int(ok.sum()), n_invalid=int((~ok).sum()), n_attempted=DRAWS))
    check(rows[0]['n_valid'] == sum(r['valid'] for r in audit), 'Invalid draw mismatch')
    published = pd.read_csv(HOME/'results/macro_changes.csv').set_index('domain')
    check(abs(rows[0]['delta_auc']-published.at['chexpert','delta_macro_auc_five_minus_single']) < 1e-12,
          'Bootstrap point estimate differs from official change')
    return rows


def case_thresholds(levels, pred):
    folder = HOME/'private/cases'
    cases = pd.read_csv(folder/'case_review.csv', dtype=str)
    records, pages, recap = [], [], []
    for case in cases.to_dict('records'):
        sid, domain, focal = case['sample_id'], case['domain'], case['class_name']
        lines = []
        for c in CLASSES:
            row = pred[domain, SINGLE].loc[sid]
            observed = bool(row['mask_'+c])
            label = int(row['label_'+c]) if observed else None
            values = [c, str(label) if observed else '未知']
            revised = []
            for method in (SINGLE, FIVE):
                prob = float(pred[domain, method].at[sid,'prob_'+c])
                t = levels[method,c]
                old, new = int(prob >= .5), int(prob >= t)
                revised.append(new)
                def grade(d):
                    return str(d)+(' 正确' if d==label else ' 错误') if observed else '不评测'
                values.extend([f'{prob:.7f}',grade(old),f'{t:.2f}',grade(new)])
                records.append(dict(case_id=case['case_id'], domain=domain, class_name=c, label=label,
                                    valid=observed,method=method,probability=prob,fixed_threshold=.5,
                                    fixed_decision=old,adaptive_threshold=t,adaptive_decision=new,
                                    adaptive_correct=(new==label if observed else None)))
            if c == focal:
                check(label == int(case['label']) and (float(case['single_probability']) >= .5) != label
                      and (float(case['five_probability']) >= .5) == label, 'Changed case selection')
                recap.append(dict(case_id=case['case_id'], domain=domain, class_name=c,
                                  still_corrected=revised[0]!=label and revised[1]==label,
                                  single_correct=revised[0]==label, five_correct=revised[1]==label))
            lines.append(('<tr class="focus">' if c==focal else '<tr>')+
                         ''.join('<td>'+html.escape(x)+'</td>' for x in values)+'</tr>')
        check((folder/case['local_image']).is_file(), 'Missing case image')
        status = '仍为五模板纠错' if recap[-1]['still_corrected'] else '不再符合五模板纠错条件'
        pages.append(f"""<section><h2>{case['case_id']}　{DOMAINS[domain]}　{focal}　{case['view_position']} 位</h2>
        <p>原始病例按固定阈值 0.50 选取。换用验证集阈值后，焦点病种{status}。</p>
        <img src="{html.escape(case['local_image'])}" alt="组内原始胸片">
        <div><table><thead><tr><th rowspan="2">病种</th><th rowspan="2">标签</th><th colspan="4">单模板</th><th colspan="4">五模板</th></tr>
        <tr>{'<th>概率</th><th>固定判决</th><th>新阈值</th><th>新判决</th>'*2}</tr></thead>
        <tbody>{''.join(lines)}</tbody></table></div></section>""")
    check(len(recap)==5 and len(records)==50, 'Incomplete threshold review')
    write_csv(folder/'case_adaptive_probabilities.csv',records)
    (folder/'adaptive.html').write_text("""<!doctype html><html lang="zh-CN"><meta charset="utf-8">
    <title>五例固定与自适应阈值对照</title><style>body{font:16px/1.6 system-ui,sans-serif;max-width:1250px;margin:auto;padding:28px;color:#17384b;background:#eef3f5}
    section{padding:24px;border-radius:12px;background:white;margin:24px 0;break-inside:avoid}img{display:block;max-width:100%;max-height:520px;margin:16px auto}
    div{overflow:auto}table{border-collapse:collapse;width:100%;white-space:nowrap;font-size:14px}th,td{padding:7px;border-bottom:1px solid #dae5e8;text-align:center}
    .focus{background:#e0f1ee}th{background:#f2f7f9}</style><h1>五例提示纠错的阈值复核</h1>
    <p>仅供组内使用。单模板和五模板各用 MIMIC 验证集选出的五个阈值。浅绿色标示焦点病种。未知标签不参与判定。
    评判依据为数据集标注，原片供复核。<a href="index.html">查看原始固定阈值病例页</a></p>"""+
    ''.join(pages)+'</html>', encoding='utf-8')
    return recap


def plot_profiles():
    data = pd.read_csv(HOME/'results/class_summary.csv').set_index(['domain', 'method', 'class_name'])
    fig, axes = plt.subplots(1, 3, figsize=(13.5,5), sharey=True)
    y = np.arange(5)
    for i,(key,title) in enumerate([('auc','ROC-AUC'),('f1','F1 at 0.50'),('rate','Positive label rate')]):
        ax=axes[i]
        for k,(domain,method) in enumerate([('mimic',SINGLE),('mimic',FIVE),('chexpert',SINGLE),('chexpert',FIVE)]):
            if i==2 and k%2: continue
            sub=data.loc[[(domain,method,c) for c in CLASSES]]
            vals=(sub.positive_count/sub.valid_count if i==2 else sub[key]).to_numpy()
            at=y+((k-1.5)*.15 if i<2 else (k-1)*.12)
            ax.scatter(vals,at,c=['#265579','#C26032'][k//2],marker='o' if k%2==0 else '^',s=46,
                       label=DOMAINS[domain]+(' / single' if k%2==0 else ' / five'),zorder=3)
            if i==2:
                for xx,yy in zip(vals,at):ax.text(xx+.034,yy,f'{xx:.0%}',fontsize=8,va='center')
        ax.set_xlim(-.035,1.25 if i==2 else 1.035)
        ax.set_xticks([0,.25,.5,.75,1])
        ax.set_title(title,loc='left',fontsize=12,fontweight='bold',pad=13)
        ax.set_yticks(y,CLASSES)
        ax.grid(axis='x',alpha=.18)
        ax.spines[['top','right','left']].set_visible(False)
        ax.tick_params(axis='y',length=0)
        for b in [.5,1.5,2.5,3.5]:ax.axhline(b,color='#DDE5EB',lw=.65)
    axes[0].text(.5,-.15,'MIMIC: N/A',color='#265579',ha='center',va='center',fontsize=9)
    axes[0].set_ylim(4.55,-.55)
    fig.legend(*axes[0].get_legend_handles_labels(),loc='upper center',ncol=4,frameon=False,bbox_to_anchor=(.53,.94))
    fig.suptitle('Disease-level performance and label prevalence',fontsize=15,fontweight='bold',y=.995)
    fig.subplots_adjust(left=.14,bottom=.14,top=.76,right=.985,wspace=.14)
    fig.text(.02,.026,'Formal test predictions. Rates use observed labels only. MIMIC Atelectasis has no observed negatives. Rates are shared by both methods.',fontsize=9,color='#415568')
    for ext in ['png','svg']:fig.savefig(OUT/f'disease_profiles.{ext}',dpi=180)
    plt.close(fig)


def plot_bootstrap(rows):
    fig,ax=plt.subplots(figsize=(10,4.6))
    for y,row in enumerate(rows):
        ax.plot([row['ci_low'],row['ci_high']],[y,y],lw=2.4,color='#547D92')
        ax.scatter(row['delta_auc'],y,s=58,marker='D' if y<2 else 'o',color='#AD5225',zorder=3)
        ax.text(1.025,y,f"{row['delta_auc']:+.4f}   [{row['ci_low']:+.4f}, {row['ci_high']:+.4f}]",
                transform=ax.get_yaxis_transform(),ha='left',va='center',fontsize=9,fontfamily='monospace')
    ax.set_yticks(range(len(rows)),['Macro (5 classes)','Macro (common 4)']+CLASSES)
    ax.set_ylim(len(rows)-.5,-.6)
    ax.axvline(0,color='#738493',ls='--',lw=1)
    ax.axhline(1.5,color='#CDD8DF',lw=1)
    ax.spines[['top','right','left']].set_visible(False)
    ax.tick_params(axis='y',length=0)
    ax.set_xlabel('ROC-AUC difference (five minus single)')
    fig.subplots_adjust(left=.195,right=.69,top=.83,bottom=.2)
    fig.suptitle('CheXpert  |  Paired patient bootstrap, 95% percentile intervals',fontsize=14,fontweight='bold')
    fig.text(.02,.035,f"762 patients, seed 42. Five-class result: {rows[0]['n_valid']} valid of 1,000 draws. Other rows require both label states in the reported classes.",fontsize=9,color='#415568')
    for ext in ['png','svg']:fig.savefig(OUT/f'bootstrap_intervals.{ext}',dpi=180)
    plt.close(fig)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--val',type=Path,default=HOME/'private/val_work/outputs')
    parser.add_argument('--bootstrap-only',action='store_true')
    args=parser.parse_args()
    OUT.mkdir(parents=True,exist_ok=True)
    manifests={d:manifest(REPO/'data'/f'{d}_manifest.csv',d) for d in DOMAINS}
    pred,audits=load_predictions(HOME/'private/step1_inputs',REPO,manifests)
    summary=dict(seed=SEED,patient_sampling='CheXpert, paired, with replacement, 762 evaluable patients',
                 interval='percentile 2.5% / 97.5%, no redraw; all included classes must have positives and negatives',
                 thresholds_selected_on='MIMIC val only',target_tuning=False,formal_inputs=audits)
    summary['bootstrap']=bootstrap(pred,manifests)
    write_csv(OUT/'bootstrap_auc.csv',summary['bootstrap'])
    plot_bootstrap(summary['bootstrap'])
    plot_profiles()
    for row in summary['bootstrap'][:2]:
        print(f"{row['scope']}: delta AUC {row['delta_auc']:+.6f}, 95% CI [{row['ci_low']:+.6f}, {row['ci_high']:+.6f}], "
              f"{row['n_valid']} valid / {row['n_invalid']} invalid out of {DRAWS}")
    if args.bootstrap_only:return
    thresholds,grid,val_hashes=[],[],{}
    for method in METHODS.values():
        val,val_hashes[method]=read_val(args.val,method,manifests)
        choice,trace=choose_thresholds(val,method)
        thresholds.extend(choice)
        grid.extend(trace)
    levels={(r['method'],r['class_name']):r['threshold'] for r in thresholds}
    summary.update(thresholds=thresholds,val_sha256=val_hashes,grid=GRID,tie_break='highest threshold',
                   test_f1=compare_f1(pred,levels))
    for name,rows in [('thresholds',thresholds),('validation_grid',grid),('test_f1',summary['test_f1'])]:
        write_csv(OUT/f'{name}.csv',rows)
    cases=case_thresholds(levels,pred)
    summary['case_summary']={
        'total':len(cases), 'still_corrected':sum(x['still_corrected'] for x in cases),
        'both_correct':sum(x['single_correct'] and x['five_correct'] for x in cases),
        'both_wrong':sum(not x['single_correct'] and not x['five_correct'] for x in cases),
        'regressed':sum(x['single_correct'] and not x['five_correct'] for x in cases)}
    check(sum(v for k,v in summary['case_summary'].items() if k!='total')==len(cases),'Invalid case partition')
    (OUT/'summary.json').write_text(json.dumps(summary,ensure_ascii=False,indent=2,allow_nan=False)+'\n')
    print('MIMIC validation: 191 patients, 19 thresholds per class, ties resolved toward larger threshold.')
    for method in METHODS.values():
        print(method, 'thresholds', [levels[method,c] for c in CLASSES])
    for row in summary['test_f1']:
        if row['class_name']=='Macro':
            print(f"{row['domain']:9} {row['method']:21} Macro F1  fixed={row['fixed_f1']:.6f}  adaptive={row['adaptive_f1']:.6f}")
    print(f"Fixed-threshold corrections retained after adaptation: {sum(x['still_corrected'] for x in cases)} / {len(cases)}")


if __name__ == '__main__':
    main()
