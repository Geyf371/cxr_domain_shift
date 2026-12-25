"""Five held-out CheXpert failures under the five-prompt rule. Local images only."""
from __future__ import annotations
import argparse
from pathlib import Path
import json
import shutil
import html
import pandas as pd
from PIL import Image
from build_summary import CLASSES, DOMAINS, write_csv, check
from evaluate_predictions import checksum, load_predictions, manifest

HERE=Path(__file__).resolve().parent
REPO=HERE.parents[1]
CASES=HERE/'private/cases'
S=HERE/'results/supplement'

def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--resources',type=Path,default=REPO.parent/'step0交接资源')
    args=parser.parse_args()
    tests={d:manifest(REPO/'data'/f'{d}_manifest.csv',d) for d in DOMAINS}
    pred,_=load_predictions(HERE/'private/step1_inputs',REPO,tests)
    a,b=pred['chexpert','pretrained'],pred['chexpert','pretrained_5prompts']
    chosen=set(pd.read_csv(CASES/'case_review.csv',dtype=str).sample_id)
    levels={(x['method'],x['class_name']):x['threshold'] for x in json.loads((S/'summary.json').read_text())['thresholds']}
    rows,checked,sections=[],[],[]
    aggregate=pd.read_csv(HERE/'results/paired_error_counts.csv')
    aggregate=aggregate[aggregate.domain=='chexpert'].set_index('class_name')
    for n,c in enumerate(CLASSES,1):
        prob='prob_'+c
        y=a['label_'+c].astype(int)
        flip=a['mask_'+c] & (a[prob].ge(.5)==y) & (b[prob].ge(.5)!=y)
        check(int(flip.sum())==int(aggregate.at[c,'single_correct_five_wrong']), 'Regression count mismatch')
        pool=[sid for sid in a.index[flip] if sid not in chosen]
        check(bool(pool),'No distinct candidate for '+c)
        sid=min(pool,key=lambda x:(-min(abs(float(a.at[x,prob])-.5),abs(float(b.at[x,prob])-.5)),x))
        chosen.add(sid)
        code=f'R{n:02d}'
        source=tests['chexpert'].loc[sid]
        rel=source.image_path.replace('\\','/').split('/train/',1)[1]
        image=args.resources/'chexpert/train'/rel
        local=CASES/'images'/(code+image.suffix.lower())
        with Image.open(image) as im:im.verify()
        shutil.copyfile(image,local)
        check(checksum(image)==checksum(local),'Image mismatch')
        info={'case_id':code,'domain':'chexpert','class_name':c,'true_label':int(y.at[sid]),'view':source.view_position,
              'single_probability':float(a.at[sid,prob]),'five_probability':float(b.at[sid,prob]),
              'regression_count':int(flip.sum()),'valid_count':int(aggregate.at[c,'valid_labels'])}
        checked.append(dict(**info,sample_id=sid,image_sha256=checksum(local),local_image=str(local.relative_to(CASES))))
        lines=[]
        for disease in CLASSES:
            active=bool(a.at[sid,'mask_'+disease])
            label=int(a.at[sid,'label_'+disease]) if active else None
            raw=source['raw_'+disease]
            display=str(label) if active else '不确定' if str(raw) in ['-1','-1.0'] else '缺失'
            values=[disease,display,int(active)]
            for method,frame in [('pretrained',a),('pretrained_5prompts',b)]:
                p=float(frame.at[sid,'prob_'+disease])
                t=levels[method,disease]
                fixed,adapted=int(p>=.5),int(p>=t)
                def status(v):
                    return str(v)+(' 对' if v==label else ' 错') if active else '不评测'
                values.extend([f'{p:.8f}',status(fixed),f'{t:.2f}',status(adapted)])
                rows.append(dict(case_id=code,class_name=disease,focal=(c==disease),method=method,raw_label=raw,
                                 mask=int(active),probability=p,fixed_threshold=.5,fixed=fixed,adaptive_threshold=t,
                                 adaptive=adapted,view=source.view_position))
            lines.append(('<tr class="focus">' if c==disease else '<tr>')+''.join('<td>'+html.escape(str(v))+'</td>' for v in values)+'</tr>')
        desc='漏判阳性' if info['true_label'] else '误报阳性'
        sections.append(f"""<section><h2>{code}　{c}　{source.view_position} 位</h2>
          <p>依据数据集有效标注，单模板判对，五模板{desc}。该病种共 {info['valid_count']} 个有效标签，其中 {info['regression_count']} 个由对变错。</p>
          <img src="{local.relative_to(CASES)}" alt="{code} 组内胸片">
          <div><table><thead><tr><th rowspan="2">病种</th><th rowspan="2">标签</th><th rowspan="2">有效</th>
          <th colspan="4">单模板</th><th colspan="4">五模板</th></tr>
          <tr>{'<th>概率</th><th>0.50 判决</th><th>新阈值</th><th>新判决</th>'*2}</tr></thead>
          <tbody>{''.join(lines)}</tbody></table></div></section>""")
    check(len(chosen)==10 and len(rows)==50,'Overlapping examples')
    write_csv(CASES/'regression_index.csv',checked)
    write_csv(CASES/'regression_probabilities.csv',rows)
    (CASES/'regressions.html').write_text("""<!doctype html><html lang="zh-CN"><meta charset="utf-8">
    <title>CheXpert 五例反向变化</title><style>body{font:16px/1.6 system-ui,sans-serif;max-width:1200px;margin:auto;padding:28px;color:#17384b;background:#f4f2ef}
    section{padding:24px;border-radius:12px;background:white;margin:24px 0;break-inside:avoid}img{display:block;max-width:100%;max-height:450px;margin:16px auto}
    div{overflow:auto}table{border-collapse:collapse;width:100%;white-space:nowrap;font-size:14px}th,td{padding:7px;border-bottom:1px solid #ddd;text-align:center}
    .focus{background:#fce7d5}th{background:#f4f5f5}</style><a href="adaptive.html">查看原五例纠错的阈值复核</a>
    <h1>CheXpert 的五例反向变化</h1>
    <p>只供组内复核。在 208 个由对变错的标签中，每病种选择一位不同患者，排除之前入选的病例。先按两个概率距 0.5 的较小距离降序，再按样本编号打破并列。病例不用于估计总体发生率。</p>
    <p>缺失和不确定标签不参加评测。体位取自清单，原图用于核对，未对设备或病灶作临床判读。</p>"""+''.join(sections)+'</html>')
    errors=int(aggregate.single_correct_five_wrong.sum())
    missed=sum(x['true_label']==1 for x in checked)
    print(f"CheXpert: {errors} regressions across {len(aggregate)} classes.")
    print(f"Verified {len(checked)} additional patients and {len(checked)} images. {len(rows)} probability rows held locally.")
    print(f"Selected regressions: {len(checked)-missed} false positives, {missed} false negatives.")
    print(f"Views: AP={sum(x['view']=='AP' for x in checked)}, PA={sum(x['view']=='PA' for x in checked)}.")

if __name__=='__main__':main()
