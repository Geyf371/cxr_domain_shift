import fs from 'node:fs/promises';
import path from 'node:path';
import { fileURLToPath } from 'node:url';
import { FileBlob, Workbook, SpreadsheetFile } from '@oai/artifact-tool';

// Public aggregate export is the only supported output mode.
if(process.argv.slice(2).some(arg=>arg!=='--public'))throw new Error('Usage: node build_delivery_workbook.mjs [--public]');
const home=path.dirname(fileURLToPath(import.meta.url));
const work=path.join(home,'private/delivery_build');
const supplements=path.join(home,'results/supplement');
const readJson=async p=>JSON.parse(await fs.readFile(p,'utf8'));
const [data,extra,drift,distancesCsv]=await Promise.all([
 readJson(path.join(work,'workbook_data.json')),
 readJson(path.join(supplements,'summary.json')),
 readJson(path.join(supplements,'drift/summary.json')),
 fs.readFile(path.join(supplements,'drift/class_distances.csv'),'utf8')
]);
// This file uses fixed class names, no free text. Reject changes in CSV dialect.
const [keys,...records]=distancesCsv.replace(/^\uFEFF/,'').trimEnd().split(/\r?\n/).map(line=>line.split(','));
const distances=records.map(row=>{
 if(row.length!==keys.length || row.some(c=>c.includes('"')))throw new Error('Unexpected class-distance CSV layout');
 return Object.fromEntries(keys.map((key,i)=>[key,i<6?row[i]:['','NA'].includes(row[i])?null:Number(row[i])]));
});
for(const [rows,count] of [[extra.bootstrap,7],[extra.thresholds,10],[extra.test_f1,24],
 [drift.same_image,6],[drift.svd,12],[drift.domain_gaps,36],[drift.text,15],[distances,180],[drift.cohorts,2],[drift.feature_checks,4]]){
 if(rows?.length!==count)throw new Error('Incomplete supplement input, expected '+count+' rows');
}
if(extra.seed!==42||extra.grid.length!==19||extra.target_tuning!==false||drift.status!=='validated'||drift.seed!==42||drift.frozen_tolerance!==1e-5)throw new Error('Check experimental protocol');
// The public workbook only uses aggregate outcomes. When rebuilding from the
// original local input, both adaptive methods always predict positive. Thus
// their shared correctness counts follow directly from the label counts.
if(!extra.thresholds.every(r=>r.threshold===.45)||!extra.test_f1.every(r=>r.class_name==='Macro'||r.valid===r.predicted_positive))
 throw new Error('Update interpretation of adaptive decisions');
function aggregateReview(){
 if(extra.case_summary && !Array.isArray(extra.case_summary))return extra.case_summary;
 if(!Array.isArray(data.case_summary)||!data.case_summary.every(r=>r.label===0||r.label===1))
  throw new Error('Need aggregate counts for the threshold review');
 const total=data.case_summary.length;
 const both_correct=data.case_summary.filter(r=>r.label===1).length;
 return {total,both_correct,both_wrong:total-both_correct,still_corrected:0,regressed:0};
}
const review=aggregateReview();
const outcomes=[review.both_correct,review.both_wrong,review.still_corrected,review.regressed];
if(!outcomes.every(n=>Number.isInteger(n)&&n>=0)||outcomes.reduce((a,b)=>a+b,0)!==review.total||
 review.total!==5||review.still_corrected!==0||review.regressed!==0)throw new Error('Check aggregate review counts');
const ONE='pretrained',FIVE='pretrained_5prompts',TARGET='chexpert',SOURCE='mimic';
const frozen=method=>method===ONE||method===FIVE;
const signed='+0.0000;-0.0000;0.0000',fine='0.000000',integer='#,##0';
function indexOf(rows,query){
 const hits=rows.flatMap((row,i)=>Object.entries(query).every(([k,v])=>row[k]===v)?[i]:[]);
 if(hits.length!==1)throw new Error('Expected one record for '+JSON.stringify(query));
 return hits[0];
}
for(const x of drift.feature_checks){
 const n=data.splits[indexOf(data.splits,{domain:x.domain,split:'test'})].evaluable_images;
 if(x.n!==n||x.max_abs_prob_diff_vs_official>drift.frozen_tolerance)throw new Error('Review local test replay');
}
for(const x of extra.test_f1){
 if(x.class_name==='Macro')continue;
 const c=data.class_summary[indexOf(data.class_summary,{domain:x.domain,method:x.method,class_name:x.class_name})];
 if(c.valid_count!==x.valid||c.positive_count!==x.positive||c.negative_count!==x.negative)throw new Error('Changed masking');
}
const ref=(sheet,col,row)=>`='${sheet}'!${col}${row}`;
const officialRow=(domain,method,class_name)=>class_name==='Macro'?
 8+indexOf(data.macro_summary,{domain,method}):8+indexOf(data.class_summary,{domain,method,class_name});
const metricRef=(domain,method,c,metric)=>ref(c==='Macro'?'提示对比':'逐病种',
 c==='Macro'?(metric==='auc'?'D':'E'):(metric==='auc'?'E':'F'),officialRow(domain,method,c));
const out=path.join(home,'deliverables/数据与表格');
const previews=path.join(work,'workbook_previews');
await fs.mkdir(previews,{recursive:true});
const wb=Workbook.create({defaultFont:'Helvetica Neue'});
wb.calculationSettings={...wb.calculationSettings,mode:'autoNoTable'};
const manifest=[];
const primary='#233B50';
const methods={pretrained:'原始单模板',pretrained_5prompts:'原始五模板',linear_probe:'线性探针',lora_r8:'LoRA-r8',lora_r16:'LoRA-r16'};
const domain=d=>d==='mimic'?'MIMIC':'CheXpert';
const col=n=>{let s='';while(n){s=String.fromCharCode(65+(n-1)%26)+s;n=Math.floor((n-1)/26);}return s;};
function sheet(name,title,lastCol,lastRow,widths){
 const s=wb.worksheets.add(name);s.showGridLines=false;
 s.printLayout={...s.printLayout,orientation:'landscape',fitToPage:true,fitToWidth:1,fitToHeight:0,margins:{left:0.25,right:0.25,top:0.25,bottom:0.25,header:0.1,footer:0.1}};
 const all=s.getRange(`A1:${lastCol}${lastRow}`);
 all.format.font={name:'Helvetica Neue',size:10,color:'#263645'};
 all.format.verticalAlignment='center';all.format.rowHeight=14;
 s.getRange(`B2:${lastCol}2`).format.borders={bottom:{style:'thin',color:'#CCD8E1'}};
 s.getRange('B2').values=[[title]];s.getRange('B2').format.font={name:'Helvetica Neue',size:14,bold:true,color:primary};
 s.getRange('B2').format.rowHeight=25;s.getRange('B3').values=[[name]];
 s.getRange('B3').format.font.color='#6B7985';
 s.getRange(`A1:A${lastRow}`).format.columnWidth=2.83203125;
 for(let i=0;i<widths.length;i++)s.getRange(`${col(i+2)}1:${col(i+2)}${lastRow}`).format.columnWidth=widths[i];
 manifest.push({name,lastCol,lastRow,headers:[]});return s;
}
function section(s,row,text,end){s.getRange(`B${row}`).values=[[text]];s.getRange(`B${row}:${end}${row}`).format.fill='#E5EDF2';s.getRange(`B${row}`).format.font.bold=true;s.getRange(`B${row}`).format.rowHeight=21;s.getRange(`A${row}`).values=[['x']];s.getRange(`A${row}`).format.font.color='#CBD3D9';}
function note(s,row,text){s.getRange(`B${row}`).values=[[text]];s.getRange(`B${row}`).format.font.italic=true;s.getRange(`B${row}`).format.font.color='#5D7180';s.getRange(`B${row}`).format.rowHeight=20;}
function table(s,row,headers,rows,numericStart=1,format='0.0000'){
 const end=col(headers.length+1),last=row+rows.length;
 s.getRange(`B${row}`).write([headers,...rows]);
 const h=s.getRange(`B${row}:${end}${row}`);h.format.fill='#F2F2F2';h.format.font.bold=true;h.format.horizontalAlignment='center';h.format.wrapText=true;h.format.rowHeight=30;
 if(rows.length && numericStart<headers.length){const r=s.getRange(`${col(numericStart+2)}${row+1}:${end}${last}`);r.format.horizontalAlignment='right';r.format.numberFormat=format;}
 for(let r=row+1;r<=last;r++){s.getRange(`B${r}:${end}${r}`).format.rowHeight=14;if((r-row)%2===0)s.getRange(`B${r}:${end}${r}`).format.fill='#F8FAFB';}
 manifest.find(x=>x.name===s.name).headers.push(`B${row}:${end}${row}`);
 return last;
}
const a=sheet('提示对比','B 实验结果 | 单模板与五模板','J',51,[19,23,13,13,13,13,13,14,14]);
note(a,5,'主分析中 F1 阈值为 0.5，AP 为 average precision。MIMIC 有 206 名有效患者，CheXpert 有 762 名。');
table(a,7,['数据域','提示方法','ROC-AUC','F1','AP','AUC 类别数'],data.macro_summary.map(r=>[domain(r.domain),methods[r.method],r.macro_auc,r.macro_f1,r.macro_auprc,r.macro_auc_valid_classes]),2);
a.getRange('G8:G11').format.numberFormat='0';
section(a,14,'五模板减单模板','G');
table(a,15,['数据域','比较方向','Δ ROC-AUC','Δ F1','Δ AP'],[['MIMIC','五模板 − 单模板','=D9-D8','=E9-E8','=F9-F8'],['CheXpert','五模板 − 单模板','=D11-D10','=E11-E10','=F11-F10']],2,'+0.0000;-0.0000;0.0000');
note(a,19,'目标域 AUC、F1 上升，AP 略降。源域三项指标均下降。');
section(a,22,'迁移下降量 | 源域减目标域，保留正负号','J');
table(a,23,['方法','指标','类别口径','源域类别','目标类别','源域值','目标域值','源 − 目标'],data.transfer_summary.map((r,i)=>[methods[r.method],r.metric==='macro_auprc'?'AP':r.metric.replace('macro_','').toUpperCase(),r.class_scope==='official_available_classes'?'各域可用类别':'共同四类',r.source_valid_classes,r.target_valid_classes,r.source,r.target,`=G${24+i}-H${24+i}`]),3);
a.getRange('E24:F31').format.numberFormat='0';a.getRange('I24:I31').format.numberFormat='+0.0000;-0.0000;0.0000';
note(a,34,'MIMIC 肺不张无阴性标签，无法计算 AUC。官方宏 AUC 在源域取 4 类，在目标域取 5 类。');
note(a,36,'共同四类 AUC 排除肺不张，可用于相同类别口径的迁移对照。');

const b=sheet('分类总表','五方法分类总表 | 两种源域标注预算','K',33,[19,12,15,10,13,13,13,13,13,13]);
note(b,5,'训练方法报告三个种子的均值和样本标准差。冻结分支复用一次推理结果。');
table(b,7,['方法','源域预算','测试域','运行数','AUC 均值','AUC 标准差','F1 均值','F1 标准差','AP 均值','AP 标准差'],data.five_method_summary.map(r=>[methods[r.method],r.display_budget==='10pct'?'10%':'100%',domain(r.domain),r.independent_runs,r.macro_auc_mean,r.macro_auc_std??'n.a.',r.macro_f1_mean,r.macro_f1_std??'n.a.',r.macro_auprc_mean,r.macro_auprc_std??'n.a.']),3);
b.getRange('E8:E27').format.numberFormat='0';b.freezePanes.freezeRows(7);b.freezePanes.freezeColumns(4);
note(b,30,'冻结方法没有多种子训练，标准差不适用。两种预算下重复列出的结果来自同一组预测。');
note(b,32,'分类结果来自 Step 1 正式汇总。B 已用单模板与五模板的四份测试预测独立重算。');

const c=sheet('逐病种','B 逐病种分类结果 | 固定阈值 0.5','J',32,[15,20,23,13,13,13,12,12,12]);
note(c,5,'仅 mask=1 的标签参与。缺少正类或负类时，单病种 AUC 记作「n.a.」。');
table(c,7,['测试域','提示方法','病种','ROC-AUC','F1','AP','有效标签','阳性数','阴性数'],data.class_summary.map(r=>[domain(r.domain),methods[r.method],r.class_name,r.auc??'n.a.',r.f1,r.auprc,r.valid_count,r.positive_count,r.negative_count]),3);
c.getRange('H8:J27').format.numberFormat='#,##0';c.freezePanes.freezeRows(7);c.freezePanes.freezeColumns(4);
note(c,30,'肺不张在 MIMIC 有 61 个阳性、0 个阴性，在 CheXpert 有 161 个阳性、3 个阴性。类别极不平衡。');

const d=sheet('数据统计','数据统计 | 清单、有效标签与拍摄体位','K',58,[15,13,23,13,13,13,13,13,13,14]);
note(d,5,'原始 0 / 1 有效，−1 与空白分别统计，均不参与指标。阳性率分母为有效标签数。');
section(d,7,'数据集划分','I');
table(d,8,['数据域','划分','图片数','患者数','有效样本','排除样本','有效标签对','有效样本占比'],data.splits.map((r,i)=>[domain(r.domain),r.split,r.images,r.patients,r.evaluable_images,`=D${9+i}-F${9+i}`,r.valid_label_pairs,`=IFERROR(F${9+i}/D${9+i},"n.a.")`]),2,'#,##0');
d.getRange('I9:I12').format.numberFormat='0.0%';
section(d,15,'各病种标签分布','K');
table(d,16,['数据域','划分','病种','图片数','阳性','阴性','不确定 −1','空白','有效标签','阳性率'],data.labels.map((r,i)=>[domain(r.domain),r.split,r.class_name,r.images,r.positive,r.negative,r.uncertain,r.blank,`=F${17+i}+G${17+i}`,`=IFERROR(F${17+i}/J${17+i},"n.a.")`]),3,'#,##0');
d.getRange('K17:K36').format.numberFormat='0.0%';
section(d,39,'拍摄体位统计','E');
table(d,40,['数据域','划分','体位','图片数'],data.views.map(r=>[domain(r.domain),r.split,r.view_position,r.images]),3,'#,##0');
section(d,51,'测试集共病情况 | 仅统计有效图像上的已知阳性病种','K');
table(d,52,['测试域','有效患者','未观察到阳性','单病种阳性','多病种阳性','共病占比'],drift.cohorts.map((x,i)=>{
 const r=53+i,split=9+indexOf(data.splits,{domain:x.domain,split:'test'});
 return [domain(x.domain),'=F'+split,x.no_observed_positive_n,`=C${r}-D${r}-F${r}`,x.multiple_positive_n,`=F${r}/C${r}`];
}),1,integer);
d.getRange('G53:G54').format.numberFormat='0.0%';
note(d,56,'共病指至少两个病种有阳性标签。未观察到阳性包括部分标签未知的患者，不能据此认定没有疾病。');
d.freezePanes.freezeRows(8);d.freezePanes.freezeColumns(3);

const e=sheet('配对纠错','单模板到五模板 | 分域判决与纠错汇总','J',51,[15,24,15,15,15,15,15,17,18]);
note(e,5,'两种方法在同域按样本配对。每个有效标签计一次，同一患者的不同病种可能同时出现纠错和变错。');
table(e,7,['测试域','有效患者','有效标签对','纠错标签','变错标签','净纠错'],data.paired_domain_summary.map((r,i)=>[domain(r.domain),r.evaluable_patients,r.valid_label_pairs,r.corrected_labels,r.regressed_labels,`=E${8+i}-F${8+i}`]),1,'#,##0');
section(e,12,'逐病种四类配对结果','I');
table(e,13,['测试域','病种','有效标签','始终正确','纠错','变错','始终错误','分区核对'],data.paired_error_counts.map((r,i)=>[domain(r.domain),r.class_name,r.valid_labels,r.both_correct,r.single_wrong_five_correct,r.single_correct_five_wrong,r.both_wrong,`=SUM(E${14+i}:H${14+i})-D${14+i}`]),2,'#,##0');
note(e,25,'分区核对 = 四类计数合计 − 有效标签，全部为 0。目标域净多 8 个标签错误。');
section(e,28,'固定阈值 0.50 | 各域全部有效标签的判决结果','J');
table(e,29,['测试域','有效标签','单模板正确','单模板错误','五模板正确','五模板错误','单模板准确率','五模板准确率','变化（百分点）'],data.paired_domain_summary.map((r,i)=>{
 const row=30+i;
 const grouped=cols=>'=SUM('+data.paired_error_counts.flatMap((entry,k)=>
  entry.domain===r.domain?cols.map(c=>c+(k+14)):[]).join(',')+')';
 return [domain(r.domain),'=D'+(8+i),grouped(['E','G']),`=C${row}-D${row}`,grouped(['E','F']),
  `=C${row}-F${row}`,`=D${row}/C${row}`,`=F${row}/C${row}`,`=(I${row}-H${row})*100`];
}),1,integer);
e.getRange('H30:I31').format.numberFormat='0.00%';e.getRange('J30:J31').format.numberFormat='+0.00;-0.00;0.00';
note(e,33,'准确率以有效标签数为分母，变化量取五模板减单模板。目标域宏 F1 上升的同时，标签准确率下降。');

const p=sheet('配对区间','目标域 ROC-AUC 差值 | 患者配对 bootstrap','K',28,[23,14,14,14,14,14,13,12,12,12]);
note(p,5,'CheXpert 的 762 名有效患者按相同索引有放回抽样，五模板减单模板。种子 42，共抽取 1,000 次。');
const scopeName=c=>({macro_5:'五类宏平均',macro_common_4:'共同四类宏平均'})[c]??c;
function aucRef(method,scope){
 if(scope==='macro_common_4')return ref('提示对比','H',24+indexOf(data.transfer_summary,{method,class_scope:'same_common_classes'}));
 return metricRef(TARGET,method,scope==='macro_5'?'Macro':scope,'auc');
}
table(p,7,['评估范围','单模板 AUC','五模板 AUC','Δ AUC','95% 下限','95% 上限','区间含零','有效次数','无效次数','抽样次数'],extra.bootstrap.map((x,i)=>{
 const r=8+i;
 return [scopeName(x.scope),aucRef(ONE,x.scope),aucRef(FIVE,x.scope),`=D${r}-C${r}`,x.ci_low,x.ci_high,
  `=IF(AND(F${r}<=0,G${r}>=0),"是","否")`,x.n_valid,`=K${r}-I${r}`,x.n_attempted];
}),1);
p.getRange('E8:G14').format.numberFormat=signed;p.getRange('H8:H14').format.horizontalAlignment='center';
p.getRange('I8:K14').format.numberFormat=integer;p.getRange('B8:K8').format.font.bold=true;
section(p,17,'如何解读区间','K');
note(p,18,'五类宏平均的 95% 区间含零，当前样本不足以确认五模板在目标域提高了总体 AUC。');
note(p,20,'肺不张仅有 3 个阴性标签。若任一纳入病种缺少阳性或阴性，该次抽样在相应评估范围内无效，不补抽。');
note(p,22,'区间取有效差值分布的第 2.5 和 97.5 百分位。共同四类排除肺不张，逐病种只判断本病种的标签状态。');
note(p,24,'肺实变的区间高于零，水肿的区间低于零。逐病种分析未校正多重比较，仅供探索。');
note(p,26,'两组 AUC 和差值来自完整测试集。下限和上限由患者重采样计算，不能用两组 AUC 分别估计的区间相减。');
p.freezePanes.freezeRows(7);

const t=sheet('验证集阈值','冻结提示 F1 | 仅使用 MIMIC 验证集选阈值','L',55,[19,24,23,14,14,14,12,12,12,14,14]);
note(t,5,'在 191 名有效患者中按病种搜索 0.05 到 0.95，步长 0.05。F1 并列最优时选较大阈值。两域测试集共用选定值。');

const testRow=(domain,method,class_name='Macro')=>23+indexOf(extra.test_f1,{domain,method,class_name});
table(t,7,['提示方法','病种','选定阈值','验证集 F1','有效标签','阳性数','阴性数','并列数'],extra.thresholds.map((x,i)=>
 [methods[x.method],x.class_name,x.threshold,x.val_f1,`=G${8+i}+H${8+i}`,x.val_positive,x.val_negative,x.tied_optima]),2);
t.getRange('D8:D17').format.numberFormat='0.00';t.getRange('F8:I17').format.numberFormat=integer;
section(t,20,'原始测试概率保持不变，Δ F1 为自适应减固定阈值 0.5','L');
const diseases=[...new Set(data.class_summary.map(r=>r.class_name))];
table(t,22,['测试域','提示方法','病种','固定 F1','自适应 F1','Δ F1','有效数','阳性数','阴性数','自适应判阳数','自适应判阳率'],extra.test_f1.map((x,i)=>{
 const r=23+i,macro=x.class_name==='Macro';
 const average='=AVERAGE('+diseases.map(c=>'F'+testRow(x.domain,x.method,c)).join(',')+')';
 return [domain(x.domain),methods[x.method],macro?'五类宏平均':x.class_name,metricRef(x.domain,x.method,x.class_name,'f1'),
  macro?average:x.adaptive_f1,`=F${r}-E${r}`,macro?x.valid:`=I${r}+J${r}`,x.positive??'n.a.',x.negative??'n.a.',x.predicted_positive??'n.a.',macro?'n.a.':`=K${r}/H${r}`];
}),3);
t.getRange('G23:G46').format.numberFormat=signed;t.getRange('H23:K46').format.numberFormat=integer;t.getRange('L23:L46').format.numberFormat='0.0%';
for(const d of [SOURCE,TARGET])for(const m of [ONE,FIVE]){
 const r=testRow(d,m);t.getRange(`B${r}:L${r}`).format.font.bold=true;
}
note(t,48,'各病种的有效数为有效标签数，宏平均行列出有效患者数。宏平均取五个病种 F1 的算术平均值。');
note(t,50,'10 个阈值均为 0.45。两种方法在两域把所有有效标签判为阳性，全部阴性均误报。此时 F1 仅由各病种的阳性率决定。');
note(t,52,'自适应阈值退化为全阳性判决，F1 上升不能说明模型的区分能力改善。AUC 和 AP 使用相同的原始概率。');
note(t,54,'测试 F1 由逐患者预测计算。若更换阈值，需重新运行评测脚本再生成工作簿。');
t.freezePanes.freezeRows(3);t.freezePanes.freezeColumns(4);

section(e,35,'验证集阈值 0.45 | 两种方法在两域均判为阳性','J');
table(e,36,['测试域','有效标签','单模板判阳','五模板判阳','两法均正确','两法均错误','五模板纠错','五模板变错','两法准确率'],data.paired_domain_summary.map((x,i)=>{
 const r=37+i;
 const sum=(m,c)=>'SUM('+diseases.map(name=>`'验证集阈值'!${c}${testRow(x.domain,m,name)}`).join(',')+')';
 const allPositive=v=>`=IF(AND(D${r}=C${r},E${r}=C${r}),${v},"需重算")`;
 return [domain(x.domain),'=C'+(30+i),'='+sum(ONE,'K'),'='+sum(FIVE,'K'),allPositive(sum(ONE,'I')),
  allPositive(`C${r}-F${r}`),allPositive('0'),allPositive('0'),allPositive(`F${r}/C${r}`)];
}),1,integer);
e.getRange('J37:J38').format.numberFormat='0.00%';
note(e,40,'两种方法均把所有有效标签判为阳性，因而阳性标签均判对，阴性标签均判错。');
section(e,42,'固定阈值下筛选的五例纠错 | 两域合计','J');
table(e,43,['阈值设定','复核总数','两法均正确','两法均错误','五模板纠错','五模板变错','分区核对'],[
 ['固定 0.50',review.total,0,0,'=C44',0,'=SUM(D44:G44)-C44'],
 ['验证集 0.45','=C44',...outcomes,'=SUM(D45:G45)-C45']
],1,integer);
note(e,47,'筛选条件为固定阈值下单模板错误且五模板正确。更换阈值后，五例均不再满足这一条件。');
note(e,49,'五例仅用于解释判决变化。上方按域汇总的全体有效标签用于评估整体表现。');

section(a,39,'补充实验 | 目标域差值的区间与阈值敏感性','J');
const macroInterval=8+indexOf(extra.bootstrap,{scope:'macro_5'});
table(a,40,['指标','比较方向','点估计','95% 下限','95% 上限','有效次数','无效次数'],[['目标五类 AUC','五模板 − 单模板',
 ...['E','F','G','I','J'].map(c=>ref('配对区间',c,macroInterval))]],2,signed);
a.getRange('G41:H41').format.numberFormat=integer;
note(a,42,'区间包含零。详见「配对区间」中的重采样规则和逐病种结果。');
table(a,44,['测试域','提示方法','固定 F1','自适应 F1','Δ F1'],data.macro_summary.map(x=>[domain(x.domain),methods[x.method],
 ...['E','F','G'].map(c=>ref('验证集阈值',c,testRow(x.domain,x.method)))]),2);
a.getRange('F45:F48').format.numberFormat=signed;
note(a,50,'10 个阈值均为 0.45，导致两域均退化为全阳性判决。5 例纠错都未保留，详见「配对纠错」。');

const h=sheet('冻结表征','冻结分支表征变化 | 五模板与单模板比较','M',61,[22,18,12,17,17,17,17,17,17,17,17,17]);
const features={v:'图像 v',q:'分数 q',z:'联合 z'};
const svdRow=(domain,method,feature='v')=>19+indexOf(drift.svd,{domain,method,feature});
const similarRow=(domain,feature='v')=>8+indexOf(drift.same_image,{domain,feature});
note(h,5,'在同一域内按图像配对。v 为 512 维图像特征，q 为 5 维正负文本相似度之差，z 拼接 v 和 q。漂移等于 1 减余弦相似度。');
table(h,7,['测试域','特征','样本数','余弦均值','余弦标准差','余弦 P05','余弦中位数','余弦 P95','漂移均值','漂移 P95','最大绝对差','平均 L2 距离'],
 drift.same_image.map(x=>[domain(x.domain),features[x.feature],x.n,x.cosine_mean,x.cosine_std,x.cosine_p05,x.cosine_p50,
  x.cosine_p95,x.drift_mean,x.drift_p95,x.max_abs_diff,x.mean_l2]),2,fine);
h.getRange('D8:D13').format.numberFormat=integer;
h.getRange('E8:I13').format.numberFormat='0.0000000000';h.getRange('F8:F13').format.numberFormat='0.00000E+00';h.getRange('J8:M13').format.numberFormat='0.00000E+00';
note(h,15,'余弦标准差使用总体分母 n。图像特征的最大绝对差应不超过 0.00001。表征来自本地测试重跑，分类指标沿用正式预测。');
section(h,17,'中心化 SVD | 两域等量取样，子空间重叠度以同域单模板为基准','M');
table(h,18,['测试域','提示方法','特征','样本数','矩阵秩','前 10 维能量','前 50 维能量','90% 能量维数','重叠维数 k','子空间重叠度'],
 drift.svd.map(x=>[domain(x.domain),methods[x.method],features[x.feature],x.n,x.rank,x.energy_10??'n.a.',x.energy_50??'n.a.',
  x.dims_90,x.overlap_k,x.overlap_vs_single]),3,integer);
h.getRange('G19:H30').format.numberFormat='0.00%';h.getRange('K19:K30').format.numberFormat='0.0000000000';
note(h,32,'能量取奇异值平方的累计占比。k 取 10 和两组可用秩的最小值。q 只有 5 维，前 10 和 50 维能量不适用。');
section(h,34,'文本表征 | 单模板与五模板均值的余弦相似度','M');
const textValue=(class_name,polarity,key)=>drift.text[indexOf(drift.text,{class_name,polarity})][key];
table(h,35,['病种','阳性文本余弦','阴性文本余弦','差分余弦','阳性 L2','阴性 L2','差分 L2','共享最大差'],
 diseases.map(c=>{
  const dirs=['positive','negative','difference'],value=(k)=>dirs.map(dir=>textValue(c,dir,k));
  return [c,...value('cosine_vs_mean'),...value('l2_vs_mean'),Math.max(...value('shared_max_abs_diff'))];
 }),1,fine);
note(h,42,'差分向量取阳性文本减阴性文本。共享最大差是单模板和五模板中首个相同提示在三种向量上的最大绝对差。');
section(h,44,'结果边界','M');
note(h,46,'两种方法共享图像编码器。分数 q 的数值远小于图像向量 v，因而联合表示 z 的余弦接近 1。可用 L2 距离判断微小变化。');
note(h,48,'q 的完整五维空间即使重叠度为 1，各图像的具体分数也可能变化。不能仅凭这两个冻结设置判断漂移和性能的相关性。');
note(h,50,'病种和总体的跨域距离见「类别与域差异」。逐个奇异值和采样细节保存在本地分析文件中。');
section(h,52,'本地重跑与正式预测的对齐核验','M');
table(h,53,['测试域','提示方法','有效患者','概率最大绝对差','判决差异数','分数重构最大误差'],drift.feature_checks.map(x=>
 [domain(x.domain),methods[x.method],x.n,x.max_abs_prob_diff_vs_official,x.valid_threshold_disagreements,x.max_abs_q_reconstruction_error]),2,integer);
h.getRange('E54:E57').format.numberFormat='0.00000E+00';h.getRange('G54:G57').format.numberFormat='0.00000E+00';
note(h,59,'判决差异数只计阈值 0.5 下的有效标签。分数重构误差按图像特征与正负文本差分的内积复核。');
h.freezePanes.freezeRows(3);h.freezePanes.freezeColumns(3);

const j=sheet('类别与域差异','冻结分支 | 域间差异与样本间余弦距离','N',231,[18,17,13,23,23,11,17,17,13,13,13,17,17]);
note(j,5,'域间差异按全部有效图像或各病种阳性图像计算。均值距离采用欧氏距离，协方差差异采用 Frobenius 范数，仅在总体上计算。');
table(j,7,['提示方法','特征','范围','病种','源域例数','目标例数','均值距离','协方差差异'],
 drift.domain_gaps.map(x=>[methods[x.method],features[x.feature],x.class_name==='All'?'总体':'阳性',x.class_name==='All'?'全部有效图像':x.class_name,
  x.source_n,x.target_n,x.centroid_l2,x.covariance_frobenius??'n.a.']),4,integer);
j.getRange('H8:I43').format.numberFormat='0.0000000000';
for(const [i,x] of drift.domain_gaps.entries())if(x.feature==='q')j.getRange(`H${i+8}:I${i+8}`).format.numberFormat='0.00000E+00';
for(const [i,x] of drift.domain_gaps.entries())if(x.class_name==='All')j.getRange(`B${i+8}:I${i+8}`).format.font.bold=true;
section(j,45,'类内与类间距离 | 各病种最多抽取 200 名阳性患者','N');
note(j,46,'类内只取不同样本的无序配对。类间排除共享任一已知阳性病种的样本对。共病指至少两个已知阳性病种。');
table(j,47,['测试域','提示方法','特征','病种 A','病种 B','关系','样本 A','样本 B','共病占比 A','共病占比 B','样本对数','距离均值','距离标准差'],
 distances.map(x=>[domain(x.domain),methods[x.method],features[x.feature],x.class_a,x.class_b,x.relation==='within'?'类内':'类间',
  x.sampled_a,x.sampled_b,x.comorbid_fraction_a,x.comorbid_fraction_b,x.n_pairs,x.cosine_distance_mean??'n.a.',x.cosine_distance_std??'n.a.']),6,integer);
j.getRange('J48:K227').format.numberFormat='0.0%';j.getRange('M48:N227').format.numberFormat='0.0000000000';
note(j,229,'距离为 1 减余弦相似度。无符合条件的样本对时没有可报告的均值或标准差。');
const pairTable=j.tables.add('B47:N227',true,'PairDistances');
pairTable.style='TableStyleLight1';pairTable.showFilterButton=true;
j.freezePanes.freezeRows(3);j.freezePanes.freezeColumns(3);
const f=sheet('资源与待补','实验资源记录与全组待补项','L',35,[22,17,37,14,14,14,11,9,9,17,17]);
const similarity=(domain,method)=>!frozen(method)?'缺训练后特征':method===ONE?1:ref('冻结表征','E',similarRow(domain));
const overlap=(domain,method)=>frozen(method)?ref('冻结表征','K',svdRow(domain,method)):'缺训练后特征';
note(f,5,'资源记录取自 Step 1。硬件、批大小与计时范围不同，耗时不适合用于速度排名。图像特征的相似度和重叠度均取目标域。');
table(f,7,['方法','预算','可训练参数','训练秒均值','训练显存 MB','目标推理秒均值','设备','批大小','运行数','图像余弦均值','图像子空间重叠度'],
 data.resources.map(r=>[methods[r.method],r.budget==='10pct'?'10%':'100%',r.trainable_parameters,r.training_seconds,
  r.training_peak_memory_mb??'n.a.',r.target_inference_seconds,r.device.toUpperCase(),r.batch_size,r.runs,similarity(TARGET,r.method),overlap(TARGET,r.method)]),2,'0.00');
f.getRange('D8:D17').format.numberFormat=integer;f.getRange('I8:J17').format.numberFormat='0';f.getRange('H8:H17').format.horizontalAlignment='center';
f.getRange('K8:L17').format.numberFormat=fine;
note(f,19,'线性探针使用原训练耗时，LoRA 使用资源复跑训练计时。冻结方法在 CPU 上推理，训练显存不适用。');
section(f,22,'已交付结果与后续依赖','L');
table(f,23,['项目','状态','接手说明'],[
 ['B 固定阈值评测','已完成','四份正式预测已校验并重算，附分域配对纠错汇总。'],
 ['B 自适应阈值','已完成','已使用源域验证集选择阈值，按域汇总两种方法的判决结果。'],
 ['B 冻结表征','已完成','本地重跑对齐两域正式输入，报告图像、文本、分数与联合表征。'],
 ['B 目标域区间','已完成','患者配对重采样 1,000 次。五类宏 AUC 差值的 95% 区间包含零。'],
 ['五方法多维对比','已填可用数据','已合并分类、迁移和资源记录。训练方法仍需提供训练后特征。'],
 ['训练方法补充评测','缺逐例预测','线性探针、LoRA 还需验证集与测试集预测，用于选阈值和配对重采样。'],
 ['线性探针与五模板','可选','按原分工暂缓两者组合实验。'],
 ['纠错复核','已汇总','提供五例的合并正误统计，不展示单例信息。']
],3);
f.getRange('D24:D31').format.wrapText=true;f.getRange('B24:L31').format.rowHeight=44;
note(f,33,'单模板为自比较基准。缺训练后特征表示当前无法实测，不将理论预期作为观测值。');

const u=sheet('多维对比','五方法多维对比 | 两域分类、迁移、图像特征与资源','R',27,[18,11,11,11,11,11,11,11,12,12,12,17,18,14,13,13,17]);
note(u,5,'分类指标为宏平均，F1 阈值固定为 0.5，AUPRC 采用 AP 计算。下降量取源域减目标域，负值代表目标域更高。');
const summaryRow=(method,display_budget,domain)=>8+indexOf(data.five_method_summary,{method,display_budget,domain});
table(u,7,['方法','源域预算','源 AUC','源 F1','源 AP','目标 AUC','目标 F1','目标 AP','AUC 下降','F1 下降','AP 下降','目标图像余弦均值','目标图像子空间重叠度','可训练参数','训练时间（秒）','目标推理（秒）','训练峰值显存 MB'],
 data.resources.map((x,i)=>{
  const r=8+i;
  const metrics=domain=>['F','H','J'].map(c=>ref('分类总表',c,summaryRow(x.method,x.budget,domain)));
  const resource=c=>ref('资源与待补',c,r);
  return [resource('B'),resource('C'),...metrics(SOURCE),...metrics(TARGET),`=D${r}-G${r}`,`=E${r}-H${r}`,`=F${r}-I${r}`,
   ...['K','L','D','E','G','F'].map(resource)];
 }),2);
u.getRange('J8:L17').format.numberFormat=signed;u.getRange('M8:N17').format.numberFormat=fine;
u.getRange('O8:O17').format.numberFormat=integer;u.getRange('P8:R17').format.numberFormat='#,##0.00';
u.getRange('B7:R7').format.rowHeight=43;
note(u,19,'源域为 MIMIC，目标域为 CheXpert。官方 AUC 分别汇总 4 类和 5 类，冻结方法的共同四类对照见「提示对比」。');
note(u,21,'训练方法显示三种子均值，样本标准差见「分类总表」。冻结方法的两种预算复用同一组结果。训练时间与显存来自 Step 1。');
note(u,23,'图像余弦和子空间重叠度均以同域单模板为基准。训练方法缺少特征文件，暂无法复核。两域冻结表征详见「冻结表征」。');
note(u,25,'固定阈值与验证集阈值的比较见「验证集阈值」。目标域冻结方法的 AUC 差值区间见「配对区间」。');
u.freezePanes.freezeRows(7);u.freezePanes.freezeColumns(3);

const g=sheet('数据来源','数据来源与复现口径','E',38,[27,96,29,10]);
table(g,5,['来源编号','仓库相对路径 / 定义','用途'],[
 ['S1','data/mimic_manifest.csv，data/chexpert_manifest.csv','样本、标签与体位统计'],
 ['S2','step2/member_b/private/step1_inputs/frozen_prompts/','四份正式逐患者预测'],
 ['S3','step2/member_b/results/run_metadata.json','输入哈希与校验结果'],
 ['S4','step2/member_b/results/*.csv','B 指标与配对计数'],
 ['S5','docs/results/step1_metrics_summary.csv','五方法汇总的上游数据'],
 ['S6','docs/results/step1_training_resources.csv','可训练参数与训练资源'],
 ['S7','docs/results/step1_inference_resources.csv','目标域端到端推理耗时'],
 ['S8','step2/分工说明.md','B 范围与暂缓项目'],
 ['S9','src/metrics.py','共享指标计算实现'],
 ['仓库','Geyf371/cxr_domain_shift，branch step2','GitHub 仓库'],
 ['提交',data.metadata.source_commit,'源码版本'],
 ['复算误差',data.metadata.max_abs_difference_from_step1_report,'与 Step 1 报告最大差'],
 ['固定阈值',0.5,'F1 与分类判决'],
 ['AP 定义','sklearn.metrics.average_precision_score','非梯形积分'],
 ['STD 定义','三个训练种子的样本标准差（ddof=1），冻结方法不适用','分类总表'],
 ['预算定义','10% / 100% 是源域训练标注比例，冻结方法两栏为同一结果','分类总表'],
 ['四类 AUC','Cardiomegaly, Consolidation, Edema, Pleural Effusion','迁移补充对照'],
 ['标签口径','原始 0/1 有效，−1 和空白 mask=0，全无效样本跳过','数据统计'],
 ['资源限制','线性探针使用 CUDA/batch64，LoRA 使用 CUDA/batch16，冻结方法使用 CPU/batch4','耗时不宜直接比较'],
 ['首次评测日期','2026-12-12（Asia/Shanghai）','本地实验材料'],
 ['S10','step2/member_b/results/supplement/summary.json','阈值、测试 F1 与区间'],
 ['S11','step2/member_b/results/supplement/validation_grid.csv','验证集 19 档阈值'],
 ['S12','step2/member_b/results/supplement/bootstrap_draws.csv','逐次抽样及无效原因'],
 ['S13','step2/member_b/results/supplement/drift/summary.json','冻结表征、SVD 与域差异'],
 ['S14','step2/member_b/results/supplement/drift/class_distances.csv','类内与类间距离'],
 ['S15','step2/member_b/private/val_work/outputs/','本地验证集与表征缓存'],
 ['阈值选择','MIMIC 验证集逐方法逐病种搜索，F1 并列时取最大阈值。目标域未参与调参。','验证集阈值'],
 ['区间估计','CheXpert 患者配对有放回重采样 1,000 次，种子 42，有效差值取双侧 95% 百分位区间。','配对区间'],
 ['表征核验','按样本标识对齐本地重跑特征与正式测试记录，分类和纠错统计仍使用正式预测。','冻结表征'],
 ],3);
g.getRange('B6:D34').format.wrapText=true;g.getRange('B6:D34').format.rowHeight=30;
g.getRange('C17:C18').format.horizontalAlignment='left';
note(g,36,'公开工作簿只含汇总统计。逐患者预测和影像保留在组内。');

const value=(s,address)=>s.getRange(address).values[0][0];
function validate(book){
 const tab=name=>book.worksheets.getItem(name);
 let tested=0;
 const check=(s,addr,want)=>{
  const got=value(tab(s),addr);
  const ok=typeof want==='number'?(Number.isFinite(got)&&Math.abs(got-want)<1e-10):got===want;
  if(!ok)throw new Error(`${s}!${addr} expected ${want}, got ${got}`);
  tested++;
 };
 const cells=(s,row,start,values)=>values.forEach((v,i)=>check(s,col(start+i)+row,v));
 check('提示对比','E17',0.0974511434465014);check('配对纠错','G9',-8);
 for(let n=14;n<=23;n++)check('配对纠错','I'+n,0);
 extra.bootstrap.forEach((x,i)=>cells('配对区间',8+i,3,[x.single_auc,x.five_auc,x.delta_auc,x.ci_low,x.ci_high,
   x.ci_low<=0&&x.ci_high>=0?'是':'否',x.n_valid,x.n_invalid,x.n_attempted]));
 extra.thresholds.forEach((x,i)=>cells('验证集阈值',8+i,4,[x.threshold,x.val_f1,x.val_valid,x.val_positive,x.val_negative,x.tied_optima]));
 extra.test_f1.forEach((x,i)=>cells('验证集阈值',23+i,5,[x.fixed_f1,x.adaptive_f1,x.delta_f1,x.valid,x.positive??'n.a.',x.negative??'n.a.',x.predicted_positive??'n.a.',x.class_name==='Macro'?'n.a.':x.predicted_positive/x.valid]));
 data.macro_summary.forEach((x,i)=>{
  const m=extra.test_f1[testRow(x.domain,x.method)-23];
  cells('提示对比',45+i,4,[m.fixed_f1,m.adaptive_f1,m.delta_f1]);
 });
 data.paired_domain_summary.forEach((x,i)=>{
  const rows=data.paired_error_counts.filter(c=>c.domain===x.domain);
  const sum=k=>rows.reduce((total,c)=>total+c[k],0);
  const n=x.valid_label_pairs,single=sum('both_correct')+sum('single_correct_five_wrong'),five=sum('both_correct')+sum('single_wrong_five_correct');
  cells('配对纠错',30+i,3,[n,single,n-single,five,n-five,single/n,five/n,100*(five-single)/n]);
  const positives=data.class_summary.filter(c=>c.domain===x.domain&&c.method===ONE).reduce((count,r)=>count+r.positive_count,0);
  cells('配对纠错',37+i,3,[n,n,n,positives,n-positives,0,0,positives/n]);
 });
 cells('配对纠错',44,3,[review.total,0,0,review.total,0,0]);
 cells('配对纠错',45,3,[review.total,...outcomes,0]);
 drift.same_image.forEach((x,i)=>cells('冻结表征',8+i,4,[x.n,x.cosine_mean,x.cosine_std,x.cosine_p05,x.cosine_p50,x.cosine_p95,x.drift_mean,x.drift_p95,x.max_abs_diff,x.mean_l2]));
 drift.feature_checks.forEach((x,i)=>cells('冻结表征',54+i,4,[x.n,x.max_abs_prob_diff_vs_official,x.valid_threshold_disagreements,x.max_abs_q_reconstruction_error]));
 drift.cohorts.forEach((x,i)=>cells('数据统计',53+i,3,[x.n,x.no_observed_positive_n,x.n-x.no_observed_positive_n-x.multiple_positive_n,x.multiple_positive_n,x.multiple_positive_rate]));
 drift.svd.forEach((x,i)=>cells('冻结表征',19+i,5,[x.n,x.rank,x.energy_10??'n.a.',x.energy_50??'n.a.',x.dims_90,x.overlap_k,x.overlap_vs_single]));
 drift.domain_gaps.forEach((x,i)=>cells('类别与域差异',8+i,6,[x.source_n,x.target_n,x.centroid_l2,x.covariance_frobenius??'n.a.']));
 distances.forEach((x,i)=>cells('类别与域差异',48+i,8,[x.sampled_a,x.sampled_b,x.comorbid_fraction_a,x.comorbid_fraction_b,x.n_pairs,x.cosine_distance_mean??'n.a.',x.cosine_distance_std??'n.a.']));
 data.resources.forEach((x,i)=>{
  const metric=d=>{
   const p=data.five_method_summary[summaryRow(x.method,x.budget,d)-8];
   return [p.macro_auc_mean,p.macro_f1_mean,p.macro_auprc_mean];
  };
  const source=metric(SOURCE),target=metric(TARGET);
  const cosine=frozen(x.method)?(x.method===ONE?1:drift.same_image[similarRow(TARGET)-8].cosine_mean):'缺训练后特征';
  const similarity=frozen(x.method)?drift.svd[svdRow(TARGET,x.method)-19].overlap_vs_single:'缺训练后特征';
  cells('多维对比',8+i,2,[methods[x.method],x.budget==='10pct'?'10%':'100%',...source,...target,
   ...source.map((v,k)=>v-target[k]),cosine,similarity,x.trainable_parameters,x.training_seconds,x.target_inference_seconds,x.training_peak_memory_mb??'n.a.']);
 });
 for(const {name,lastCol,lastRow} of manifest){
  const rows=tab(name).getRange(`A1:${lastCol}${lastRow}`).values;
  if(rows.some(row=>row.some(v=>typeof v==='string'&&/(?:\bB0\d+\b|病例索引|单模板概率|五模板概率|判决明细)/u.test(v))))
   throw new Error('Unexpected detail in public workbook: '+name);
  for(const row of rows)if(row.some(v=>typeof v==='string'&&/^#(?:REF!|N\/A|VALUE!|DIV\/0!|NAME\?|NUM!|NULL!|SPILL!|CALC!)/.test(v)))throw new Error(name+' '+row.join(' '));
 }
 return tested;
}
wb.recalculate();
function formulaCount(book){
 return manifest.reduce((n,{name,lastCol,lastRow})=>n+book.worksheets.getItem(name)
  .getRange(`A1:${lastCol}${lastRow}`).formulas.flat().filter(x=>typeof x==='string'&&x.startsWith('=')).length,0);
}
const checks={sheetCount:manifest.length,formulaCount:formulaCount(wb),sourceSeed:extra.seed,balancedDriftCount:drift.balanced_per_domain,
 confirmedReplayCounts:drift.feature_checks.map(r=>r.n),classDistances:distances.length,targetAucDelta:value(a,'D17'),targetF1Delta:value(a,'E17'),targetAPDelta:value(a,'F17'),netErrors:value(e,'G9'),
 partitions:e.getRange('I14:I23').values.flat(),targetCI:p.getRange(`F${macroInterval}:G${macroInterval}`).values[0],
 validDraws:value(p,'I'+macroInterval),publicExport:true,reviewTotals:{total:review.total,bothCorrect:review.both_correct,bothWrong:review.both_wrong,stillCorrected:review.still_corrected,regressed:review.regressed},validatedCells:validate(wb)};
const filename='B实验结果与数据统计.xlsx',stage=path.join(work,filename);
const xlsx=await SpreadsheetFile.exportXlsx(wb);await xlsx.save(stage);
const reopened=await SpreadsheetFile.importXlsx(await FileBlob.load(stage));
reopened.recalculate();checks.validatedAfterImport=validate(reopened);
checks.formulasAfterImport=formulaCount(reopened);
if(checks.sheetCount!==12||checks.formulaCount===0||checks.formulaCount!==checks.formulasAfterImport)
 throw new Error('Workbook sheet or formula count changed');
const audit=[];
for(const [sheetId,range] of [['配对区间','B7:K14'],['验证集阈值','B22:J28'],['冻结表征','B7:M13'],['多维对比','B7:R10']]){
 const result=await reopened.inspect({kind:'region',sheetId,range,maxChars:1600,tableMaxRows:8,tableMaxCols:17});
 audit.push(result.ndjson);
}
await fs.writeFile(path.join(work,'workbook_inspect.ndjson'),audit.join('\n')+'\n');
for(const m of manifest){
 const parts=m.name==='类别与域差异'?[[1,53],[219,m.lastRow]]:[[1,m.lastRow]];
 for(const [start,end] of parts){
  const image=await wb.render({sheetName:m.name,range:`A${start}:${m.lastCol}${end}`,scale:1,format:'png'});
  await fs.writeFile(path.join(previews,m.name+(start===1?'':'_末页')+'.png'),new Uint8Array(await image.arrayBuffer()));
 }
}
// Probe a linked input in memory only. The staged file stays unchanged.
const input=reopened.worksheets.getItem('提示对比').getRange('D11');
const prior=input.values[0][0];input.values=[[prior+0.01]];reopened.recalculate();
const impact=value(reopened.worksheets.getItem('配对区间'),'E'+macroInterval)-checks.targetAucDelta;
if(Math.abs(impact-0.01)>1e-10)throw new Error('Cross-sheet recalculation failed');
checks.linkedRecalculation=true;
await fs.writeFile(path.join(work,'workbook_checks.json'),JSON.stringify({checks,sheets:manifest},null,2));
await fs.mkdir(out,{recursive:true});
await fs.copyFile(stage,path.join(out,filename));
console.log(JSON.stringify({saved:path.join(out,filename),sheets:manifest.length,checks},null,2));
