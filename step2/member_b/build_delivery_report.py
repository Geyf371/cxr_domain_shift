"""Create a printable B report from verified aggregates and captured real logs."""
from pathlib import Path
import json
import shutil
from html import escape

from PIL import Image as PILImage
from reportlab.pdfgen import canvas
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont
from reportlab.lib import colors
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle
from reportlab.platypus import Paragraph, Table, TableStyle

HOME=Path(__file__).resolve().parent
OUT=HOME/'deliverables'
DATA=json.loads((HOME/'private/delivery_build/workbook_data.json').read_text())
FONT='/System/Library/Fonts/Supplemental/Arial Unicode.ttf'
pdfmetrics.registerFont(TTFont('CJK', FONT))
W,H=A4
M=42
CW=W-2*M
BLUE=colors.HexColor('#233B50')
PALE=colors.HexColor('#E5EDF2')
GRAY=colors.HexColor('#586E7D')
METHODS={'pretrained':'原始单模板','pretrained_5prompts':'原始五模板','linear_probe':'线性探针','lora_r8':'LoRA-r8','lora_r16':'LoRA-r16'}
DOMAIN={'mimic':'MIMIC','chexpert':'CheXpert'}
SHORT={'Atelectasis':'肺不张','Cardiomegaly':'心脏扩大','Consolidation':'肺实变','Edema':'肺水肿','Pleural Effusion':'胸腔积液'}
style=ParagraphStyle('body',fontName='CJK',fontSize=10,leading=16,textColor=BLUE,wordWrap='CJK')
small=ParagraphStyle('small',parent=style,fontSize=8.5,leading=13)
cell=ParagraphStyle('cell',parent=style,fontSize=8.5,leading=11)


class Report:
    def __init__(self,path):
        self.c=canvas.Canvas(str(path),pagesize=A4)
        self.c.setTitle('Step 2 B 实验交付报告')
        self.c.setAuthor('Step 2 member B')
        self.page=0
    def start(self,title,subtitle=''):
        if self.page:self.c.showPage()
        self.page+=1
        self.c.setFillColor(BLUE);self.c.setFont('CJK',19)
        self.c.drawString(M,H-53,title)
        self.c.setStrokeColor(colors.HexColor('#CBD7E0'));self.c.line(M,H-66,W-M,H-66)
        self.y=H-84
        if subtitle:self.text(subtitle,small)
        self.c.setFont('CJK',8);self.c.setFillColor(GRAY)
        self.c.drawString(M,25,'Step 2  /  B     冻结 MedCLIP    ·    单模板与五模板    /    MIMIC-CXR 与 CheXpert')
        self.c.drawRightString(W-M,25,str(self.page))
    def text(self,text,st=style,space=9):
        p=Paragraph(text,st);_,h=p.wrap(CW,1000)
        assert self.y-h>44,(self.page,self.y,h,text[:40])
        p.drawOn(self.c,M,self.y-h);self.y-=h+space
    def heading(self,text):
        self.c.setFillColor(PALE);self.c.rect(M,self.y-23,CW,23,fill=1,stroke=0)
        self.c.setFillColor(BLUE);self.c.setFont('CJK',11);self.c.drawString(M+8,self.y-16,text);self.y-=34
    def table(self,headers,rows,widths,fontsize=8.5):
        sty=ParagraphStyle('t',parent=cell,fontSize=fontsize,leading=fontsize+3)
        parsed=[[Paragraph(escape(str(v)),sty) for v in row] for row in [headers]+rows]
        t=Table(parsed,colWidths=widths,repeatRows=1,hAlign='LEFT')
        t.setStyle(TableStyle([('BACKGROUND',(0,0),(-1,0),PALE),('VALIGN',(0,0),(-1,-1),'MIDDLE'),
                              ('LEFTPADDING',(0,0),(-1,-1),6),('RIGHTPADDING',(0,0),(-1,-1),6),
                              ('TOPPADDING',(0,0),(-1,-1),5),('BOTTOMPADDING',(0,0),(-1,-1),5),
                              ('ROWBACKGROUNDS',(0,1),(-1,-1),[colors.white,colors.HexColor('#F6F8FA')]),
                              ('LINEBELOW',(0,0),(-1,0),0.5,colors.HexColor('#CBD7E0'))]))
        _,h=t.wrap(CW,1000)
        assert self.y-h>44,(self.page,self.y,h,'table')
        t.drawOn(self.c,M,self.y-h);self.y-=h+12
    def image(self,path,maxheight,width=CW):
        im=PILImage.open(path);iw,ih=im.size
        scale=min(width/iw,maxheight/ih);dw,dh=iw*scale,ih*scale
        assert self.y-dh>44,(self.page,self.y,dh,str(path))
        self.c.drawImage(str(path),M+(CW-dw)/2,self.y-dh,width=dw,height=dh,mask='auto')
        self.y-=dh+10
    def save(self):self.c.save()


def fmt(v):return 'NA' if v is None else f'{v:.4f}'


def main():
    out=OUT/'B实验交付报告.pdf'
    r=Report(out)
    r.start('单模板与五模板的跨域对比','Step 2 · B     用四份正式预测评测分类表现，补做患者配对重采样、源域验证集阈值实验和冻结模型对照。')
    r.image(OUT/'流程图/B实验流程.png',406)
    r.heading('五模板在目标域的 AUC 较高，优势仍有不确定性')
    r.text('CheXpert 的 Macro AUC 从 0.3352 升至 0.3979，差值 +0.0627 的 95% 配对区间为 [-0.0141, +0.1332]。排除只有 3 个有效阴性的肺不张后，四类差值为 +0.0090。当前数据不足以确认稳定提升。')
    r.text('固定阈值 0.5 下，目标域 Macro F1 从 0.2892 升至 0.3866，AP 从 0.5618 降至 0.5581。五模板纠正 200 个标签，同时新增 208 个错误。源域三项宏指标均下降。')
    r.text('改用验证集选出的 0.45 阈值后，所有有效标签都被判为阳性。单模板和五模板的图像向量保持一致，主要变化来自提示与决策分数。')
    r.text('第 2 至 7 页为主实验，第 8 至 12 页为补充实验。第 13 至 14 页列出小组对照与资源来源。',small)

    r.start('主实验的终端命令与结果','在仓库根目录执行。下列截图直接截取 macOS 终端窗口。命令中的 tee 将同次运行的标准输出另存为日志。')
    r.heading('01   正式预测复算')
    r.image(OUT/'命令与截图/01_命令与结果.png',115)
    r.heading('02   数据划分与有效标签统计')
    r.image(OUT/'命令与截图/02_命令与结果.png',140)
    r.heading('03   两域分类结果与双向纠错')
    r.image(OUT/'命令与截图/03_命令与结果.png',248)
    r.text('三条命令均正常退出。四份输入的 SHA-256 与 A 的正式输入引用一致。10 项校验通过，复用 src/metrics.py 重算后，与 Step 1 正式报告的最大绝对差值为 0。',small)
    r.text('统计环境使用 Python 3.9.6、NumPy 2.0.2、pandas 2.3.3 和 scikit-learn 1.6.1。主实验读取四份原始预测，补充推理另见第 12 页。',small)

    r.start('数据统计','统计直接从仓库两份 manifest 得到。本页病种分布仅列 test，train / val 完整统计在 Excel 与 CSV。')
    r.heading('划分与有效样本')
    r.table(['数据域','划分','图片 / 患者','有效样本','全无效排除','有效标签对'],[[DOMAIN[x['domain']],x['split'],str(x['images']),x['evaluable_images'],x['excluded_images'],x['valid_label_pairs']] for x in DATA['splits']],[75,50,95,80,100,111])
    r.text('当前清单一位患者对应一张图片。只有原始标签 0 / 1 的 mask 为 1。-1（不确定）与空白均无效。全五类无效的样本跳过，因此正式预测为源域 206 行、目标域 762 行。',small)
    r.heading('测试集逐病种标签分布')
    rows=[]
    for x in DATA['labels']:
        if x['split']!='test':continue
        rows.append([DOMAIN[x['domain']],SHORT[x['class_name']],x['positive'],x['negative'],x['uncertain'],x['blank'],f"{x['positive_rate']:.1%}"])
    r.table(['数据域','病种','阳性','阴性','不确定','空白','阳性率'],rows,[75,86,60,60,70,70,90])
    r.text('阳性率 = 阳性 /（阳性 + 阴性）。MIMIC 肺不张没有有效阴性，AUC 不定义。CheXpert 肺不张只有 3 个有效阴性，其 AUC 对少数样本排序十分敏感。',small)
    r.text('测试体位：MIMIC AP 207 / PA 293。CheXpert AP 788 / PA 212。两域体位分布不同，但本实验未单独估计其因果影响。',small)

    r.start('分类指标与迁移变化','F1 固定阈值 0.5。AP 使用 average_precision_score。指标按病种计算后取宏平均。')
    r.table(['数据域','提示方法','Macro AUC','Macro F1','Macro AP'],[[DOMAIN[x['domain']],METHODS[x['method']],fmt(x['macro_auc']),fmt(x['macro_f1']),fmt(x['macro_auprc'])] for x in DATA['macro_summary']],[85,120,102,102,102])
    r.image(HOME/'results/figures/macro_comparison.png',220)
    r.heading('迁移下降量：MIMIC test - CheXpert test')
    r.table(['提示方法','AUC 官方口径','AUC 共同四类','F1','AP'],[[METHODS[m]]+[fmt(next(x['source_minus_target'] for x in DATA['transfer_summary'] if x['method']==m and x['metric']==metric and x['class_scope']==scope)) for metric,scope in [('macro_auc','official_available_classes'),('macro_auc','same_common_classes'),('macro_f1','official_available_classes'),('macro_auprc','official_available_classes')]] for m in ['pretrained','pretrained_5prompts']],[100,108,105,99,99])
    r.text('官方 Macro AUC 的源域 / 目标域分别使用 4 / 5 个病种。共同四类补充对照均排除肺不张，避免把类别集合差异混入迁移差。下降量保留正负号，负值表示目标域数值更高。',small)
    r.text('迁移差缩小同时包含源域表现变差，不能单凭差值缩小称为泛化全面改善。冻结分支没有训练预算或多种子实验。',small)

    r.start('逐病种结果','五病种顺序沿用 Step 1。下表为 B 四份正式预测独立重算的全部病种指标。')
    rows=[]
    for x in DATA['class_summary']:
        rows.append([DOMAIN[x['domain']],'单模板' if x['method']=='pretrained' else '五模板',SHORT[x['class_name']],fmt(x['auc']),fmt(x['f1']),fmt(x['auprc']),x['valid_count']])
    r.table(['数据域','方法','病种','ROC-AUC','F1','AP','有效数'],rows,[75,60,86,78,72,72,68],8)
    r.text('CheXpert 肺不张、心脏扩大与肺实变的 F1 上升，肺水肿与胸腔积液的 F1 下降。类别收益并不一致，应同时展示全部病种，避免只挑改善类别。',small)
    r.text('NA 的含义是该 AUC 缺少正类或负类，不能用 0 替代。MIMIC 肺不张 AP=1 也不意味着它能区分阴性样本，因为有效标签中没有阴性。',small)

    r.start('五方法总表','训练方法复用 Step 1 正式汇总，展示三个种子的均值 ± 样本标准差。冻结方法无标准差，两种预算复用同一结果。')
    for budget in ['10pct','100pct']:
        r.heading('源域标注预算 '+('10%' if budget=='10pct' else '100%'))
        rows=[]
        for x in DATA['five_method_summary']:
            if x['display_budget']!=budget:continue
            vals=[]
            for metric in ['auc','f1','auprc']:
                mean=x[f'macro_{metric}_mean'];sd=x[f'macro_{metric}_std']
                vals.append(fmt(mean) if sd is None else f'{mean:.4f} ± {sd:.4f}')
            rows.append([METHODS[x['method']],DOMAIN[x['domain']],*vals])
        r.table(['方法','测试域','Macro AUC','Macro F1','Macro AP'],rows,[87,70,118,118,118],7.6)
    r.text('本次独立重算的范围是 B 单模板 / 五模板四份预测。线性探针、LoRA-r8、LoRA-r16 记录来源于仓库正式汇总，未重新训练。线性探针上游汇总精度为四位小数。',small)

    r.start('配对纠错与反向变错','同一个域内按 sample_id 配对。不将两域不同患者配成“前后”样本。')
    r.table(['数据域','有效标签对','纠错','变错','净纠错'],[[DOMAIN[x['domain']],x['valid_label_pairs'],x['corrected_labels'],x['regressed_labels'],x['corrected_labels']-x['regressed_labels']] for x in DATA['paired_domain_summary']],[95,110,100,100,106])
    r.text('MIMIC 有 46 位患者发生至少一次纠错，66 位至少一次变错，其中 17 位两者都有。CheXpert 分别为 185、180、34 位。这些患者计数不可直接相加。',small)
    r.heading('逐病种错误变化')
    r.table(['数据域','病种','始终正确','纠错','变错','始终错误'],[[DOMAIN[x['domain']],SHORT[x['class_name']],x['both_correct'],x['single_wrong_five_correct'],x['single_correct_five_wrong'],x['both_wrong']] for x in DATA['paired_error_counts']],[75,96,85,85,85,85],8)
    r.heading('病例抽查与反向验证')
    r.text('从固定阈值下的纠错中选取五位不同患者，源域 2 例、目标域 3 例，全部为 AP 体位。焦点概率距 0.5 的最大距离仅 0.00070432。这些判决靠近阈值，不能解释为高置信度改善。',small)
    r.image(OUT/'命令与截图/07_命令与结果.png',107)
    r.text('第 07 组命令从目标域变错标签中另选五例，每病种一例，并排除之前入选的患者。患者明细、逐例概率和胸片仅供组内复核。特选病例不用于推算总体错误率。',small)

    from report_supplement import append
    append(r,small,DOMAIN,SHORT)
    r.start('资源记录与交付范围','下表引自 Step 1。第 10 页单列本次六次离线推理的耗时，避免把两批记录混在一起。')
    r.heading('Step 1 资源记录')
    r.table(['方法','预算','可训练参数','训练秒均值','训练显存 MB','目标推理秒'],[[METHODS[x['method']],'10%' if x['budget']=='10pct' else '100%',f"{x['trainable_parameters']:,}",f"{x['training_seconds']:.2f}",'NA' if x['training_peak_memory_mb'] is None else f"{x['training_peak_memory_mb']:.1f}",f"{x['target_inference_seconds']:.2f}"] for x in DATA['resources']],[85,50,90,90,100,96],8)
    r.text('线性探针：CUDA / batch 64，训练时间不含验证。LoRA：CUDA / batch 16，资源复跑计时。冻结方法：CPU / batch 4，无训练。推理为 CheXpert 的端到端时间，不同硬件、批量和口径不适合直接速度排名。',small)
    r.heading('B 已完成的工作与小组后续整合')
    r.table(['项目','证据与边界'],[
        ['主实验与提示病例','已完成两域逐病种评测、双向纠错、五方法汇总和五例本地病例复核。'],
        ['阈值与不确定性','已完成两种模板的源域验证集选阈值及目标域配对 bootstrap。主表保留 0.5。'],
        ['冻结表征','已复核图像、文本、q 和 z，附类别距离、域差异、SVD 和可视化。'],
        ['训练方法与 H2','训练方法分类和资源引用已有汇总。比较 LoRA 漂移还需对应逐图特征，或权重和一致的推理环境。'],
        ['小组合并','需另取 A 的 LoRA 病例页和相应逐患者预测，才能合并两类病例、补做训练方法配对区间。探针叠加五模板是可选项。'],
    ],[136,375],8.5)
    r.text('源码基线：Geyf371/cxr_domain_shift，step2，提交 7458ce56977f850aa2e671bbe6103ae5a9fc2d1b。统计来源为 data/*_manifest.csv。五方法与资源来源为 docs/results/step1_*.csv。B 重算结果、输入哈希和软件版本详见 results/run_metadata.json。',small)
    r.save()
    shutil.copytree(HOME/'results/figures',OUT/'结果图',dirs_exist_ok=True)
    shutil.copy2(HOME/'results/run_metadata.json',OUT/'数据与表格/run_metadata.json')
    print(json.dumps({'report':str(out),'pages':r.page},ensure_ascii=False))


if __name__=='__main__':main()
